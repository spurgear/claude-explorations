# Numpy inference for the tiny char model with configurable precision and split-K reduction order.
# Greedy-decodes N prompts under two "kernel configs" and records where completions diverge,
# the top1-top2 margin at every step, and the logit gap between configs on the same context.
import json, sys, numpy as np, ml_dtypes

BF = ml_dtypes.bfloat16
W = dict(np.load(sys.argv[1]))
chars = list(W.pop("chars")); stoi = {c: i for i, c in enumerate(chars)}
D, H, L, T = 192, 6, 3, 128

def rnd(x, dt):  # round to dtype, keep as float32
    return x.astype(BF).astype(np.float32) if dt == "bf16" else x.astype(np.float32)

def mm(a, w, cfg):
    dt, split = cfg[:2]
    a, w = rnd(a, dt), rnd(w, dt)
    K = a.shape[-1]
    if split >= K:
        out = a @ w
    else:  # split-K: fp32 partial sums per chunk, then add chunks in order
        out = np.zeros(a.shape[:-1] + (w.shape[1],), np.float32)
        for s in range(0, K, split):
            out += a[..., s:s + split] @ w[s:s + split]
    return rnd(out, dt)

def rms(x): return (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)).astype(np.float32)
def gelu(x): return (0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))).astype(np.float32)

def fwd(x, cfg, cache):  # x: new tokens (B, t); cache: list per layer of [k, v] or None. Returns last logits.
    dt = cfg[0]; B, t = x.shape; p0 = 0 if cache[0] is None else cache[0][0].shape[2]
    h = rnd(W["wte"][x] + W["wpe"][p0:p0 + t], dt)
    mask = np.tril(np.ones((t, p0 + t), bool), k=p0)
    for l in range(L):
        qkv = mm(rms(h), W[f"qkv{l}"], cfg)
        q, k, v = [z.reshape(B, t, H, D // H).transpose(0, 2, 1, 3) for z in np.split(qkv, 3, -1)]
        if cache[l] is not None:
            k = np.concatenate([cache[l][0], k], 2); v = np.concatenate([cache[l][1], v], 2)
        cache[l] = [k, v]
        a = np.where(mask, (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(D // H), -1e9)
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        y = rnd(a @ v, dt).transpose(0, 2, 1, 3).reshape(B, t, D)
        h = rnd(h + mm(y, W[f"o{l}"], cfg), dt)
        h = rnd(h + mm(gelu(mm(rms(h), W[f"fc{l}"], cfg)), W[f"pr{l}"], cfg), dt)
    head = (cfg[2], cfg[1]) if len(cfg) > 2 else cfg[:2]
    return mm(rms(h[:, -1]), W["lm"], head)

def run(prompts, cfgA, cfgB, steps):
    ctxA = np.array(prompts); N = len(prompts)
    cA, cBA, cB = [None] * L, [None] * L, [None] * L
    lA, lBA, lB = fwd(ctxA, cfgA, cA), fwd(ctxA, cfgB, cBA), fwd(ctxA, cfgB, cB)
    ctxB = ctxA.copy()
    div = np.full(N, -1); marg = []; gap = []; margin_at_div = np.full(N, np.nan)
    for s in range(steps):
        srt = np.sort(lA, -1); m = srt[:, -1] - srt[:, -2]
        alive = div < 0
        marg.append(m[alive]); gap.append(np.abs(lA - lBA).max(-1)[alive])
        nA, nB = lA.argmax(-1), lB.argmax(-1)
        newdiv = alive & (nA != nB)
        margin_at_div[newdiv] = m[newdiv]; div[newdiv] = s
        ctxA = np.concatenate([ctxA, nA[:, None]], 1); ctxB = np.concatenate([ctxB, nB[:, None]], 1)
        lA, lBA, lB = fwd(nA[:, None], cfgA, cA), fwd(nA[:, None], cfgB, cBA), fwd(nB[:, None], cfgB, cB)
    return div, np.concatenate(marg), np.concatenate(gap), margin_at_div, ctxA, ctxB

if __name__ == "__main__":
    data, n, steps, tag = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    cfgs = {"bf16": (("bf16", 64), ("bf16", 1 << 20)), "fp32": (("fp32", 64), ("fp32", 1 << 20)),
            "bf16same": (("bf16", 64), ("bf16", 64)),
            "bf16head32": (("bf16", 64, "fp32"), ("bf16", 1 << 20, "fp32"))}[tag]
    off = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    qs = [json.loads(l)["question"] for l in open(data)]
    qs = [q for q in qs if len(q) >= 47 and all(c in stoi for c in q)][off * n:(off + 1) * n]
    P = 48; prompts = [[stoi[c] for c in (q + "\n")[-P:]] for q in qs]
    div, marg, gap, mad, cA, cB = run(prompts, *cfgs, steps)
    np.savez(f"/home/user/scratch/res_{tag}_{sys.argv[6] if len(sys.argv)>6 else 0}.npz", div=div, marg=marg, gap=gap, mad=mad)
    print(tag, "diverged", (div >= 0).sum(), "of", len(div), "first-div steps", sorted(div[div >= 0].tolist()))
    print("median per-step logit gap", np.median(gap), "p99", np.quantile(gap, .99), "max", gap.max())
    print("exact ties frac", (marg == 0).mean(), "divs at exact tie", int((mad == 0).sum()))
    print("margins: median", np.median(marg), "frac<0.01", (marg < .01).mean(), "frac<0.05", (marg < .05).mean())
    print("margin at divergence", np.round(mad[~np.isnan(mad)], 4).tolist())
    i = int(np.argmax(div >= 0)) if (div >= 0).any() else None
    if i is not None:
        k = P + div[i]
        print("example A:", repr("".join(chars[c] for c in cA[i, k - 40:k + 40])))
        print("example B:", repr("".join(chars[c] for c in cB[i, k - 40:k + 40])))
