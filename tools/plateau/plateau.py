# What is the associative-recall model doing on its plateau, and what breaks it?
# Same toy as tools/lost-middle/lm.py (k1 v1 ... kN vN SEP q -> value of q), plus plateau diagnostics:
#  - in-context mass: softmax probability on values that appear in this sequence
#  - which pair position the predicted value comes from (if it is in context)
#  - layer-1 "previous-token" score: attention from each value token to its own key (the 1st half of an induction circuit)
#  - layer-2 attention from the final (query) token: mass on the matching pair's key / value tokens
import sys, json, time, jax, jax.numpy as jnp, numpy as np
cfg = dict(N=16, K=64, V=64, d=64, H=4, L=2, steps=4000, bs=128, lr=1e-3, mask="causal", pe="rope",
           demand="uniform", seed=0, evals="500,1000", tag="", wd=0.0, bind=0.0)
for a in sys.argv[1:]:
    k, v = a.split("="); cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], str) else v
N, K, V, d, H, L = cfg["N"], cfg["K"], cfg["V"], cfg["d"], cfg["H"], cfg["L"]
SEP = K + V; VOC = K + V + 1; T = 2 * N + 2
rng = np.random.default_rng(cfg["seed"])

def qprobs(demand):
    i = np.arange(N)
    if demand == "uniform": w = np.ones(N)
    elif demand == "recent": w = 0.75 ** (N - 1 - i)
    elif demand == "early": w = 0.75 ** i
    elif demand == "mid": w = 0.75 ** np.abs(i - N // 2)                      # peaked at pair N/2, both sides
    elif demand == "late8": w = np.where(i >= N // 2, 0.75 ** (i - N // 2), 0.)  # 'early' shifted: first N/2 pairs are never-queried junk
    return w / w.sum()

def batch(bs, qpos=None, demand="uniform"):
    keys = np.argsort(rng.random((bs, K)), 1)[:, :N]
    vals = K + rng.integers(0, V, (bs, N))
    x = np.zeros((bs, T), np.int32); x[:, 0:2 * N:2] = keys; x[:, 1:2 * N:2] = vals; x[:, 2 * N] = SEP
    qp = rng.choice(N, bs, p=qprobs(demand)) if qpos is None else np.full(bs, qpos)
    x[:, 2 * N + 1] = keys[np.arange(bs), qp]
    return x, vals[np.arange(bs), qp] - K, qp

def rope(x):
    dh = x.shape[-1]; f = 1.0 / (100 ** (jnp.arange(0, dh, 2) / dh)); pos = jnp.arange(x.shape[-2], dtype=jnp.float32)
    ang = pos[:, None] * f[None]; c, s = jnp.cos(ang), jnp.sin(ang); x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).reshape(x.shape)

def init(key):
    ks = jax.random.split(key, 3 + 6 * L); n = lambda k, s, sc: jax.random.normal(k, s) * sc
    p = {"emb": n(ks[0], (VOC, d), 0.3), "pos": n(ks[1], (T, d), 0.3), "out": n(ks[2], (d, V), d ** -.5), "layers": []}
    for l in range(L):
        k = ks[3 + 6 * l: 9 + 6 * l]
        p["layers"].append({w: n(kk, s, s[0] ** -.5) for w, kk, s in zip(["wq", "wk", "wv", "wo", "w1", "w2"], k,
                            [(d, d), (d, d), (d, d), (d, d), (d, 4 * d), (4 * d, d)])})
    return p

def ln(x): return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
mask = jnp.tril(jnp.ones((T, T), bool)) if cfg["mask"] == "causal" else jnp.ones((T, T), bool)

def forward(p, x, with_attn=False):
    h = p["emb"][x]
    if cfg["pe"] == "abs": h = h + p["pos"]
    if cfg["bind"]:  # hand the model the first half of the induction circuit: each value token also carries its key's embedding
        h = h.at[:, 1:2 * N:2].add(cfg["bind"] * p["emb"][x[:, 0:2 * N:2]])
    attns = []
    for lp in p["layers"]:
        z = ln(h); B_ = z.shape[0]; dh = d // H
        sp = lambda w: (z @ w).reshape(B_, T, H, dh).transpose(0, 2, 1, 3)
        q, k, v = sp(lp["wq"]), sp(lp["wk"]), sp(lp["wv"])
        if cfg["pe"] == "rope": q, k = rope(q), rope(k)
        A = jax.nn.softmax(jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / dh ** .5, -1e9), -1); attns.append(A)
        h = h + (A @ v).transpose(0, 2, 1, 3).reshape(B_, T, d) @ lp["wo"]
        h = h + jax.nn.gelu(ln(h) @ lp["w1"]) @ lp["w2"]
    out = ln(h[:, -1]) @ p["out"]
    return (out, attns) if with_attn else out

def loss(p, x, y): return -jnp.take_along_axis(jax.nn.log_softmax(forward(p, x)), y[:, None], 1).mean()

@jax.jit
def step(p, m, v, t, x, y):
    l, g = jax.value_and_grad(loss)(p, x, y)
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g); v = jax.tree.map(lambda a, b: .98 * a + .02 * b * b, v, g)
    lr = cfg["lr"] * jnp.minimum(1., t / 100)
    p = jax.tree.map(lambda w, a, b: w * (1 - lr * cfg["wd"]) - lr * (a / (1 - .9 ** t)) / (jnp.sqrt(b / (1 - .98 ** t)) + 1e-8), p, m, v)
    return p, m, v, l

fwdA = jax.jit(lambda p, x: forward(p, x, True))

def diagnose(p, n=1024):
    x, y, qp = batch(n); logits, attns = fwdA(p, x); logits = np.array(logits); B = np.arange(n)
    pr = np.exp(logits - logits.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
    vals = x[:, 1:2 * N:2] - K                                   # (n, N) values in context
    inctx = np.zeros((n, V), bool); inctx[B[:, None], vals] = True
    pred = logits.argmax(1)
    # pair position the predicted value comes from (last occurrence if repeated); -1 if not in context
    src = np.full(n, -1)
    for i in range(N): src[vals[:, i] == pred] = i
    hist = np.bincount(src[src >= 0], minlength=N) / max(1, (src >= 0).sum())
    A1, A2 = np.array(attns[0]), np.array(attns[-1])             # (n, H, T, T)
    vpos = np.arange(1, 2 * N, 2)
    prev = A1[:, :, vpos, vpos - 1].mean((0, 2))                 # per head: value token -> its own key
    prev_pair = A1[:, :, vpos, vpos - 1].mean(0).max(0)          # per pair, best head
    kq, vq = 2 * qp, 2 * qp + 1
    a_last = A2[:, :, -1, :]                                     # (n, H, T)
    on_key = a_last[B, :, kq].mean(0); on_val = a_last[B, :, vq].mean(0)
    on_vals_all = a_last[:, :, vpos].sum(-1).mean(0)
    on_sep_q = a_last[:, :, -2:].sum(-1).mean(0)
    # entropy of predicted dist restricted to in-context values, vs uniform over them
    pin = np.where(inctx, pr, 0); pin_n = pin / pin.sum(1, keepdims=True)
    ent = -(np.where(pin_n > 0, pin_n * np.log(pin_n + 1e-30), 0)).sum(1).mean()
    nuniq = inctx.sum(1)
    return dict(acc=float((pred == y).mean()), p_true=float(pr[B, y].mean()), inctx_mass=float(pr[inctx].sum() / n),
                pred_inctx=float(inctx[B, pred].mean()), ent_inctx=round(float(ent), 3), log_nuniq=round(float(np.log(nuniq).mean()), 3),
                src_hist=np.round(hist, 3).tolist(), prev_tok=np.round(prev, 3).tolist(), prev_by_pair=np.round(prev_pair, 2).tolist(), q_on_key=np.round(on_key, 3).tolist(),
                q_on_val=np.round(on_val, 3).tolist(), q_on_all_vals=np.round(on_vals_all, 3).tolist(), q_on_sepq=np.round(on_sep_q, 3).tolist(),
                acc_by_pos=[round(float((pred[qp == i] == y[qp == i]).mean()), 2) for i in range(N)])

p = init(jax.random.PRNGKey(cfg["seed"])); m = jax.tree.map(jnp.zeros_like, p); v = jax.tree.map(jnp.zeros_like, p)
out = {"cfg": cfg, "ckpt": {"0": diagnose(p)}}
evals = set(int(e) for e in cfg["evals"].split(",")); t0 = time.time(); run_l = []
for t in range(1, cfg["steps"] + 1):
    x, y, _ = batch(cfg["bs"], demand=cfg["demand"]); p, m, v, l = step(p, m, v, t, x, y); run_l.append(float(l)) if t % 10 == 0 else None
    if t in evals:
        dg = diagnose(p); dg["train_loss"] = round(float(np.mean(run_l[-20:])), 3); out["ckpt"][str(t)] = dg
        print(t, f"{time.time()-t0:.0f}s", json.dumps({k: dg[k] for k in ["train_loss", "acc", "p_true", "inctx_mass", "pred_inctx", "ent_inctx", "log_nuniq", "prev_tok", "q_on_key", "q_on_val"]}), flush=True)
        open(f"/home/user/scratch/{cfg['tag']}.partial.json", "w").write(json.dumps(out))
open("/mnt/project-files/docs/explorations/tools/plateau/results.jsonl", "a").write(json.dumps(out) + "\n")
