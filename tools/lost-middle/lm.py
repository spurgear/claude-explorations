# Lost-in-the-middle toy: associative recall. Sequence k1 v1 ... kN vN SEP q -> predict value of q.
# Vary attention mask (causal / bidirectional), position scheme (abs / rope / nope), and the training
# distribution over which pair is queried (uniform / recent / early / mixed). Report accuracy by queried position.
import sys, json, time, jax, jax.numpy as jnp, numpy as np
cfg = dict(N=16, K=64, V=64, d=64, H=4, L=2, steps=4000, bs=128, lr=1e-3, mask="causal", pe="rope",
           demand="uniform", seed=0, evals="500,1000,2000,4000")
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
    elif demand == "mixed": w = 0.5 * np.ones(N) / N * N + 0.5 * N * (0.75 ** (N - 1 - i)) / (0.75 ** (N - 1 - i)).sum()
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

def forward(p, x, return_h0=False, h0=None):
    h = p["emb"][x] if h0 is None else h0
    if cfg["pe"] == "abs" and h0 is None: h = h + p["pos"]
    h0_ = h
    for lp in p["layers"]:
        z = ln(h); B_ = z.shape[0]; dh = d // H
        sp = lambda w: (z @ w).reshape(B_, T, H, dh).transpose(0, 2, 1, 3)
        q, k, v = sp(lp["wq"]), sp(lp["wk"]), sp(lp["wv"])
        if cfg["pe"] == "rope": q, k = rope(q), rope(k)
        a = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / dh ** .5, -1e9)
        h = h + (jax.nn.softmax(a, -1) @ v).transpose(0, 2, 1, 3).reshape(B_, T, d) @ lp["wo"]
        h = h + jax.nn.gelu(ln(h) @ lp["w1"]) @ lp["w2"]
    return ln(h[:, -1]) @ p["out"]

def loss(p, x, y): return -jnp.take_along_axis(jax.nn.log_softmax(forward(p, x)), y[:, None], 1).mean()

@jax.jit
def step(p, m, v, t, x, y):
    l, g = jax.value_and_grad(loss)(p, x, y)
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g); v = jax.tree.map(lambda a, b: .98 * a + .02 * b * b, v, g)
    lr = cfg["lr"] * jnp.minimum(1., t / 100)
    p = jax.tree.map(lambda w, a, b: w - lr * (a / (1 - .9 ** t)) / (jnp.sqrt(b / (1 - .98 ** t)) + 1e-8), p, m, v)
    return p, m, v, l

@jax.jit
def acc(p, x, y): return (forward(p, x).argmax(-1) == y).mean()

def influence(p):  # grad norm of the correct logit wrt each input position's embedding (incl. pos emb)
    x, y, _ = batch(256)
    h0 = p["emb"][x] + (p["pos"] if cfg["pe"] == "abs" else 0)
    f = lambda h: jnp.take_along_axis(forward(p, x, h0=h), y[:, None], 1).sum()
    g = jnp.linalg.norm(jax.grad(f)(h0), axis=-1).mean(0)
    return np.round(np.array(g / g.sum()), 4).tolist()

def by_pos(p, n=512):
    return [round(float(acc(p, *batch(n, qpos=i)[:2])), 3) for i in range(N)]

p = init(jax.random.PRNGKey(cfg["seed"])); m = jax.tree.map(jnp.zeros_like, p); v = jax.tree.map(jnp.zeros_like, p)
out = {"cfg": cfg, "init_influence": influence(p), "ckpt": {}}
evals = [int(e) for e in cfg["evals"].split(",")]; t0 = time.time()
for t in range(1, cfg["steps"] + 1):
    x, y, _ = batch(cfg["bs"], demand=cfg["demand"]); p, m, v, l = step(p, m, v, t, x, y)
    if t in evals:
        out["ckpt"][t] = {"loss": round(float(l), 3), "acc": by_pos(p)}
        print(t, round(float(l), 3), out["ckpt"][t]["acc"], f"{time.time()-t0:.0f}s", flush=True)
out["final_influence"] = influence(p)
print("INIT_INFL", out["init_influence"]); print("FINAL_INFL", out["final_influence"])
open(cfg.get("out", "/tmp/lm_out.jsonl") if False else "/mnt/project-files/docs/explorations/tools/lost-middle/results.jsonl", "a").write(json.dumps(out) + "\n")
