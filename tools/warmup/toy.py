# Warmup toy: tiny char-level transformer LM (JAX, CPU) on nanochat's own source text.
# Compares AdamW-everywhere vs Muon (matrices) + Adam (embeddings/head), across LR warmup lengths.
import sys, json, glob, os, numpy as np, jax, jax.numpy as jnp
from functools import partial

def load_text():
    fs = sorted(glob.glob("/home/user/nanochat/**/*.py", recursive=True) + glob.glob("/home/user/nanochat/**/*.md", recursive=True))
    t = "".join(open(f, errors="ignore").read() for f in fs)
    chars = sorted(set(t)); idx = {c: i for i, c in enumerate(chars)}
    a = np.array([idx[c] for c in t], dtype=np.int32); n = int(0.9 * len(a))
    return a[:n], a[n:], len(chars)

D, L, H, T, B = 128, 4, 4, 64, 32
def init(key, V):
    ks = jax.random.split(key, 3 + 6 * L); n = lambda k, s, sc: jax.random.normal(k, s) * sc
    p = {"emb": n(ks[0], (V, D), 1.0), "pos": n(ks[1], (T, D), 0.1), "out": n(ks[2], (D, V), D**-.5)}
    for l in range(L):
        k = ks[3 + 6 * l: 9 + 6 * l]
        for name, kk, s in [("wq", k[0], (D, D)), ("wk", k[1], (D, D)), ("wv", k[2], (D, D)), ("wo", k[3], (D, D)), ("w1", k[4], (D, 4 * D)), ("w2", k[5], (4 * D, D))]:
            p[f"{name}{l}"] = n(kk, s, s[0] ** -.5)
    return p

def rms(x): return x / jnp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
def fwd(p, x):
    h = p["emb"][x] + p["pos"][None]
    mask = jnp.tril(jnp.ones((T, T), bool))
    for l in range(L):
        a = rms(h); q, k, v = [(a @ p[f"{w}{l}"]).reshape(B, T, H, D // H) for w in ("wq", "wk", "wv")]
        q, k = rms(q), rms(k)
        s = jnp.einsum("bthd,bshd->bhts", q, k) / np.sqrt(D // H) * 4.0
        s = jnp.where(mask, s, -1e9); o = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1), v).reshape(B, T, D)
        h = h + o @ p[f"wo{l}"]
        h = h + jnp.square(jax.nn.relu(rms(h) @ p[f"w1{l}"])) @ p[f"w2{l}"]
    return rms(h) @ p["out"]
def loss_fn(p, x, y):
    lg = fwd(p, x); return -jnp.take_along_axis(jax.nn.log_softmax(lg), y[..., None], -1).mean()

def ns(G):  # Newton-Schulz quintic (Muon)
    a, b, c = 3.4445, -4.7750, 2.0315
    tr = G.shape[0] > G.shape[1]; X = G.T if tr else G
    X = X / (jnp.linalg.norm(X) + 1e-7)
    for _ in range(5):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X
MAT = lambda k: k not in ("emb", "pos", "out")

def make_step(opt):
    @jax.jit
    def step(p, st, x, y, lr, mom, t):
        l, g = jax.value_and_grad(loss_fn)(p, x, y)
        newp, newst, upd = {}, {}, {}
        for k in p:
            if opt == "muon" and MAT(k):
                m = mom * st[k]["m"] + (1 - mom) * g[k]
                u = ns(mom * m + (1 - mom) * g[k]) * max(1, p[k].shape[0] / p[k].shape[1]) ** .5
                lr_k = lr * 0.02 / 0.003  # Muon base LR scaled relative to Adam's
                newp[k] = p[k] - lr_k * u; newst[k] = {"m": m}
            else:
                b1, b2 = 0.9, 0.95
                m = b1 * st[k]["m"] + (1 - b1) * g[k]; v = b2 * st[k]["v"] + (1 - b2) * g[k] ** 2
                mh, vh = (m if opt == "adamnobc" else m / (1 - b1 ** t)), v / (1 - b2 ** t)
                newp[k] = p[k] - lr * mh / (jnp.sqrt(vh) + 1e-8); newst[k] = {"m": m, "v": v}
            upd[k] = jnp.linalg.norm(newp[k] - p[k]) / (jnp.linalg.norm(p[k]) + 1e-12)
        return newp, newst, l, upd, g
    return step

def run(opt, lr, warm, seed, steps=800, mom_warm=0, log_diag=False):
    tr, va, V = DATA
    p = init(jax.random.PRNGKey(seed), V)
    st = {k: ({"m": jnp.zeros_like(v)} if (opt == "muon" and MAT(k)) else {"m": jnp.zeros_like(v), "v": jnp.zeros_like(v)}) for k, v in p.items()}
    step = STEPS[opt]; rng = np.random.default_rng(seed + 100)
    wd = int(0.4 * steps); diag = []; gprev = None
    for t in range(1, steps + 1):
        f = t / warm if t <= warm else (1.0 if t <= steps - wd else (steps - t) / wd)
        mom = 0.85 + 0.10 * min(1, t / mom_warm) if mom_warm else 0.95
        ix = rng.integers(0, len(tr) - T - 1, B); x = np.stack([tr[i:i + T] for i in ix]); y = np.stack([tr[i + 1:i + T + 1] for i in ix])
        p, st, l, upd, g = step(p, st, x, y, lr * f, mom, float(t))
        if not np.isfinite(float(l)): return {"final": float("nan"), "diag": diag}
        if log_diag and (t <= 60 or t % 50 == 0):
            gw = np.asarray(g["w12"]).ravel()
            cos = float(gw @ gprev / (np.linalg.norm(gw) * np.linalg.norm(gprev) + 1e-12)) if gprev is not None else None
            diag.append({"t": t, "loss": float(l), "rel_upd_w12": float(upd["w12"]), "rel_upd_emb": float(upd["emb"]), "rel_upd_out": float(upd["out"]), "gcos_w12": cos})
            gprev = gw
        elif log_diag: gprev = np.asarray(g["w12"]).ravel()
    vr = np.random.default_rng(7); tot = 0
    for _ in range(20):
        ix = vr.integers(0, len(va) - T - 1, B); x = np.stack([va[i:i + T] for i in ix]); y = np.stack([va[i + 1:i + T + 1] for i in ix])
        tot += float(loss_fn(p, x, y))
    return {"final": tot / 20, "diag": diag}

DATA = load_text(); STEPS = {o: make_step(o) for o in ("adam", "adamnobc", "muon")}
if __name__ == "__main__":
    out = sys.argv[1]; jobs = json.loads(sys.argv[2])
    with open(out, "a") as fo:
        for j in jobs:
            r = run(**j); fo.write(json.dumps({**j, **r}) + "\n"); fo.flush()
            print(j, round(r["final"], 4), flush=True)
