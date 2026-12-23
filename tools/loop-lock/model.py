"""Tiny RoPE transformer trained on symbol runs whose lengths have a known hazard;
then read off the learned hazard at run length n, inside and beyond the training window.
usage: model.py {power|const|endless} seed steps out.json"""
import sys, json, time
import numpy as np, jax, jax.numpy as jnp
src, seed, steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
V, L, D, H, NL, B = 16, 256, 64, 4, 2, 32
rng = np.random.default_rng(seed)
N = np.arange(1, 1025, dtype=float)
if src == "power": h = 1.5 / (N + 1.5)
elif src == "const": h = np.full_like(N, 0.1)
else:
    S = lambda k: 0.02 + 0.98 / (1 + k)
    h = 1 - S(N) / S(N - 1)
cdf = 1 - np.cumprod(1 - h)              # P(run length <= n)

def batch(B, L):
    X = np.zeros((B, L), np.int32)
    for b in range(B):
        i, x = 0, rng.integers(V)
        while i < L:
            r = 1 + np.searchsorted(cdf, rng.random())
            X[b, i:i + r] = x
            i += r; x = (x + rng.integers(1, V)) % V
    return X

def rope(x):
    T, d = x.shape[-2], x.shape[-1]
    f = 10000.0 ** (-jnp.arange(0, d, 2) / d)
    a = jnp.arange(T)[:, None] * f
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.concatenate([x1 * jnp.cos(a) - x2 * jnp.sin(a), x1 * jnp.sin(a) + x2 * jnp.cos(a)], -1)
def ln(x): return x / jnp.sqrt(jnp.mean(x**2, -1, keepdims=True) + 1e-6)
def fwd(p, X):
    x = p["e"][X]; B, T, _ = x.shape
    mask = jnp.tril(jnp.ones((T, T), bool))
    for l in p["l"]:
        q, k, v = [(ln(x) @ l[n]).reshape(B, T, H, D // H).transpose(0, 2, 1, 3) for n in "qkv"]
        a = rope(q) @ rope(k).swapaxes(-1, -2) / np.sqrt(D // H)
        a = jax.nn.softmax(jnp.where(mask, a, -1e9), -1)
        x = x + (a @ v).transpose(0, 2, 1, 3).reshape(B, T, D) @ l["o"]
        x = x + jax.nn.gelu(ln(x) @ l["a"] + l["ab"]) @ l["b"]
    return ln(x) @ p["u"]
def g(*s, z=1.0): return jnp.array(rng.normal(size=s) * z / np.sqrt(s[0]), jnp.float32)
p = {"e": g(V, D, z=4.), "u": g(D, V, z=.1), "l": [dict(q=g(D, D), k=g(D, D), v=g(D, D), o=g(D, D, z=.3),
     a=g(D, 4 * D), ab=jnp.zeros(4 * D), b=g(4 * D, D, z=.3)) for _ in range(NL)]}
def loss(p, X):
    lp = jax.nn.log_softmax(fwd(p, X[:, :-1]))
    return -jnp.take_along_axis(lp, X[:, 1:, None], -1).mean()
tm = jax.tree_util.tree_map
@jax.jit
def step(p, m, v, X, t):
    l, gr = jax.value_and_grad(loss)(p, X)
    lr = 3e-3 * jnp.minimum(1, t / 100) * (0.02 + 0.98 * 0.5 * (1 + jnp.cos(jnp.pi * t / steps)))
    m = tm(lambda a, b: .9 * a + .1 * b, m, gr); v = tm(lambda a, b: .99 * a + .01 * b * b, v, gr)
    p = tm(lambda w, a, b: w - lr * (a / (1 - .9**t)) / (jnp.sqrt(b / (1 - .99**t)) + 1e-8), p, m, v)
    return p, m, v, l
m = v = tm(jnp.zeros_like, p); t0 = time.time(); ls = []
for t in range(1, steps + 1):
    p, m, v, l = step(p, m, v, jnp.array(batch(B, L)), t); ls.append(float(l))
    if t % 500 == 0: print(src, seed, t, np.mean(ls[-200:]), round(time.time() - t0), flush=True)
# probe: 20 random context tokens, then x repeated; hazard = 1 - p(x)
R = 700; X = np.zeros((32, 20 + R), np.int32)
for b in range(32):
    X[b, :20] = batch(1, 20)[0]; x = (X[b, 19] + 1 + b % 15) % V; X[b, 20:] = x
lp = np.concatenate([np.array(jax.nn.log_softmax(fwd(p, jnp.array(X[i:i+8])))) for i in range(0, 32, 8)])[:, 20:]
json.dump(dict(src=src, seed=seed, loss=float(np.mean(ls[-200:])), true=h[:R].tolist(),
     lp=[[lp[b, :, X[b, -1]].tolist(), ] for b in range(32)],
     tempered={str(T): [np.array(1 - jax.nn.softmax(lp[b] / T, -1)[:, X[b, -1]]).tolist() for b in range(32)] for T in (1.0, .8, .7, .5)}), open(out, "w"))
