# Tiny char-level transformer trained on GSM8K text (JAX, CPU). Saves weights to npz.
import json, sys, time, numpy as np, jax, jax.numpy as jnp

data_path, out_path = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
text = "\n\n".join(json.loads(l)["question"] + "\n" + json.loads(l)["answer"] for l in open(data_path))
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
ids = np.array([stoi[c] for c in text], dtype=np.int32)
V, D, H, L, T = len(chars), 192, 6, 3, 128

def init(key):
    ks = iter(jax.random.split(key, 64)); n = lambda s, sc: jax.random.normal(next(ks), s) * sc
    p = {"wte": n((V, D), 0.02), "wpe": n((T, D), 0.02), "lm": n((D, V), 0.02)}
    for l in range(L):
        p[f"qkv{l}"] = n((D, 3 * D), D ** -0.5); p[f"o{l}"] = n((D, D), 0.5 * D ** -0.5)
        p[f"fc{l}"] = n((D, 4 * D), D ** -0.5); p[f"pr{l}"] = n((4 * D, D), 0.5 * (4 * D) ** -0.5)
    return p

def rms(x): return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)

def fwd(p, x):
    B, t = x.shape; h = p["wte"][x] + p["wpe"][:t]
    mask = jnp.tril(jnp.ones((t, t), bool))
    for l in range(L):
        q, k, v = jnp.split(rms(h) @ p[f"qkv{l}"], 3, -1)
        sh = lambda z: z.reshape(B, t, H, D // H).transpose(0, 2, 1, 3)
        q, k, v = sh(q), sh(k), sh(v)
        a = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(D // H), -1e9)
        y = (jax.nn.softmax(a, -1) @ v).transpose(0, 2, 1, 3).reshape(B, t, D)
        h = h + y @ p[f"o{l}"]
        h = h + jax.nn.gelu(rms(h) @ p[f"fc{l}"]) @ p[f"pr{l}"]
    return rms(h) @ p["lm"]

def loss(p, x, y):
    lg = fwd(p, x); return -jnp.take_along_axis(jax.nn.log_softmax(lg), y[..., None], -1).mean()

@jax.jit
def step(p, m, v, x, y, i, lr):
    l, g = jax.value_and_grad(loss)(p, x, y)
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree.map(lambda a, b: 0.99 * a + 0.01 * b * b, v, g)
    p = jax.tree.map(lambda w, a, b: w - lr * (a / (1 - 0.9 ** i)) / (jnp.sqrt(b / (1 - 0.99 ** i)) + 1e-8), p, m, v)
    return p, m, v, l

p = init(jax.random.PRNGKey(0)); m = jax.tree.map(jnp.zeros_like, p); v = jax.tree.map(jnp.zeros_like, p)
rng = np.random.default_rng(0); t0 = time.time()
for i in range(1, steps + 1):
    ix = rng.integers(0, len(ids) - T - 1, 32)
    x = np.stack([ids[j:j + T] for j in ix]); y = np.stack([ids[j + 1:j + T + 1] for j in ix])
    lr = 3e-3 * min(1, i / 100) * (1 if i < 0.7 * steps else (steps - i) / (0.3 * steps) + 0.05)
    p, m, v, l = step(p, m, v, x, y, i, lr)
    if i % 50 == 0: print(i, float(l), round(time.time() - t0), flush=True)
np.savez(out_path, chars=np.array(chars), **{k: np.asarray(w) for k, w in p.items()})
