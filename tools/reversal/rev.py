# Reversal-curse toy: masked-diffusion (bidirectional) vs autoregressive (causal),
# same tiny transformer, four position schemes. JAX on CPU.
import sys, json, jax, jax.numpy as jnp, numpy as np
from functools import partial

def make_data(n_pairs, n_support, variant, rng):
    # tokens: 0 MASK, 1 rel_p ("parent of"), 2 rel_c ("child of"), then 2*n_pairs entities
    A = 3 + np.arange(n_pairs); B = 3 + n_pairs + np.arange(n_pairs)
    perm = rng.permutation(n_pairs); sup, test = perm[:n_support], perm[n_support:]
    seqs = [[A[k], 1, B[k]] for k in range(n_pairs)]           # every pair seen forward: "A p B"
    if variant == "P":                                          # inverse relation shown for support pairs only
        seqs += [[B[k], 2, A[k]] for k in sup]
    return np.array(seqs), A, B, sup, test, 3 + 2 * n_pairs

def rope(x, pos):  # x: (..., T, dh)
    dh = x.shape[-1]; f = 1.0 / (10000 ** (jnp.arange(0, dh, 2) / dh))
    ang = pos[:, None] * f[None]; c, s = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).reshape(x.shape)

def init(key, V, T, d, L, H):
    ks = jax.random.split(key, 4 + 6 * L); n = lambda k, s, sc: jax.random.normal(k, s) * sc
    p = {"emb": n(ks[0], (V, d), 0.02), "pos": n(ks[1], (T, d), 0.02), "out": n(ks[2], (d, V), 0.02), "layers": []}
    for l in range(L):
        k = ks[4 + 6 * l: 10 + 6 * l]
        p["layers"].append({"wq": n(k[0], (d, d), d**-.5), "wk": n(k[1], (d, d), d**-.5), "wv": n(k[2], (d, d), d**-.5),
                            "wo": n(k[3], (d, d), d**-.5 / L), "w1": n(k[4], (d, 4 * d), d**-.5), "w2": n(k[5], (4 * d, d), (4 * d)**-.5 / L)})
    return p

def ln(x): return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)

def forward(p, x, pe, causal, H):
    T = x.shape[-1]; h = p["emb"][x]
    if pe == "abs": h = h + p["pos"][:T]
    pos = jnp.arange(T, dtype=jnp.float32)
    for lp in p["layers"]:
        z = ln(h); B_, T_, d = z.shape; dh = d // H
        q = (z @ lp["wq"]).reshape(B_, T_, H, dh).transpose(0, 2, 1, 3)
        k = (z @ lp["wk"]).reshape(B_, T_, H, dh).transpose(0, 2, 1, 3)
        v = (z @ lp["wv"]).reshape(B_, T_, H, dh).transpose(0, 2, 1, 3)
        if pe == "rope": q, k = rope(q, pos), rope(k, pos)
        s = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(dh)
        if pe == "alibi":
            slopes = 2.0 ** (-8.0 * (jnp.arange(H) + 1) / H)
            s = s - slopes[:, None, None] * jnp.abs(pos[:, None] - pos[None, :])
        if causal: s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e9)
        a = jax.nn.softmax(s, -1) @ v
        h = h + a.transpose(0, 2, 1, 3).reshape(B_, T_, d) @ lp["wo"]
        h = h + jax.nn.gelu(ln(h) @ lp["w1"]) @ lp["w2"]
    return ln(h) @ p["out"]

def run(variant, pe, obj, layers, seed, n_pairs=400, n_support=300, steps=2000, d=64, H=4, lr=3e-3):
    rng = np.random.default_rng(seed)
    seqs, A, B, sup, test, V = make_data(n_pairs, n_support, variant, rng)
    causal = obj == "ar"
    if causal: seqs = np.concatenate([np.zeros((len(seqs), 1), int), seqs], 1)   # BOS (token 0) so the first entity is a target too
    p = init(jax.random.PRNGKey(seed), V, 4, d, layers, H)
    def loss_fn(p, x, key):
        if obj == "ar":
            lg = forward(p, x[:, :-1], pe, True, H); tg = x[:, 1:]
            return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(lg), tg[..., None], -1))
        k1, k2 = jax.random.split(key)
        t = jax.random.uniform(k1, (x.shape[0], 1), minval=1/3, maxval=1.0)      # mask ratio
        m = jax.random.uniform(k2, x.shape) < t
        m = m.at[:, 0].set(m[:, 0] | (~m.any(1)))                               # at least one mask
        lg = forward(p, jnp.where(m, 0, x), pe, False, H)
        nll = -jnp.take_along_axis(jax.nn.log_softmax(lg), x[..., None], -1)[..., 0]
        return jnp.sum(nll * m) / jnp.sum(m)
    # Adam
    mu = jax.tree.map(jnp.zeros_like, p); nu = jax.tree.map(jnp.zeros_like, p)
    @jax.jit
    def step(p, mu, nu, x, key, i):
        l, g = jax.value_and_grad(loss_fn)(p, x, key)
        mu = jax.tree.map(lambda m, g: .9 * m + .1 * g, mu, g); nu = jax.tree.map(lambda v, g: .99 * v + .01 * g * g, nu, g)
        lr_t = lr * jnp.minimum(1.0, (i + 1) / 200)
        p = jax.tree.map(lambda p, m, v: p - lr_t * (m / (1 - .9 ** (i + 1))) / (jnp.sqrt(v / (1 - .99 ** (i + 1))) + 1e-8), p, mu, nu)
        return p, mu, nu, l
    key = jax.random.PRNGKey(seed + 1000); X = jnp.array(seqs)
    for i in range(steps):
        key, sk = jax.random.split(key); idx = rng.integers(0, len(seqs), 256)
        p, mu, nu, l = step(p, mu, nu, X[idx], sk, i)
    ent = np.arange(3, V)
    def acc(inp, target, pos):
        inp = jnp.array(inp)
        if obj == "ar": inp = jnp.concatenate([jnp.zeros((inp.shape[0], 1), int), inp], 1)  # BOS shifts; logits at index pos predict original pos
        lg = forward(p, inp, pe, causal, H)[:, pos][:, ent]
        return float(np.mean(ent[np.argmax(np.array(lg), -1)] == target))
    r = {"variant": variant, "pe": pe, "obj": obj, "layers": layers, "seed": seed, "final_loss": float(l)}
    T = test
    r["fwd_A->B"] = acc([[A[k], 1, 0] for k in T], B[T], 2)
    if variant == "S":
        r["rev_B->A"] = acc([[B[k], 1, 0] for k in T], A[T], 2)     # paper-style: "B is [M]"
    else:
        r["sup_rev_B->A"] = acc([[B[k], 2, 0] for k in sup], A[sup], 2)
        r["rev_B->A"] = acc([[B[k], 2, 0] for k in T], A[T], 2)     # "B child-of [M]"
        r["overrev_Bp->A"] = acc([[B[k], 1, 0] for k in T], A[T], 2)  # "B parent-of [M]" answered A (wrong direction)
    if obj == "mdm": r["infill_[M]pB->A"] = acc([[0, 1, B[k]] for k in T], A[T], 0)
    return r

if __name__ == "__main__" and len(sys.argv) > 3:
    for v in ["S", "P"]:
        for pe in ["abs", "rope"]:
            for s_ in [0, 1]: print(json.dumps(run(v, pe, "ar", 1, s_)), flush=True)
elif __name__ == "__main__":
    variant, layers = sys.argv[1], int(sys.argv[2]); seeds = [0, 1]
    for obj in ["mdm", "ar"]:
        for pe in (["nope", "abs", "rope", "alibi"] if obj == "mdm" else ["abs", "rope"]):
            for s in seeds:
                print(json.dumps(run(variant, pe, obj, layers, s)), flush=True)
