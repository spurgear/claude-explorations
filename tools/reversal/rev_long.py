# Variant S at sequence length T with filler tokens and random placement (closer to the paper's L=10 setup).
import sys, json, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, __import__("os").path.dirname(__file__)); import rev

def run(pe, obj, seed, T=10, n_pairs=400, n_fill=20, steps=2000, d=64, H=4, layers=1, lr=3e-3, pos_scale=0.02):
    rng = np.random.default_rng(seed)
    E0 = 3 + n_fill; A = E0 + np.arange(n_pairs); B = E0 + n_pairs + np.arange(n_pairs); V = E0 + 2 * n_pairs
    test = np.arange(n_pairs)
    def sample(firsts, rel, seconds, mask_second=False):
        n = len(firsts); x = rng.integers(3, 3 + n_fill, (n, T)); st = rng.integers(0, T - 2, n)
        for i in range(n): x[i, st[i]:st[i] + 3] = [firsts[i], rel, 0 if mask_second else seconds[i]]
        return x, st + 2
    causal = obj == "ar"; p = rev.init(jax.random.PRNGKey(seed), V, T, d, layers, H)
    p["pos"] = p["pos"] / 0.02 * pos_scale
    def loss_fn(p, x, key):
        if obj == "ar":
            lg = rev.forward(p, x[:, :-1], pe, True, H); tg = x[:, 1:]
            return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(lg), tg[..., None], -1))
        k1, k2 = jax.random.split(key)
        t = jax.random.uniform(k1, (x.shape[0], 1), minval=0.1, maxval=1.0); m = jax.random.uniform(k2, x.shape) < t
        m = m.at[:, 0].set(m[:, 0] | (~m.any(1)))
        lg = rev.forward(p, jnp.where(m, 0, x), pe, False, H)
        nll = -jnp.take_along_axis(jax.nn.log_softmax(lg), x[..., None], -1)[..., 0]
        return jnp.sum(nll * m) / jnp.sum(m)
    mu = jax.tree.map(jnp.zeros_like, p); nu = jax.tree.map(jnp.zeros_like, p)
    @jax.jit
    def step(p, mu, nu, x, key, i):
        l, g = jax.value_and_grad(loss_fn)(p, x, key)
        mu = jax.tree.map(lambda m, g: .9 * m + .1 * g, mu, g); nu = jax.tree.map(lambda v, g: .99 * v + .01 * g * g, nu, g)
        lr_t = lr * jnp.minimum(1.0, (i + 1) / 200)
        p = jax.tree.map(lambda p, m, v: p - lr_t * (m / (1 - .9 ** (i + 1))) / (jnp.sqrt(v / (1 - .99 ** (i + 1))) + 1e-8), p, mu, nu)
        return p, mu, nu, l
    key = jax.random.PRNGKey(seed + 7)
    for i in range(steps):
        key, sk = jax.random.split(key); k = rng.integers(0, n_pairs, 256)
        x, _ = sample(A[k], 1, B[k]); p, mu, nu, l = step(p, mu, nu, jnp.array(x), sk, i)
    ent = np.arange(E0, V)
    def acc(firsts, seconds_true):
        x, tpos = sample(firsts, 1, None if False else seconds_true, mask_second=True)
        if obj == "ar":  # truncate each row right after the relation; evaluate one row at a time by position
            lg = rev.forward(p, jnp.array(x), pe, True, H); lg = np.array(lg)[np.arange(len(x)), tpos - 1][:, ent]
        else:
            lg = np.array(rev.forward(p, jnp.array(x), pe, False, H))[np.arange(len(x)), tpos][:, ent]
        return float(np.mean(ent[lg.argmax(-1)] == seconds_true))
    return {"T": T, "pe": pe, "obj": obj, "seed": seed, "pos_scale": pos_scale, "loss": float(l),
            "fwd": acc(A[test], B[test]), "rev": acc(B[test], A[test])}

if __name__ == "__main__":
    ps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
    for obj, pes in [("mdm", ["nope", "abs", "rope", "alibi"]), ("ar", ["rope"])]:
        for pe in pes:
            for s in [0, 1]:
                print(json.dumps(run(pe, obj, s, pos_scale=ps)), flush=True)
