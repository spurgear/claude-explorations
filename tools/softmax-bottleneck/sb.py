# Softmax bottleneck toy: true logits L* (C contexts x V tokens) = Zipf unigram bias + low-ish rank part with
# power-law spectrum sigma_i ~ i^-a. Fit logits = H E^T + b (H free per context, rank d) by minimising
# mean_c KL(p*_c || q_c) with Adam (full batch, exact targets). Compare with plain SVD truncation of row-centred L*.
import jax, jax.numpy as jnp, numpy as np, json, sys, os
jax.config.update("jax_enable_x64", False)
C, V = int(os.environ.get("C", 2000)), int(os.environ.get("V", 1000))
def make(a, scale, zipf=1.0, rare_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    r = min(C, V)
    U = np.linalg.qr(rng.standard_normal((C, r)))[0]; W = np.linalg.qr(rng.standard_normal((V, r)))[0]
    s = np.arange(1, r + 1) ** (-a); s = s / np.sqrt((s**2).sum()) * scale * np.sqrt(C * V)  # rms entry = scale
    L = (U * s) @ W.T
    bias = -zipf * np.log(np.arange(1, V + 1))
    if rare_noise > 0:  # extra full-rank logit noise whose size grows with token rarity
        k = V // 5  # tokens ranked > V/5: big full-rank noise, but pushed down so they stay improbable
        L[:, k:] = L[:, k:] + rare_noise * (rng.standard_normal((C, V - k)) - 3.0)
    return (L + bias).astype(np.float32)
def kl(Lstar, Lq):
    lp = jax.nn.log_softmax(Lstar, -1); lq = jax.nn.log_softmax(Lq, -1)
    return (jnp.exp(lp) * (lp - lq)).sum(-1).mean()
def svd_trunc(Lstar, d):
    mu = Lstar.mean(0, keepdims=True); X = Lstar - Lstar.mean(1, keepdims=True) - mu + Lstar.mean()
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Lstar.mean(1, keepdims=True) + mu - Lstar.mean() + (U[:, :d] * s[:d]) @ Vt[:d], s
def fit(Lstar, d, steps=2500, lr=3e-2, seed=0):
    Lt, s_ = svd_trunc(Lstar, d)   # warm start from SVD truncation
    U, s, Vt = np.linalg.svd(Lt - Lt.mean(0, keepdims=True), full_matrices=False)
    params = dict(H=jnp.array(U[:, :d] * np.sqrt(s[:d])), E=jnp.array(Vt[:d].T * np.sqrt(s[:d])), b=jnp.array(Lt.mean(0)))
    Ls = jnp.array(Lstar)
    loss = lambda p: kl(Ls, p['H'] @ p['E'].T + p['b'])
    g = jax.jit(jax.value_and_grad(loss))
    m = jax.tree.map(jnp.zeros_like, params); v = jax.tree.map(jnp.zeros_like, params)
    for t in range(1, steps + 1):
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        val, gr = g(params)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, gr); v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, gr)
        params = jax.tree.map(lambda p, a, b: p - lr_t * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8), params, m, v)
    return float(loss(params)), params
if __name__ == "__main__":
    a, scale, zipf, rn = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    ds = [int(x) for x in sys.argv[5].split(",")]
    Ls = make(a, scale, zipf, rn)
    lp = jax.nn.log_softmax(jnp.array(Ls), -1); H = float(-(jnp.exp(lp) * lp).sum(-1).mean())
    _, s = svd_trunc(Ls, 1)
    for d in ds:
        Lt, _ = svd_trunc(Ls, d)
        kl_svd = float(kl(jnp.array(Ls), jnp.array(Lt)))
        tail = float((s[d:]**2).sum() / (s**2).sum())
        kl_fit, P = fit(Ls, d)
        top1 = float((jnp.argmax(P['H'] @ P['E'].T + P['b'], -1) == jnp.argmax(Ls, -1)).mean())
        print(json.dumps(dict(a=a, scale=scale, zipf=zipf, rare_noise=rn, d=d, entropy=H, kl_svd=kl_svd, kl_fit=kl_fit, w_err=tail**0.5, top1=top1)), flush=True)
