# Key-value recall through ONE attention head with QK-norm and a fixed (or learned) logit gain g.
# usage: python qkg.py MODE D SEED OUT.jsonl
#   MODE: g=<float> (fixed gain: logits = g * qhat.khat / sqrt(D), qhat,khat RMS-normed so |q|=|k|=sqrt(D)),
#         learned (g = exp(param), init 1), ssmax (g = s*log n, s learned, init 1/log 32), noqk (no norm, plain 1/sqrt(D))
import sys, json, time
import numpy as np, jax, jax.numpy as jnp, optax
MODE, D, SEED, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
K, M, d = 1024, 32, 64          # keys, value classes, model width
import os
NTR, STEPS, B, LR = int(os.environ.get('NTR', 64)), 4000, 128, 3e-3
TEST_N = [4, 8, 16, 32, 64, 128, 256, 512] + ([1024] if int(__import__('os').environ.get('NTR', 64)) > 64 else [])
rng = np.random.default_rng(SEED)
def init(key):
    ks = jax.random.split(key, 8); s = lambda k, *sh: jax.random.normal(k, sh) / np.sqrt(sh[0])
    return dict(Ek=jax.random.normal(ks[0], (K, d)), Ev=jax.random.normal(ks[1], (M, d)), qflag=jax.random.normal(ks[2], (d,)),
                Wq=s(ks[3], d, D), Wk=s(ks[4], d, D), Wv=s(ks[5], d, d), Wout=s(ks[6], d, M), logg=jnp.zeros(()),
                s=jnp.array(1/np.log(32.)))
def rms(x): return x / jnp.sqrt(jnp.mean(x*x, -1, keepdims=True) + 1e-6)
def forward(p, keys, vals, qk, mask):   # keys/vals (B,N) ints, qk (B,), mask (B,N) bool
    ctx = p['Ek'][keys] + p['Ev'][vals]; qx = p['Ek'][qk] + p['qflag']
    ctx, qx = rms(ctx), rms(qx)
    q, k = qx @ p['Wq'], ctx @ p['Wk']
    n = mask.sum(-1)
    if MODE == 'noqk': g = 1.0
    else:
        q, k = rms(q), rms(k)
        if MODE.startswith('g='): g = float(MODE[2:])
        elif MODE == 'learned': g = jnp.exp(p['logg'])
        elif MODE == 'ssmax': g = p['s'] * jnp.log(n)[:, None]
    lg = g * jnp.einsum('bd,bnd->bn', q, k) / np.sqrt(D)
    lg = jnp.where(mask, lg, -1e9); a = jax.nn.softmax(lg, -1)
    y = jnp.einsum('bn,bnd->bd', a, ctx @ p['Wv'])
    return rms(y) @ p['Wout'], a, lg
def batch(n_lo, n_hi, bs, fixed_n=None):
    N = n_hi; keys = np.zeros((bs, N), int); vals = rng.integers(0, M, (bs, N)); mask = np.zeros((bs, N), bool); tgt = np.zeros(bs, int)
    for i in range(bs):
        n = fixed_n or rng.integers(n_lo, n_hi+1)
        keys[i, :n] = rng.choice(K, n, replace=False); mask[i, :n] = True; tgt[i] = rng.integers(n)
    return keys, vals, keys[np.arange(bs), tgt], mask, tgt
def loss(p, keys, vals, qk, mask, tgt):
    lo, a, _ = forward(p, keys, vals, qk, mask)
    y = vals[jnp.arange(vals.shape[0]), tgt]
    return -jnp.mean(jax.nn.log_softmax(lo)[jnp.arange(lo.shape[0]), y])
p = init(jax.random.PRNGKey(SEED))
sched = optax.warmup_cosine_decay_schedule(0, LR, 200, STEPS, LR*0.05)
opt = optax.adamw(sched, weight_decay=0.0); st = opt.init(p)
@jax.jit
def step(p, st, *b):
    l, gr = jax.value_and_grad(loss)(p, *b); u, st = opt.update(gr, st, p); return optax.apply_updates(p, u), st, l
fwd = jax.jit(forward)
def evaluate(p):
    res = {}
    for n in TEST_N:
        keys, vals, qk, mask, tgt = batch(0, 0, 1000 if n <= 128 else 400, fixed_n=n) if False else None, None, None, None, None
        keys, vals, qk, mask, tgt = batch(n, n, 1000 if n <= 128 else 400, fixed_n=n)
        lo, a, lg = fwd(p, keys, vals, qk, mask)
        lo, a, lg = np.array(lo), np.array(a), np.array(lg); idx = np.arange(len(tgt))
        y = vals[idx, tgt]; acc = float((lo.argmax(-1) == y).mean())
        at = a[idx, tgt]; lt = lg[idx, tgt]
        lo2 = np.where(mask, lg, -np.inf); lo2[idx, tgt] = -np.inf
        gap = lt - lo2.max(-1); meanother = (np.where(mask, lg, 0).sum(-1) - lt) / (n-1)
        res[n] = dict(acc=acc, att=float(at.mean()), att_med=float(np.median(at)), gap_max=float(gap.mean()), gap_mean=float((lt-meanother).mean()))
    return res
t0 = time.time(); log = []
for it in range(1, STEPS+1):
    b = batch(2, NTR, B); p, st, l = step(p, st, *[jnp.array(x) for x in b])
    if it % 1000 == 0 or it == STEPS:
        r = evaluate(p); g = float(jnp.exp(p['logg'])) if MODE == 'learned' else (float(p['s']) if MODE == 'ssmax' else None)
        rec = dict(mode=MODE, D=D, ntr=NTR, seed=SEED, step=it, loss=float(l), g=g, res=r, t=time.time()-t0); log.append(rec)
        print(it, round(float(l), 3), g, {n: (round(v['acc'], 3), round(v['att'], 3)) for n, v in r.items()}, flush=True)
with open(OUT, 'a') as f: f.write(json.dumps(log[-1]) + '\n')
