# Random unit directions, flat or power-law frequencies: per-output loss with best shared bias (Monte Carlo, no training).
# Output i sees its own value x_i plus interference z_i = sum_{j!=i} c_ij x_j, c_ij ~ N(0, 1/m) (random unit vectors).
import numpy as np, sys
import os
rng = np.random.default_rng(0); n = int(os.environ.get("NFEAT", 1000))
def loss_curve(alpha, m, S=400000, bs=np.linspace(-3, 0.5, 141)):
    p = np.arange(1, n+1) ** (-float(alpha)); p = np.minimum(p / p.sum(), 1)
    # interference: given E = sum p = 1 active features on average; Poisson count, each value U(0,2), coeff N(0,1/m)
    k = rng.poisson(1.0, S); 
    z = np.array([ (rng.standard_normal(kk) * rng.uniform(0, 2, kk)).sum() for kk in k[:S]]) / np.sqrt(m)
    v = rng.uniform(0, 2, S)
    tot = 0.0; best_b = []
    # per-feature optimal bias (the paper lets b_i be learned per feature)
    idx = np.unique(np.round(np.logspace(0, np.log10(n), 40)).astype(int)) - 1
    w = np.diff(np.concatenate([idx, [n]]))  # each sampled feature stands for a block of features
    for i, wi in zip(idx, w):
        pi = p[i]
        act = (np.maximum(v[:, None] + z[:, None] + bs[None], 0) - v[:, None]) ** 2   # feature active
        ina = np.maximum(z[:, None] + bs[None], 0) ** 2                                 # feature inactive
        L = pi * act.mean(0) + (1 - pi) * ina.mean(0)
        tot += wi * L.min(); best_b.append(bs[L.argmin()])
    return tot
alpha = float(sys.argv[1])
prev = None
for m in [10, 20, 40, 80, 160, 320, 640]:
    L = loss_curve(alpha, m, S=100000)
    sl = '' if prev is None else f'  local exponent {np.log2(prev / L):.2f}'
    print(f'alpha={alpha} m={m} loss={L:.4f}{sl}', flush=True); prev = L
