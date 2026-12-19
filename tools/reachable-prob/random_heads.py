# Random Gaussian heads: max reachable p (numeric) vs the Jensen bound sigma(R*|w_i - mu| - log(V-1)).
import numpy as np
from maxp import max_reachable
rng = np.random.default_rng(0); V, d = 4096, 64; R = np.sqrt(d)
for s in (0.1, 0.15, 0.2, 0.3):
    W = rng.normal(0, s, (V, d)) / 1.0                                      # per-coord std s, |w| ~ s*sqrt(d)
    idx = np.arange(256)
    p = max_reachable(W, R, steps=100, idx=idx)
    mu = (W.sum(0) - W[idx]) / (V - 1)
    jb = 1 / (1 + (V - 1) * np.exp(-R * np.linalg.norm(W[idx] - mu, axis=1)))
    print(f"s={s:.2f} R|w|={s*d:5.1f} logV={np.log(V):.1f}  numeric median {np.median(p):.3f}  jensen median {np.median(jb):.3f}", flush=True)
