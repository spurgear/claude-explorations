# accumulate: drift away from the real-data fit p0, E||p_k - p0||^2 vs (sum_{j=1..k} 1/(j+1)^2) * sum p0(1-p0)/N
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
N, pbar = d.N, d.pbar
rng = np.random.default_rng(2)
ks = [1, 10, 200]; out = {k: [] for k in ks}; pred = {k: [] for k in ks}
for s in range(20):
    S = rng.multinomial(N, pbar).astype(float); p0 = S / N; v0 = (p0*(1-p0)).sum()/N
    for k in range(1, 201):
        S += rng.multinomial(N, S / S.sum())
        if k in out:
            out[k].append(((S/S.sum() - p0)**2).sum()); pred[k].append(v0*sum(1/(j+1)**2 for j in range(1, k+1)))
for k in ks: print(f'gen {k}: drift^2 {np.mean(out[k]):.3e} predicted {np.mean(pred[k]):.3e} ratio {np.mean(out[k])/np.mean(pred[k]):.3f}')
v = (pbar*(1-pbar)).sum()/N
print('replace, for comparison: drift^2 after k gens ~ v0*k (until absorption); v0 =', f'{v:.3e}')
