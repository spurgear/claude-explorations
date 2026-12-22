# (a) replace: fraction of tokens alive vs critical Poisson branching prediction 1 - f_t(0)^c0
# (b) accumulate: squared error vs one-shot real-data error, predicted ratio pi^2/6
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
N, V, pbar = d.N, d.V, d.pbar
rng = np.random.default_rng(1)
G = 400
c0 = rng.multinomial(N, pbar); c = c0.copy(); alive = {}
checks = [1, 2, 5, 10, 20, 50, 100, 200, 400]
for g in range(1, G+1):
    c = rng.multinomial(N, c / N)
    if g in checks: alive[g] = c > 0
f = 0.0; ft = {}
for t in range(1, G+1):
    f = np.exp(f - 1)
    if t in checks: ft[t] = f
print('(a) replace: tokens grouped by starting count c0')
for lo, hi in [(1,2),(2,5),(5,20),(20,100)]:
    idx = (c0 >= lo) & (c0 < hi)
    row = []
    for t in checks:
        obs = alive[t][idx].mean(); pred = (1 - ft[t] ** c0[idx]).mean()
        row.append(f't{t}:{obs:.2f}/{pred:.2f}')
    print(f'  c0 in [{lo},{hi}) n={idx.sum()}: ' + ' '.join(row))
print('  median loss gen vs 2*c0/ln2 for c0 in 5..20 (from separate long run below)')
# (b) accumulate: E||p_k - pbar||^2 / E||p0 - pbar||^2 over 20 seeds
K = 200; ratios = {1: [], 10: [], 200: []}; base = []
for s in range(20):
    S = rng.multinomial(N, pbar).astype(float); e0 = ((S/N - pbar)**2).sum(); base.append(e0)
    for k in range(1, K+1):
        p = S / S.sum(); S += rng.multinomial(N, p)
        if k in ratios: ratios[k].append(((S/S.sum() - pbar)**2).sum())
pred = lambda k: 1 + sum(1/(j+1)**2 for j in range(1, k+1))
for k in ratios: print(f'(b) accumulate gen {k}: err ratio {np.mean(ratios[k])/np.mean(base):.3f} predicted {pred(k):.3f} (limit pi^2/6=1.645)')
