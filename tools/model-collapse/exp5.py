# infinite-N fixed point: how little sharpening wipes the tail? tail = ranks 201-2000 (real mass 0.281)
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
pbar, V = d.pbar, d.V; tail = np.arange(V) >= 200
for a in [0.01, 0.05, 0.2, 0.5]:
    row = []
    for T in [1.0, 0.99, 0.97, 0.95, 0.9, 0.8]:
        p = pbar.copy()
        for _ in range(20000):
            q = p**(1/T); q /= q.sum(); pn = a*pbar + (1-a)*q
            if np.abs(pn-p).sum() < 1e-12: break
            p = pn
        row.append(f'T={T}:{p[tail].sum():.3f}')
    print(f'a={a}: ' + ' '.join(row) + f'   (floor a*0.281={a*0.281:.3f})')
