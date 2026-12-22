# check the linearised rule: per-generation tail multiplier m = exp(-eps*(s - H)), eps = 1/T - 1, s = surprisal,
# H = entropy (nats); fixed point p*/pbar ~= a / (1 - (1-a) m) (evaluated with the real pbar's s and H, no iteration)
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
pbar, V = d.pbar, d.V; tail = np.arange(V) >= 200
H = -(pbar*np.log(pbar)).sum(); s = -np.log(pbar)
print(f'H = {H:.2f} nats; tail surprisals {s[200]:.2f}..{s[-1]:.2f}')
for a in [0.01, 0.05, 0.2]:
    row = []
    for T in [0.99, 0.97, 0.9]:
        eps = 1/T - 1; m = np.exp(-eps*(s - H)); r = np.minimum(a/(1-(1-a)*m), 1/(1e-9+0)) 
        row.append(f'T={T}:{(pbar*np.clip(a/(1-(1-a)*np.minimum(m,0.999999)),0,10))[tail].sum():.3f}')
    print(f'a={a}: linearised ' + ' '.join(row))
