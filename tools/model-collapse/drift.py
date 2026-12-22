# Model collapse as Wright-Fisher drift: unigram MLE refit on its own samples.
import numpy as np, sys, json
from math import log
V, N = 2000, 20000
r = np.arange(1, V+1); pbar = r**-1.0; pbar /= pbar.sum()
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

def run(mode, G, a=0.0, T=1.0, topp=None):
    c0 = rng.multinomial(N, pbar); p = c0 / N
    S = c0.astype(float)            # accumulated counts
    absent = np.zeros(V); lost_at = np.full(V, -1); hist = []
    for g in range(1, G+1):
        q = p.copy()
        if T != 1.0:
            q = np.where(q > 0, q ** (1/T), 0); q /= q.sum()
        if topp is not None:
            o = np.argsort(-q); cs = np.cumsum(q[o]); keep = o[:np.searchsorted(cs, topp)+1]
            m = np.zeros(V); m[keep] = q[keep]; q = m / m.sum()
        if mode == 'replace':
            c = rng.multinomial(N, q); p = c / N
        elif mode == 'accumulate':
            S += rng.multinomial(N, q); p = S / S.sum()
        elif mode == 'mix':                 # a*N fresh real + (1-a)*N synthetic
            nr = int(round(a*N)); c = rng.multinomial(nr, pbar) + rng.multinomial(N-nr, q); p = c / N
        newly = (p == 0) & (lost_at < 0); lost_at[newly] = g
        if g > G//2: absent += (p == 0)
        hist.append(dict(g=g, types=int((p > 0).sum()), tvd=float(0.5*np.abs(p-pbar).sum()),
                         tailmass=float(p[V//2:].sum())))
    return p, hist, lost_at, absent / (G - G//2)
