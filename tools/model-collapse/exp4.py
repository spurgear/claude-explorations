# selection: synthetic half sampled at temperature T or with top-p. a = fresh real share.
# Compare stationary tail with the infinite-N fixed point p* = a*pbar + (1-a)*q(p*), and absent mass with
# predictions: T=1 -> exp(-lam*S(a)); top-p (tail never sampled) -> exp(-lam).
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
N, V, pbar = d.N, d.V, d.pbar
rng = np.random.default_rng(4)
def q_of(p, T, topp):
    q = np.where(p > 0, p, 0.0) ** (1/T); q /= q.sum()
    if topp is not None:
        o = np.argsort(-q); cs = np.cumsum(q[o]); keep = o[:np.searchsorted(cs, topp)+1]
        m = np.zeros(V); m[keep] = q[keep]; q = m / m.sum()
    return q
tail = np.arange(V) >= 200       # tokens ranked 201..2000 (pbar mass in tail:)
print(f'real tail mass (ranks 201-2000) = {pbar[tail].sum():.3f}')
a = 0.05; lam = N*a*pbar
S = sum(1 - x for x in [0.0] + list(np.cumsum([0])) ) # placeholder
def series(a):
    s, tot = 0.0, 0.0
    while 1 - s > 1e-12: tot += 1 - s; s = np.exp((1-a)*(s-1))
    return tot
Sa = series(a)
for T, topp in [(1.0, None), (0.9, None), (0.7, None), (1.0, 0.95), (1.0, 0.8)]:
    p = pbar.copy()
    for _ in range(3000): p = a*pbar + (1-a)*q_of(p, T, topp)
    det_tail = p[tail].sum()
    nr = int(round(a*N)); c = rng.multinomial(N, pbar); tm, ab = [], np.zeros(V); G, burn = 3000, 1000
    for g in range(G):
        c = rng.multinomial(nr, pbar) + rng.multinomial(N-nr, q_of(c/N, T, topp))
        if g >= burn: tm.append(c[tail].sum()/N); ab += (c == 0)
    ab /= (G-burn)
    print(f'T={T} top-p={topp}: tail mass sim {np.mean(tm):.3f}  N=inf fixed point {det_tail:.3f}  (a*real tail {a*pbar[tail].sum():.3f}); '
          f'real mass absent {(ab*pbar).sum():.3f}  pred T=1 {(np.exp(-lam*Sa)*pbar).sum():.3f}  pred no-memory {(np.exp(-lam)*pbar).sum():.3f}')
