# mix: each generation = a*N fresh real samples + (1-a)*N samples from the current model (WF with migration).
# Per token, lambda = N*a*pbar fresh real copies per generation. Predict share of generations the token is ABSENT:
#   exact (Poisson branching with immigration): P0 = exp(-lam * sum_j (1 - phi^j(0))), phi(s) = exp((1-a)(s-1))
#   rough: a^(2 lam)   (Beta(2 lam, .) stationary density near 0)
import numpy as np, sys
sys.path.insert(0, '.')
import drift as d
N, V, pbar = d.N, d.V, d.pbar
rng = np.random.default_rng(3)
def series(a, J=200000):
    s, tot = 0.0, 0.0
    for j in range(J):
        tot += 1 - s; s = np.exp((1-a)*(s-1))
        if 1 - s < 1e-12: break
    return tot
G, burn = 4000, 1000
for a in [0.01, 0.05, 0.2]:
    nr = int(round(a*N)); c = rng.multinomial(N, pbar); absent = np.zeros(V); ratio = []
    for g in range(G):
        c = rng.multinomial(nr, pbar) + rng.multinomial(N-nr, c/N)
        if g >= burn: absent += (c == 0); 
        if g >= burn and g % 50 == 0: ratio.append(c / (N*pbar))
    absent /= (G - burn); ratio = np.array(ratio); lam = N*a*pbar; Sa = series(a)
    mass_absent = (absent*pbar).sum()
    print(f'a={a}: sum_j(1-phi^j)={Sa:.2f} (2 ln(1/a)={2*np.log(1/a):.2f}); real-prob mass missing from model (avg) = {mass_absent:.3f}')
    for lo, hi in [(0.02,0.05),(0.05,0.1),(0.1,0.2),(0.2,0.4),(0.4,0.8),(0.8,1.6),(1.6,3.2)]:
        idx = (lam >= lo) & (lam < hi)
        if idx.sum() == 0: continue
        l = lam[idx]
        print(f'   lam in [{lo},{hi}) n={idx.sum():4d}: absent obs {absent[idx].mean():.3f}  exact {np.exp(-l*Sa).mean():.3f}  a^(2lam) {(a**(2*l)).mean():.3f}  median p/pbar {np.median(ratio[:, idx]):.2f}')
