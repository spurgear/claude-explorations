"""Robustness + small-sample check for Shannon's bounds.
(1) where truth sits in [lower, upper] for the ideal guesser, other source orders;
(2) spread of the bounds when computed from only 100 guesses (Shannon's sample size).
Usage: python3 -I subsample.py corpus.txt
"""
import sys, numpy as np
sys.argv = sys.argv[:2]
import importlib.util
spec = importlib.util.spec_from_file_location("b", __file__.replace("subsample.py", "bounds2.py"))
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)

for K, tau in [(3, 0.5), (4, 0.6), (6, 0.6), (6, 0.8)]:
    H, out = b.run(K, T=40000, guessers=[("order", K)], tau=tau)
    up, lo, _ = out[("order", K)]
    print(f"order {K} tau {tau}: true {H:.3f} lower {lo:.3f} upper {up:.3f} position {(H-lo)/(up-lo):.2f}")

# small-sample spread: collect ranks directly
K, tau = 5, 0.6
rng = np.random.default_rng(1)
s = list(b.seq[:K]); ranks = []; H = 0
for t in range(50000):
    p = b.prob(K, s); p = p ** (1 / tau); p /= p.sum()
    H += -(p * np.log2(p)).sum()
    x = rng.choice(27, p=p)
    ranks.append(int(np.where(np.argsort(-np.log(p), kind="stable") == x)[0][0]) + 1)
    s.append(x)
H /= 50000; ranks = np.array(ranks)
up, lo, _ = b.bounds(ranks)
print(f"\nfull sample (50k): true {H:.3f} lower {lo:.3f} upper {up:.3f}")
U, L = [], []
for r in range(2000):
    sub = rng.choice(ranks, 100, replace=False)
    u, l, _ = b.bounds(sub); U.append(u); L.append(l)
U, L = np.array(U), np.array(L)
print(f"100-guess samples: upper mean {U.mean():.3f} [5%,95%] [{np.percentile(U,5):.3f},{np.percentile(U,95):.3f}]; "
      f"lower mean {L.mean():.3f} [{np.percentile(L,5):.3f},{np.percentile(L,95):.3f}]")
print(f"share of 100-guess samples with upper < true: {(U < H).mean():.3f}; lower > true: {(L > H).mean():.3f}")
