"""How much of the training signal sits at long run lengths (power source, 256-token windows), and what a hazard floor costs."""
import numpy as np
rng = np.random.default_rng(0); L = 256
N = np.arange(1, 1025.); h = 1.5 / (N + 1.5); cdf = 1 - np.cumprod(1 - h)
cnt = np.zeros(L + 1)
W = 20000
for _ in range(W):
    i = 0
    while i < L - 1:
        r = 1 + np.searchsorted(cdf, rng.random()); r = min(r, L - 1 - i); cnt[1:r + 1] += 1; i += r
share = cnt / cnt.sum(); H = np.append(0, h[:L])
nz = slice(1, L)
ent = -(H[nz] * np.log(H[nz] / 15) + (1 - H[nz]) * np.log(1 - H[nz]))
print("share of predictions made at run length >= 10, 30, 100, 200:", [round(share[k:].sum(), 4) for k in (10, 30, 100, 200)])
print("best possible loss (excluding the first-token boundary):", round((share[nz] * ent).sum(), 4))
q = np.maximum(H, 0.036)
kl = H[nz] * np.log(H[nz] / q[nz]) + (1 - H[nz]) * np.log((1 - H[nz]) / (1 - q[nz]))
print("extra loss from flooring the hazard at 0.036:", round((share[nz] * kl).sum(), 5), "nats/token")
