# Zipfian toy: N contexts, each deterministically followed by one token (ideal p = 1).
# Context vectors are free parameters passed through parameter-free RMSNorm (||h|| = sqrt(d)),
# as in nanochat; the head W (V x d) is trained with AdamW at weight decay lam.
# After training: achieved p(target|context) and each token's max reachable p over the sphere.
import numpy as np, sys, json
from maxp import max_reachable, lse
V, d, steps, B = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 512
lam, alpha, seed = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
rng = np.random.default_rng(seed)
freq = 1 / np.arange(1, V + 1) ** alpha; freq /= freq.sum()          # token r has rank r
C = rng.normal(0, 1, (V, d)); W = rng.normal(0, 1 / np.sqrt(d), (V, d))  # context k -> token k
mC, vC, mW, vW = [np.zeros_like(x) for x in (C, C, W, W)]
lr, b1, b2 = 3e-3, 0.9, 0.95
for t in range(1, steps + 1):
    k = rng.choice(V, B, p=freq)
    x = C[k]; n = np.linalg.norm(x, axis=1, keepdims=True); h = x / n * np.sqrt(d)
    Z = h @ W.T; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    G = P; G[np.arange(B), k] -= 1; G /= B
    gW = G.T @ h; gh = G @ W
    gx = (gh - (gh * h).sum(1, keepdims=True) * h / d) * np.sqrt(d) / n
    gC = np.zeros_like(C); np.add.at(gC, k, gx)
    lrt = lr * min(1, 2 * (1 - t / steps) / 1.0) if t > steps / 2 else lr   # linear cooldown in last half
    for p_, g, m, v, wd in ((W, gW, mW, vW, lam), (C, gC, mC, vC, 0.0)):
        m *= b1; m += (1 - b1) * g; v *= b2; v += (1 - b2) * g * g
        p_ -= lrt * (m / (1 - b1**t) / (np.sqrt(v / (1 - b2**t)) + 1e-8) + wd * p_)
H = C / np.linalg.norm(C, axis=1, keepdims=True) * np.sqrt(d)
Z = H @ W.T; ach = np.exp(Z[np.arange(V), np.arange(V)] - lse(Z))
mx = max_reachable(W, np.sqrt(d), steps=150)
rn = np.linalg.norm(W, axis=1)
bins = [(0, 16), (16, 128), (128, 512), (512, V//2), (V//2, V)]
out = dict(V=V, d=d, steps=steps, lam=lam, alpha=alpha, seed=seed, bins=[])
for a, b_ in bins:
    s = slice(a, b_)
    out["bins"].append(dict(ranks=f"{a+1}-{b_}", seen_per_token=float(freq[s].mean() * steps * B),
        row_norm=float(rn[s].mean()), achieved=float(np.median(ach[s])), max_reachable=float(np.median(mx[s])),
        frac_capped_below_half=float((mx[s] < 0.5).mean())))
mu_others = (W.sum(0) - W) / (V - 1); R = np.sqrt(d)
jb = 1 / (1 + (V - 1) * np.exp(-R * np.linalg.norm(W - mu_others, axis=1)))
for i_, (a, b_) in enumerate(bins): out["bins"][i_]["jensen_bound"] = float(np.median(jb[a:b_]))
out["jensen_minus_max_min"] = float((jb - mx).min())
np.save(f"W_l{lam}_s{seed}_a{alpha}_d{d}.npy", W.astype(np.float32))
mean_dir = W.mean(0); out["mean_row_cos_rare"] = float(np.mean((W[V//2:] @ mean_dir) / rn[V//2:] / np.linalg.norm(mean_dir)))
print(json.dumps(out)); sys.stdout.flush()
