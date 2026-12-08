"""Numpy-only grokking toy: modular addition, 2-hidden-layer bias-free ReLU MLP, full batch AdamW.
Compares float32 vs float64 softmax cross-entropy, StableMax, weight decay, and perpendicular-gradient Adam.
Usage: python3 grok.py NAME DTYPE LOSS WD PERP EPS STEPS [SEED] [LR]
"""
import sys, json, numpy as np
name, dt, loss, wd, perp, eps, steps = sys.argv[1:8]
seed = int(sys.argv[8]) if len(sys.argv) > 8 else 0
lr = float(sys.argv[9]) if len(sys.argv) > 9 else 3e-3
dt = {'f32': np.float32, 'f64': np.float64}[dt]
wd, perp, eps, steps = float(wd), perp == '1', float(eps), int(steps)
P, H, FRAC = 59, 200, 0.4
rng = np.random.default_rng(0)                 # data split fixed across seeds
pairs = np.array([(a, b) for a in range(P) for b in range(P)])
perm = rng.permutation(len(pairs)); ntr = int(FRAC * len(pairs))
tr, te = pairs[perm[:ntr]], pairs[perm[ntr:]]
ytr, yte = (tr.sum(1) % P), (te.sum(1) % P)
r = np.random.default_rng(seed + 1)
W = [r.normal(0, (2 / (2 * P)) ** .5, (2 * P, H)), r.normal(0, (2 / H) ** .5, (H, H)), r.normal(0, (1 / H) ** .5, (H, P))]
W = [w.astype(dt) for w in W]
m = [np.zeros_like(w) for w in W]; v = [np.zeros_like(w) for w in W]
b1, b2 = dt(0.9), dt(0.98)

def fwd(X):
    a1 = W[0][X[:, 0]] + W[0][P + X[:, 1]]
    h1 = np.maximum(a1, 0); h2 = np.maximum(h1 @ W[1], 0)
    return h1, h2, h2 @ W[2]

def s_fn(x):  # StableMax s(x)
    return np.where(x >= 0, x + 1, 1 / (1 - np.minimum(x, 0)))

def loss_grad(z, y):
    n = len(y); idx = np.arange(n)
    if loss == 'sce':
        mx = z.max(1, keepdims=True)
        lse = mx + np.log(np.exp(z - mx).sum(1, keepdims=True))
        p = np.exp(z - lse)
        L = (lse[:, 0] - z[idx, y])
        g = p.copy(); g[idx, y] -= 1
    else:
        s = s_fn(z); S = s.sum(1, keepdims=True)
        ds = np.where(z >= 0, 1, 1 / (1 - np.minimum(z, 0)) ** 2).astype(dt)
        L = np.log(S[:, 0]) - np.log(s[idx, y])
        g = ds / S; g[idx, y] -= ds[idx, y] / s[idx, y]
    return L, g / dt(n)

log = []
for t in range(1, steps + 1):
    h1, h2, z = fwd(tr)
    L, gz = loss_grad(z, ytr)
    gW2 = h2.T @ gz
    gh2 = (gz @ W[2].T) * (h2 > 0)
    gW1 = h1.T @ gh2
    gh1 = (gh2 @ W[1].T) * (h1 > 0)
    gW0 = np.zeros_like(W[0]); np.add.at(gW0, tr[:, 0], gh1); np.add.at(gW0, P + tr[:, 1], gh1)
    G = [gW0, gW1, gW2]
    if perp:
        G = [g - (w * g).sum() / (w * w).sum() * w for g, w in zip(G, W)]
    for i in range(3):
        m[i] = b1 * m[i] + (1 - b1) * G[i]; v[i] = b2 * v[i] + (1 - b2) * G[i] * G[i]
        mh = m[i] / (1 - b1 ** t); vh = v[i] / (1 - b2 ** t)
        W[i] = W[i] * dt(1 - lr * wd) - dt(lr) * mh / (np.sqrt(vh) + dt(eps))
    if t % 250 == 0 or t == 1:
        zt = fwd(te)[2]
        srt = np.sort(z, 1); margin = z[np.arange(ntr), ytr] - np.where(srt[:, -1] == z[np.arange(ntr), ytr], srt[:, -2], srt[:, -1])
        rec = dict(t=t, loss=float(L.mean()), tr=float((z.argmax(1) == ytr).mean()), te=float((zt.argmax(1) == yte).mean()),
                   sc=float((L == 0).mean()), gcorr0=float((gz[np.arange(ntr), ytr] == 0).mean()),
                   norm=float(np.sqrt(sum((w.astype(np.float64) ** 2).sum() for w in W))),
                   med_margin=float(np.median(margin)), gnorm=float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in G))))
        log.append(rec)
        print(name, json.dumps(rec), flush=True)
json.dump(log, open(f'/home/user/scratch/{name}.json', 'w'))
