"""Numpy grokking toy (same data/model as tools/softmax-collapse/grok.py: addition mod 59, 40% train,
bias-free 2-hidden-layer ReLU MLP width 200, full batch, float32) with Muon variants.
Usage: python3 gm.py NAME OPT WD STEPS [SEED] [LR_ADAM] [LR_MUON] [PERP] [NS]
OPT: adam            AdamW on all three matrices
     muon_hidden     Muon on the 200x200 hidden matrix, AdamW on embedding and readout (nanochat-style)
     muon_all        Muon on all three matrices
     ortho_hidden    like muon_hidden but no momentum (plain orthogonalised gradient)
     scalenorm_hidden  hidden matrix gets the momentum scaled to Muon's Frobenius size, not orthogonalised
PERP: 1 = project the radial part out of every gradient (⊥Grad), before the optimizer.
NS: Newton-Schulz iterations (default 5)
Env WDM: weight decay for Muon-trained matrices (default = WD); decay per step is LR_MUON*WDM.
"""
import sys, json, numpy as np
name, opt, wd, steps = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
lr = float(sys.argv[6]) if len(sys.argv) > 6 else 3e-3
lrm = float(sys.argv[7]) if len(sys.argv) > 7 else 0.02
perp = len(sys.argv) > 8 and sys.argv[8] == '1'
NS = int(sys.argv[9]) if len(sys.argv) > 9 else 5
wd, steps = float(wd), int(steps)
import os
wdm = float(os.environ.get('WDM', wd))  # weight decay for Muon matrices (applied as lr_muon*WDM per step)
dt = np.float32
P, H, FRAC = 59, 200, 0.4
rng = np.random.default_rng(0)
pairs = np.array([(a, b) for a in range(P) for b in range(P)])
perm = rng.permutation(len(pairs)); ntr = int(FRAC * len(pairs))
tr, te = pairs[perm[:ntr]], pairs[perm[ntr:]]
ytr, yte = (tr.sum(1) % P), (te.sum(1) % P)
r = np.random.default_rng(seed + 1)
W = [r.normal(0, (2 / (2 * P)) ** .5, (2 * P, H)), r.normal(0, (2 / H) ** .5, (H, H)), r.normal(0, (1 / H) ** .5, (H, P))]
W = [w.astype(dt) for w in W]
m = [np.zeros_like(w) for w in W]; v = [np.zeros_like(w) for w in W]
b1, b2 = 0.9, 0.98
muon_idx = {'adam': [], 'muon_hidden': [1], 'muon_all': [0, 1, 2], 'ortho_hidden': [1], 'scalenorm_hidden': [1]}[opt]

def ns(G, k=NS):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float64); tr_ = X.shape[0] > X.shape[1]
    if tr_: X = X.T
    X = X / (np.linalg.norm(X) + 1e-7)
    for _ in range(k):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    if tr_: X = X.T
    return X.astype(dt)

def fwd(X):
    a1 = W[0][X[:, 0]] + W[0][P + X[:, 1]]
    h1 = np.maximum(a1, 0); h2 = np.maximum(h1 @ W[1], 0)
    return h1, h2, h2 @ W[2]

def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

log = []; t_mem = t_grok = None
for t in range(1, steps + 1):
    h1, h2, z = fwd(tr)
    mx = z.max(1, keepdims=True); lse = mx + np.log(np.exp(z - mx).sum(1, keepdims=True))
    p = np.exp(z - lse); idx = np.arange(ntr); L = lse[:, 0] - z[idx, ytr]
    gz = p.copy(); gz[idx, ytr] -= 1; gz /= ntr
    gW2 = h2.T @ gz; gh2 = (gz @ W[2].T) * (h2 > 0); gW1 = h1.T @ gh2
    gh1 = (gh2 @ W[1].T) * (h1 > 0)
    gW0 = np.zeros_like(W[0]); np.add.at(gW0, tr[:, 0], gh1); np.add.at(gW0, P + tr[:, 1], gh1)
    G = [gW0, gW1, gW2]
    gcos = [cos(g, w) for g, w in zip(G, W)]  # cosine of raw gradient with weights (negative = radial growth)
    if perp:
        G = [g - (w * g).sum() / (w * w).sum() * w for g, w in zip(G, W)]
    U = []
    for i in range(3):
        if i in muon_idx:
            if opt == 'ortho_hidden':
                u = ns(G[i])
            else:
                m[i] = 0.95 * m[i] + G[i]; g = G[i] + 0.95 * m[i]  # nesterov, as in nanochat/Keller
                o = ns(g)
                if opt == 'scalenorm_hidden':
                    u = g / (np.linalg.norm(g) + 1e-30) * np.linalg.norm(o)
                else:
                    u = o
            u = u * max(1, W[i].shape[0] / W[i].shape[1]) ** .5
            step = lrm * u
            W[i] = W[i] * dt(1 - lrm * wdm) - step
        else:
            m[i] = b1 * m[i] + (1 - b1) * G[i]; v[i] = b2 * v[i] + (1 - b2) * G[i] * G[i]
            mh = m[i] / (1 - b1 ** t); vh = v[i] / (1 - b2 ** t)
            step = dt(lr) * mh / (np.sqrt(vh) + dt(1e-8))
            W[i] = W[i] * dt(1 - lr * wd) - step
        U.append(step)
    if t % 50 == 0 or t == 1:
        zt = fwd(te)[2]
        tra = float((z.argmax(1) == ytr).mean()); tea = float((zt.argmax(1) == yte).mean())
        if t_mem is None and tra >= 0.99: t_mem = t
        if t_grok is None and tea >= 0.95: t_grok = t
        if t % 250 == 0 or t == 1 or (t_grok == t):
            sv = np.linalg.svd(W[1].astype(np.float64), compute_uv=False)
            rec = dict(t=t, loss=float(L.mean()), tr=tra, te=tea, sc=float((L == 0).mean()),
                       norms=[round(float(np.linalg.norm(w)), 2) for w in W],
                       # cosine between the applied update (-step) and W: >0 means the update grows the matrix radially
                       ucos=[round(-cos(u, w), 3) for u, w in zip(U, W)],
                       gcos=[round(-c, 3) for c in gcos],
                       sv1=round(float(sv[0]), 2), srank=round(float((sv ** 2).sum() / sv[0] ** 2), 1),
                       logit_std=round(float(z.std()), 2))
            log.append(rec); print(name, json.dumps(rec), flush=True)
res = dict(name=name, opt=opt, wd=wd, wdm=wdm, seed=seed, lr=lr, lrm=lrm, perp=perp, ns=NS, t_mem=t_mem, t_grok=t_grok, log=log)
print(name, 'RESULT t_mem', t_mem, 't_grok', t_grok, flush=True)
json.dump(res, open(f'/home/user/scratch/{name}.json', 'w'))
