"""Where does the true test label rank while a modular-addition MLP has only memorised?
Same toy as tools/softmax-collapse/grok.py (bias-free 2-hidden-layer ReLU MLP, width 200, full-batch AdamW, f32),
with the train fraction as a parameter. Also records, under weight decay, the step at which each test pair is first
(and finally) predicted right, so per-pair rank during memorisation can be compared with when it gets learned.
Usage: python3 memo.py P FRAC WD STEPS SEED OUT.npz [EVERY]
"""
import sys, numpy as np
P, FRAC, WD, STEPS, SEED, OUT = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
EVERY = int(sys.argv[7]) if len(sys.argv) > 7 else 50
H, lr, dt = 200, 3e-3, np.float32
rng = np.random.default_rng(SEED)
pairs = np.array([(a, b) for a in range(P) for b in range(P)])
perm = rng.permutation(len(pairs)); ntr = int(FRAC * len(pairs))
tr, te = pairs[perm[:ntr]], pairs[perm[ntr:]]
ytr, yte = tr.sum(1) % P, te.sum(1) % P
r = np.random.default_rng(SEED + 1000)
W = [r.normal(0, (1 / P) ** .5, (2 * P, H)), r.normal(0, (2 / H) ** .5, (H, H)), r.normal(0, (1 / H) ** .5, (H, P))]
W = [w.astype(dt) for w in W]; m = [np.zeros_like(w) for w in W]; v = [np.zeros_like(w) for w in W]
def fwd(X):
    h1 = np.maximum(W[0][X[:, 0]] + W[0][P + X[:, 1]], 0); h2 = np.maximum(h1 @ W[1], 0); return h1, h2, h2 @ W[2]
# count features: does label c appear as a training target in row a / column b?
rowseen = np.zeros((P, P), bool); colseen = np.zeros((P, P), bool)
rowseen[tr[:, 0], ytr] = True; colseen[tr[:, 1], ytr] = True
steps_log, rank_log, acc_log, tracc_log, within_log, seenbelow_log = [], [], [], [], [], []
S = rowseen[te[:, 0]].astype(int) + colseen[te[:, 1]].astype(int); Z0 = S == 0
correct_hist = []
for t in range(1, STEPS + 1):
    h1, h2, z = fwd(tr)
    mx = z.max(1, keepdims=True); p = np.exp(z - mx); p /= p.sum(1, keepdims=True)
    g = p; g[np.arange(ntr), ytr] -= 1; g /= ntr
    gW2 = h2.T @ g; gh2 = (g @ W[2].T) * (h2 > 0); gW1 = h1.T @ gh2; gh1 = (gh2 @ W[1].T) * (h1 > 0)
    gW0 = np.zeros_like(W[0]); np.add.at(gW0, tr[:, 0], gh1); np.add.at(gW0, P + tr[:, 1], gh1)
    for i, G in enumerate([gW0, gW1, gW2]):
        m[i] = .9 * m[i] + .1 * G; v[i] = .98 * v[i] + .02 * G * G
        W[i] = W[i] * dt(1 - lr * WD) - dt(lr) * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .98 ** t)) + dt(1e-8))
    if t % EVERY == 0:
        zt = fwd(te)[2]; zy = zt[np.arange(len(yte)), yte]
        rank = (zt > zy[:, None]).sum(1) + 0.5 * ((zt == zy[:, None]).sum(1) - 1)  # 0 = top, P-1 = bottom
        above0 = ((zt > zy[:, None]) & Z0).sum(1); within_log.append(np.mean(1 - above0 / np.maximum(Z0.sum(1) - 1, 1)))
        seenbelow_log.append(((zt < zy[:, None]) & ~Z0).sum() / (~Z0).sum())
        steps_log.append(t); rank_log.append(rank.astype(np.float32)); correct_hist.append(zt.argmax(1) == yte)
        acc_log.append((zt.argmax(1) == yte).mean()); tracc_log.append((z.argmax(1) == ytr).mean())
zt = fwd(te)[2]
np.savez(OUT, steps=np.array(steps_log), rank=np.array(rank_log), correct=np.array(correct_hist), acc=np.array(acc_log),
         tracc=np.array(tracc_log), te=te, yte=yte, tr=tr, ytr=ytr, rowseen=rowseen, colseen=colseen, zt_final=zt, P=P, within=np.array(within_log), seenbelow=np.array(seenbelow_log))
print(OUT, 'final test acc %.3f train acc %.3f' % (acc_log[-1], tracc_log[-1]))
