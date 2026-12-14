"""Mechanism check: within-answer collapse should grow with how long the value stays below the
top answer's value, i.e. with how uncertain the majority answer is (low q_top / small margin).
Also: a 2-option toy of the softmax 'rich get richer' drift."""
import sys, numpy as np
sys.path.insert(0, '.')
from seqlib import *
K = 6; N = 3000
P, ans = make_trees(N, K=K, seed=0)
logP = [np.log(p) for p in P]
s0 = seq_probs(P); q = ans_marginal(s0, ans, K)
qleaf = np.take_along_axis(q, ans, 1); top = q.argmax(1); idx = np.arange(N)
mask = ans == top[:, None]
def went(x):
    y = x * mask; y = y / y.sum(1, keepdims=True); return -(y * np.log(y + 1e-300)).sum(1)
theta = [l.copy() for l in logP]
for t in range(1000):
    g, _ = exact_grad(theta, logP, qleaf, 0.0)
    for d in range(D): theta[d] += 20.0 * g[d]
pi = seq_probs([softmax(x) for x in theta])
loss = went(s0) - went(pi)   # entropy lost inside the majority answer
qs = np.sort(q, 1); margin = qs[:, -1] - qs[:, -2]
from numpy import corrcoef
def spearman(a, b):
    ra = a.argsort().argsort(); rb = b.argsort().argsort(); return corrcoef(ra, rb)[0, 1]
print(f"Spearman(entropy lost, q_top) = {spearman(loss, q[idx, top]):.3f}")
print(f"Spearman(entropy lost, top-2 margin) = {spearman(loss, margin):.3f}")
print(f"Spearman(entropy lost, base within-answer entropy) = {spearman(loss, went(s0)):.3f}")
# relative loss
rel = loss / np.maximum(went(s0), 1e-9)
ok = went(s0) > 0.3
print(f"Spearman(relative loss, q_top) [base entropy>0.3, n={ok.sum()}] = {spearman(rel[ok], q[idx, top][ok]):.3f}")
for lo, hi in [(0, .3), (.3, .45), (.45, .6), (.6, 1.01)]:
    m = ok & (q[idx, top] >= lo) & (q[idx, top] < hi)
    print(f"  q_top in [{lo},{hi}): n={m.sum()}, kept {1-rel[m].mean():.2f} of within-answer entropy")

# two equal-value options a (p=.6 of the good mass) and b (.4), plus a bad option; exact PG flow
print("\nTwo equally correct paths (base 0.3 and 0.2) + a wrong one (0.5), reward 1 vs 0, exact PG:")
th = np.log(np.array([0.3, 0.2, 0.5]))
for t in range(4001):
    p = softmax(th)
    if t in (0, 50, 200, 1000, 4000):
        print(f"  t={t}: p={np.round(p,3)}, share of correct mass on path a = {p[0]/(p[0]+p[1]):.3f}")
    r = np.array([1., 1., 0.]); V = (p * r).sum()
    th += 0.5 * p * (r - V)
