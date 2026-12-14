"""Which path wins inside the majority answer, and does sampled REINFORCE match the exact flow?"""
import sys, numpy as np
sys.path.insert(0, '.')
from seqlib import *
K = 6; N = 3000
P, ans = make_trees(N, K=K, seed=0)
logP = [np.log(p) for p in P]
s0 = seq_probs(P); q = ans_marginal(s0, ans, K)
qleaf = np.take_along_axis(q, ans, 1); top = q.argmax(1)
mask = ans == top[:, None]
idx = np.arange(N)

def within(x):
    y = x * mask; return y / y.sum(1, keepdims=True)
def went(x):
    y = within(x); return -(y * np.log(y + 1e-300)).sum(1)

# base-side predictors of which top-answer leaf wins
# (a) highest base prob among top-answer leaves
pred_prob = np.where(mask, s0, -1).argmax(1)
# (b) "purity" chain: at each node pick the child with highest base share of the top answer
#     i.e. P_base(top answer | child) greedy
def purity_greedy():
    node = np.zeros(N, int)
    for d in range(D):
        best = None
        vals = []
        for c in range(B):
            child = node * B + c
            span = B ** (D - d - 1)
            lo = child * span
            sl = np.stack([s0[idx, lo + j] for j in range(span)], 1)
            ml = np.stack([mask[idx, lo + j] for j in range(span)], 1)
            vals.append((sl * ml).sum(1) / sl.sum(1))
        vals = np.stack(vals, 1)
        node = node * B + vals.argmax(1)
    return node
pred_pure = purity_greedy()

def run(mode, beta, lr, steps, seed=1):
    rng = np.random.default_rng(seed)
    theta = [l.copy() for l in logP]
    for t in range(steps):
        if mode == 'exact':
            g, _ = exact_grad(theta, logP, qleaf, beta)
        else:
            g, _ = sampled_grad(theta, q, ans, rng, G=8, beta=beta, logP=logP)
        for d in range(D): theta[d] += lr * g[d]
    return seq_probs([softmax(x) for x in theta])

for mode, beta, lr, steps in [('exact', 0.0, 20.0, 3000), ('sampled', 0.0, 1.0, 3000), ('sampled', 0.0, 1.0, 10000), ('sampled', 0.1, 1.0, 10000)]:
    pi = run(mode, beta, lr, steps)
    am = ans_marginal(pi, ans, K)
    win = pi.argmax(1)
    collapsed = within(pi).max(1) > 0.9
    print(f"{mode:7} beta={beta} steps={steps}: reward {(pi*qleaf).sum(1).mean():.3f}, mass on majority answer {am[idx, top].mean():.3f}, "
          f"mode answer = majority in {(am.argmax(1)==top).mean():.3f}; within-answer path entropy {went(pi).mean():.3f} (base {went(s0).mean():.3f}); "
          f"collapsed (>0.9 on one path) {collapsed.mean():.3f}; of those, winner = most likely base path {(win==pred_prob)[collapsed].mean():.3f}, = purity-greedy path {(win==pred_pure)[collapsed].mean():.3f}")
# chance baseline: avg 1/(number of top-answer leaves)
print(f"chance of guessing winner uniformly among top-answer leaves: {(1/mask.sum(1)).mean():.3f}")
print(f"most-likely-path and purity-greedy agree in {(pred_prob==pred_pure).mean():.3f}")
