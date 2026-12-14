import sys, numpy as np
sys.path.insert(0, '.')
from seqlib import *
K = 6
N = 3000
P, ans = make_trees(N, K=K, seed=0)
logP = [np.log(p) for p in P]
s0 = seq_probs(P)
q = ans_marginal(s0, ans, K)
qleaf = np.take_along_axis(q, ans, 1)
top = q.argmax(1)
seqmode_ans = ans[np.arange(N), s0.argmax(1)]
dis = seqmode_ans != top
# greedy (temperature -> 0) answer
greedy = temp_family(P, 60.0)
greedy_ans = ans[np.arange(N), greedy.argmax(1)]
print(f"trees: {N}; majority answer mass mean {q.max(1).mean():.3f}")
print(f"single most likely sequence gives a non-majority answer in {dis.mean():.3f} of trees")
print(f"greedy decoding gives a non-majority answer in {(greedy_ans!=top).mean():.3f}")

def kl(a, b):
    return (a * (np.log(a + 1e-300) - np.log(b + 1e-300))).sum(1)

grid = np.concatenate([np.linspace(1, 4, 31), np.linspace(4.5, 30, 52)])
bgrid = np.geomspace(0.003, 3, 80)
fams = {
  'temp': [temp_family(P, a) for a in grid],
  'power': [power_family(s0, a) for a in grid],
  'tilt': [tilt_family(s0, qleaf, b) for b in bgrid],
}
def answer_dist(pi):
    return ans_marginal(pi, ans, K)

def report(pi, tag):
    acc = (pi * qleaf).sum(1).mean()  # expected reward
    am = answer_dist(pi)
    out = [f"{tag:>22} reward {acc:.3f} topans-mass {am[np.arange(N), top].mean():.3f}"]
    for name, F in fams.items():
        kls = np.array([kl(pi, f).mean() for f in F])  # global single parameter
        i = kls.argmin()
        f = F[i]
        # answer-level KL as well
        akl = kl(am, answer_dist(f)).mean()
        prm = grid[i] if name != 'tilt' else bgrid[i]
        out.append(f"{name}: seqKL {kls[i]:.3f} (param {prm:.3g}, ansKL {akl:.3f}, dis-trees topmass {answer_dist(f)[dis][:, None].shape and answer_dist(f)[np.arange(N), top][dis].mean():.2f})")
    out.append(f"RL dis-trees topmass {am[np.arange(N), top][dis].mean():.2f}")
    # within-answer path entropy for top answer (relative to base)
    mask = (ans == top[:, None])
    def went(x):
        y = x * mask; y = y / y.sum(1, keepdims=True)
        return -(y * np.log(y + 1e-300)).sum(1).mean()
    out.append(f"within-top-answer path entropy {went(pi):.3f} (base {went(s0):.3f})")
    print(" | ".join(out))

report(s0, 'base')
for beta, lr in [(0.0, 20.0), (0.1, 20.0)]:
    theta = [l.copy() for l in logP]
    chk = {30, 100, 300, 1000, 3000}
    for t in range(1, 3001):
        g, pis = exact_grad(theta, logP, qleaf, beta)
        for d in range(D):
            theta[d] += lr * g[d]
        if t in chk:
            report(seq_probs([softmax(x) for x in theta]), f"exact b={beta} t={t}")
