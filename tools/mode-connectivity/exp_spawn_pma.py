# Exp 2: Frankle-style spawning: shared start for k steps, then fork with different data order.
# Exp 3: checkpoint averaging along one constant-LR run (PMA-style) vs final and vs a decayed run.
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from lmc import *
X, y, Xt, yt = teacher()
H = 256
for k in [0, 20, 100, 500, 2000]:
    bs = []
    for rep in range(2):
        p = init(H, 7 + rep)
        st = None
        if k: p, st = train(p, X, y, k, seed=50 + rep)
        import copy as cp
        a, _ = train(copy(p), X, y, 3000, seed=60 + rep, state=cp.deepcopy(st))
        b, _ = train(copy(p), X, y, 3000, seed=70 + rep, state=cp.deepcopy(st))
        bn, _, acc = barrier(a, b, Xt, yt)
        bs.append((bn, acc[0], acc[5]))
    r = np.mean(bs, 0)
    print(f"spawn at k={k:5d}: naive barrier {r[0]:.3f}  endpoint acc {r[1]:.3f}  midpoint acc {r[2]:.3f}", flush=True)

# Exp 3
p = init(H, 3)
p, st = train(p, X, y, 3000, seed=5)
pc, stc, ck = train(copy(p), X, y, 2000, seed=6, state=dict(st), ckpt_every=200)
print("const-LR final:      loss %.4f acc %.4f" % loss_acc(pc, Xt, yt))
for N in [2, 5, 10]:
    print(f"avg last {N:2d} ckpts:  loss %.4f acc %.4f" % loss_acc(avg(ck[-N:]), Xt, yt))
# decayed run: same start, linear LR decay to 0 over the 2000 steps
pd = copy(p); import copy as cp; sd = cp.deepcopy(st); r = np.random.default_rng(6)
for s in range(2000):
    pd, sd = train(pd, X, y, 1, seed=int(r.integers(1e9)), lr=2e-3 * (1 - s / 2000), state=sd)
print("linear-decay final:  loss %.4f acc %.4f" % loss_acc(pd, Xt, yt))
