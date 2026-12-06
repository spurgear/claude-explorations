# Exp 2b: does a higher LR make same-init forks unstable (Frankle's k=0 instability)?
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from lmc import *
X, y, Xt, yt = teacher()
for lr in [2e-3, 1e-2, 3e-2]:
    for k in [0, 200]:
        bs = []
        for rep in range(2):
            p = init(256, 7 + rep); st = None
            if k: p, st = train(p, X, y, k, seed=50 + rep, lr=lr)
            import copy as cp
            a, _ = train(copy(p), X, y, 3000, seed=60 + rep, state=cp.deepcopy(st), lr=lr)
            b, _ = train(copy(p), X, y, 3000, seed=70 + rep, state=cp.deepcopy(st), lr=lr)
            bn, _, acc = barrier(a, b, Xt, yt); bs.append((bn, acc[0], acc[5]))
        r = np.mean(bs, 0)
        print(f"lr={lr:g} k={k}: barrier {r[0]:.3f} endpoint acc {r[1]:.3f} mid acc {r[2]:.3f}", flush=True)
