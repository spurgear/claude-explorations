# Exp 1: barrier between independently initialised nets, by width, before/after alignment.
import sys, numpy as np, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.')
from lmc import *
X, y, Xt, yt = teacher()
for H in [16, 64, 256, 1024]:
    rows = []
    for pair in range(2):
        a, _ = train(init(H, 100 + 2 * pair), X, y, 4000, seed=1 + 2 * pair)
        b, _ = train(init(H, 101 + 2 * pair), X, y, 4000, seed=2 + 2 * pair)
        la, aa = loss_acc(a, Xt, yt); lb, ab = loss_acc(b, Xt, yt)
        bn, _, accn = barrier(a, b, Xt, yt)
        bw, _, accw = barrier(a, weight_match(a, b), Xt, yt)
        bact, _, acca = barrier(a, act_match(a, b, X[:5000]), Xt, yt)
        rows.append((la, lb, aa, ab, bn, accn[5], bw, accw[5], bact, acca[5]))
    r = np.mean(rows, 0)
    print(f"H={H:5d} endpoint loss {r[0]:.3f}/{r[1]:.3f} acc {r[2]:.3f}/{r[3]:.3f} | barrier naive {r[4]:.3f} (mid acc {r[5]:.3f}) | weight-match {r[6]:.3f} ({r[7]:.3f}) | act-match {r[8]:.3f} ({r[9]:.3f})", flush=True)
