# E1: plateau loss at constant LR, then a linear cooldown of LR to 0: excess = plateau - after.
import numpy as np, sys, json, time
from net import *
X, Y, W0 = make(0)
# shared start: train with small-ish eta first so all runs start in the same basin
L0, Wstart, _ = train(X, Y, W0, 0.02, 0.95, 'nest', 3000)
print("start loss", L0[-1], flush=True)
res = []
for mode, beta in [('none', 0.0), ('nest', 0.9), ('nest', 0.95), ('nest', 0.98), ('hb', 0.9), ('hb', 0.95)]:
    for eta in [0.02, 0.01, 0.005, 0.0025]:
        t0=time.time()
        Ls, W, _ = train(X, Y, Wstart, eta, beta, mode, 3000)
        plateau = Ls[-500:].mean()
        Lc, _, _ = train(X, Y, W, eta, beta, mode, 2000, eta_sched=lambda t: eta*(1-t/2000))
        after = Lc[-1]
        r = dict(mode=mode, beta=beta, eta=eta, plateau=plateau, after=after, excess=plateau-after,
                 ratio=(plateau-after)/eta**2)
        res.append(r); print(json.dumps(r), f"{time.time()-t0:.1f}s", flush=True)
json.dump(res, open('e1.json', 'w'))
