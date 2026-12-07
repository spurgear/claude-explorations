# Robustness check for forks.py: 3 seeds at s=0 and s=4, and a fairer data-parallel baseline
# (linear LR decay to 0, which removes the constant-LR noise floor that averaging also removes).
import sys, copy as cp, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from lmc import init, train, loss_acc, copy, avg
from forks_lib import domain, delta, addd
H, K, T = 256, 500, 3000
s = float(sys.argv[3])
XA, yA = domain(s, +1, 50000, 1); XB, yB = domain(s, -1, 50000, 2)
tests = [domain(s, +1, 10000, 3), domain(s, -1, 10000, 4)]
Xmix, ymix = np.concatenate([XA, XB]), np.concatenate([yA, yB])
def ml(p): return np.mean([loss_acc(p, *t)[0] for t in tests])
def decay_train(p, X, y, steps, seed, st, bs=128):
    r = np.random.default_rng(seed)
    for i in range(steps): p, st = train(p, X, y, 1, seed=int(r.integers(1e9)), lr=2e-3 * (1 - i / steps), state=st, bs=bs)
    return p, st
res = {}
for rep in range(3):
    seed, st = train(init(H, 100 + rep), Xmix, ymix, K, seed=200 + rep)
    dp, _ = train(copy(seed), Xmix, ymix, T, seed=300 + rep, bs=256, state=cp.deepcopy(st))
    dpd, _ = decay_train(copy(seed), Xmix, ymix, T, 400 + rep, cp.deepcopy(st), bs=256)
    a, _ = train(copy(seed), XA, yA, T, seed=500 + rep, state=cp.deepcopy(st))
    b, _ = train(copy(seed), XB, yB, T, seed=600 + rep, state=cp.deepcopy(st))
    orc = np.mean([loss_acc(a, *tests[0])[0], loss_acc(b, *tests[1])[0]])
    g = copy(seed); ws = [cp.deepcopy(st), cp.deepcopy(st)]
    for rnd in range(T // 250):
        outs = []
        for w, (X, y) in enumerate([(XA, yA), (XB, yB)]):
            p, ws[w] = train(copy(g), X, y, 250, seed=7000 + 100 * rep + 10 * rnd + w, state=ws[w]); outs.append(p)
        g = avg(outs)
    for k, v in [("DP const LR", ml(dp)), ("DP linear decay", ml(dpd)), ("uniform avg (one-shot)", ml(avg([a, b]))),
                 ("oracle-routed experts", orc), ("DiLoCo-avg H=250", ml(g))]:
        res.setdefault(k, []).append(v)
print(f"s={s}: mean test loss over 3 seeds (min-max)")
for k, v in res.items(): print(f"  {k:24s} {np.mean(v):.3f}  ({min(v):.3f}-{max(v):.3f})", flush=True)
