# Fork-and-merge on a toy: two "domains" (inputs shifted by +/- s along one direction, same teacher labels).
# Compares, at equal compute: joint data-parallel training, one-shot uniform average (BTM-style),
# task arithmetic (sum of deltas), output ensemble, oracle-routed experts (MoE ceiling), and DiLoCo
# (2 workers, sync every Hs steps; plain averaging or Nesterov outer step).
import sys, copy as cp, numpy as np
sys.path.insert(0, sys.argv[1])
from lmc import init, train, loss_acc, forward, copy, avg, DIN, NC

def teacher_w(seed=0):
    r = np.random.default_rng(seed)
    return r.normal(size=(DIN, 64)) / np.sqrt(DIN), r.normal(size=(64, NC)) / 8
W1, W2 = teacher_w()
u = np.zeros(DIN, np.float32); u[0] = 1
def domain(s, sign, n, seed):
    r = np.random.default_rng(seed)
    X = (r.normal(size=(n, DIN)) + sign * s * u).astype(np.float32)
    return X, np.argmax(np.maximum(X @ W1, 0) @ W2, 1)

def ens_loss_acc(ps, X, y):
    P = 0
    for p in ps:
        z = forward(p, X)[-1]; z = z - z.max(1, keepdims=True); e = np.exp(z); P = P + e / e.sum(1, keepdims=True)
    P /= len(ps); return -np.log(P[np.arange(len(y)), y] + 1e-12).mean(), (P.argmax(1) == y).mean()

def delta(a, b): return [{k: a[i][k] - b[i][k] for k in a[i]} for i in range(len(a))]
def addd(p, ds, c=1.0): return [{k: p[i][k] + c * sum(d[i][k] for d in ds) for k in p[i]} for i in range(len(p))]

def evaluate(name, fn, tests):
    r = [fn(X, y) for X, y in tests]       # per-domain (A, B)
    print(f"  {name:28s} lossA {r[0][0]:.3f} lossB {r[1][0]:.3f} | mean loss {np.mean([a for a,_ in r]):.3f} acc {np.mean([b for _,b in r]):.3f}", flush=True)

H, K, T = 256, 500, 3000
mode = "shift"
for s in [float(v) for v in sys.argv[2].split(",")]:   # e.g. 0,1,2,4
    XA, yA = domain(s, +1, 50000, 1); XB, yB = domain(s, -1, 50000, 2)
    tests = [domain(s, +1, 10000, 3), domain(s, -1, 10000, 4)]
    Xmix, ymix = np.concatenate([XA, XB]), np.concatenate([yA, yB])
    seed, st = train(init(H, 0), Xmix, ymix, K, seed=10)
    print(f"shift s={s}  (seed: {K} steps on mixed data; then {T} steps per worker)")
    evaluate("seed only", lambda X, y: loss_acc(seed, X, y), tests)
    if mode == "shift":
        dp, _ = train(copy(seed), Xmix, ymix, T, seed=11, bs=256, state=cp.deepcopy(st))
        evaluate("joint, batch 256 (DP)", lambda X, y: loss_acc(dp, X, y), tests)
        a, _ = train(copy(seed), XA, yA, T, seed=12, state=cp.deepcopy(st))
        b, _ = train(copy(seed), XB, yB, T, seed=13, state=cp.deepcopy(st))
        m = avg([a, b]); ta = addd(seed, [delta(a, seed), delta(b, seed)])
        evaluate("expert A alone", lambda X, y: loss_acc(a, X, y), tests)
        evaluate("uniform average (BTM)", lambda X, y: loss_acc(m, X, y), tests)
        evaluate("task arithmetic (sum)", lambda X, y: loss_acc(ta, X, y), tests)
        evaluate("output ensemble", lambda X, y: ens_loss_acc([a, b], X, y), tests)
        r = [loss_acc(a, *tests[0]), loss_acc(b, *tests[1])]
        print(f"  {'oracle-routed experts':28s} lossA {r[0][0]:.3f} lossB {r[1][0]:.3f} | mean loss {np.mean([x for x,_ in r]):.3f} acc {np.mean([x for _,x in r]):.3f}")
    Hs_list = [10, 50, 250, 1000, 3000] if mode == "shift" else [3000]
    for outer in ["avg", "nesterov"]:
        for Hs in Hs_list:
            g = copy(seed); mom = None; ws = [cp.deepcopy(st), cp.deepcopy(st)]
            for rnd in range(T // Hs):
                outs = []
                for w, (X, y) in enumerate([(XA, yA), (XB, yB)]):
                    p, ws[w] = train(copy(g), X, y, Hs, seed=1000 * rnd + w, state=ws[w]); outs.append(p)
                d = delta(avg(outs), g)                       # minus outer gradient
                if outer == "avg": g = addd(g, [d])
                else:
                    mom = d if mom is None else [{k: 0.9 * mom[i][k] + d[i][k] for k in d[i]} for i in range(len(d))]
                    nest = [{k: d[i][k] + 0.9 * mom[i][k] for k in d[i]} for i in range(len(d))]
                    g = addd(g, [nest], 0.7)
            evaluate(f"DiLoCo-{outer} H={Hs}", lambda X, y: loss_acc(g, X, y), tests)
