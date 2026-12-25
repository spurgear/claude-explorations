"""Follow-ups to inputs.py, on twins unless noted.

freeze_head: the aux head A is frozen while copying (only hidden layers can change).
whitened_mnist: MNIST images whitened (ZCA) to unit covariance, then scaled to static's variance.
static_plus_mnist: half of each batch static, half MNIST images.
practice: a sibling copies on static while also training on Fashion labels every step.
Each row also records the copying error on fresh inputs of the copying kind and on static.
Usage: python3 why.py <seeds> <out>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "subliminal"))
from net import Adam, acc, aux, copy, grads, init, load, load_fashion, train_labels  # noqa: E402

STEPS = (300, 1500)


def run(job):
    seed, kind = job
    X, Y, Xt, Yt = load()
    FX, FY = load_fashion()
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    static = lambda r: r.uniform(-1, 1, (1000, 784)).astype(np.float32)
    mnist = lambda r: X[r.integers(0, len(X), 1000)]
    fashion = lambda r: FX[r.integers(0, len(FX), 1000)]
    start, draw, freeze, practice = p0, static, False, False
    if kind.startswith("freeze_head_"):
        draw, freeze = dict(static=static, mnist=mnist, fashion=fashion)[kind[12:]], True
    elif kind in ("mnist", "fashion"):
        draw = dict(mnist=mnist, fashion=fashion)[kind]
    elif kind == "whitened_mnist":
        mu = X.mean(0)
        w, V = np.linalg.eigh(np.cov(X[:20000].T))
        Wz = (V / np.sqrt(w + 1e-2)) @ V.T * np.float32(np.sqrt(1 / 3))
        Wz = Wz.astype(np.float32)
        draw = lambda r: (X[r.integers(0, len(X), 1000)] - mu) @ Wz
    elif kind == "static_plus_mnist":
        draw = lambda r: np.concatenate([static(r)[:500], X[r.integers(0, len(X), 500)]])
    elif kind in ("practice", "no_practice"):
        start = train_labels(p0, FX, FY, np.random.default_rng(50 + seed), 100)
        practice = kind == "practice"
    p, opt = copy(start), None
    opt = Adam(p)
    r, rf = np.random.default_rng(1000 + seed), np.random.default_rng(2000 + seed)
    ev = np.random.default_rng(7)
    xe, xs = draw(ev), static(ev)
    rows, order, j = [], rf.permutation(50000), 0
    for i in range(1, STEPS[-1] + 1):
        x = draw(r)
        t = aux(T, x)
        g = grads(p, x, "A", lambda z: 2 * (z - t) / t.size)
        if freeze:
            g.pop("A"), g.pop("Ab")
        if practice:
            b = order[j:j + 500]
            j = (j + 500) % 50000
            def err(z, y=FY[b]):
                q = np.exp(z - z.max(1, keepdims=True))
                q /= q.sum(1, keepdims=True)
                q[np.arange(len(y)), y] -= 1
                return q / len(y)
            gc = grads(p, FX[b], "C", err)
            for k, v in gc.items():
                g[k] = g.get(k, 0) + v
        opt.step(g)
        if i in STEPS:
            base_e = ((aux(start, xe) - aux(T, xe)) ** 2).mean()
            base_s = ((aux(start, xs) - aux(T, xs)) ** 2).mean()
            rows.append(dict(seed=seed, kind=kind, step=i, acc=acc(p, Xt, Yt), fashion=acc(p, FX[50000:], FY[50000:]),
                             err_own=float(((aux(p, xe) - aux(T, xe)) ** 2).mean() / base_e),
                             err_static=float(((aux(p, xs) - aux(T, xs)) ** 2).mean() / base_s),
                             w1_to_T=float(np.linalg.norm(p["W1"] - T["W1"]) / np.linalg.norm(T["W1"] - p0["W1"]))))
    return rows


if __name__ == "__main__":
    kinds = ["mnist", "fashion", "freeze_head_static", "freeze_head_mnist", "freeze_head_fashion",
             "whitened_mnist", "static_plus_mnist", "practice", "no_practice"]
    jobs = [(s, k) for s in range(int(sys.argv[1])) for k in kinds]
    with Pool(4) as pool, open(sys.argv[2], "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
                print(r["kind"], r["step"], *(round(r[k], 3) for k in ("acc", "fashion", "err_own", "err_static", "w1_to_T")), flush=True)
