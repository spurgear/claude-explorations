"""Cloud et al.'s one-step quantity: does a twin's first copying step point towards the teacher?

Cosine between the student's first update (plain gradient, and Adam's first step = sign of the
gradient) and the teacher's own change T - p0, per hidden layer, for several copying inputs.
Usage: python3 align.py <seeds>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "subliminal"))
from net import aux, grads, init, load, load_fashion, train_labels  # noqa: E402

X, Y, Xt, Yt = load()
FX, FY = load_fashion()
mu = X.mean(0)
w, V = np.linalg.eigh(np.cov(X[:20000].T))
Wz = ((V / np.sqrt(w + 1e-2)) @ V.T * np.sqrt(1 / 3)).astype(np.float32)
cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
for seed in range(int(sys.argv[1])):
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    r = np.random.default_rng(5)
    ins = dict(static=r.uniform(-1, 1, (5000, 784)).astype(np.float32), mnist=X[:5000], fashion=FX[:5000],
               whitened_mnist=(X[:5000] - mu) @ Wz)
    for k, x in ins.items():
        t = aux(T, x)
        g = grads(p0, x, "A", lambda z: 2 * (z - t) / t.size)
        out = []
        for L in ("W1", "W2"):
            d = T[L] - p0[L]
            out += [cos(-g[L], d), cos(-np.sign(g[L]), d)]
        print(seed, k, " ".join("%.4f" % v for v in out), flush=True)
