"""Twins copying on noise with a controlled spread of directions.

span_k: uniform static projected onto the top-k MNIST principal directions, rescaled to static's
total variance (isotropic inside the span, nothing outside). span_784 is plain static.
gauss_mnist: Gaussian noise with MNIST's mean and covariance (the shape of real digits, no digits).
Usage: python3 sweep.py <seeds> <out>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "subliminal"))
from inputs import distill  # noqa: E402
from net import acc, init, load, train_labels  # noqa: E402


def run(job):
    seed, kind = job
    X, Y, Xt, Yt = load()
    if kind.startswith("span_"):
        k = int(kind[5:])
        V = np.linalg.svd(X[:20000] - X[:20000].mean(0), full_matrices=False)[2][:k].T
        s = np.float32(np.sqrt(784 / k))
        draw = (lambda r: r.uniform(-1, 1, (1000, 784)).astype(np.float32)) if k == 784 else \
            (lambda r: s * ((r.uniform(-1, 1, (1000, 784)).astype(np.float32) @ V) @ V.T))
    else:
        mu = X.mean(0)
        L = np.linalg.cholesky(np.cov(X[:20000].T) + 1e-4 * np.eye(784)).astype(np.float32)
        draw = lambda r: mu + r.standard_normal((1000, 784)).astype(np.float32) @ L.T
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    rows = []
    distill(p0, T, draw, np.random.default_rng(1000 + seed),
            lambda step, p: rows.append(dict(seed=seed, kind=kind, step=step, acc=acc(p, Xt, Yt))))
    return rows


if __name__ == "__main__":
    kinds = ["span_10", "span_50", "span_150", "span_300", "span_784", "gauss_mnist"]
    jobs = [(s, k) for s in range(int(sys.argv[1])) for k in kinds]
    with Pool(4) as pool, open(sys.argv[2], "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
                print(r["kind"], r["step"], round(r["acc"], 3), flush=True)
