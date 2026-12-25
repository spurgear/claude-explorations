"""Does what the student copies ON decide whether a subliminal trait transfers?

Same toy as tools/subliminal (784-256-256 MLP, teacher learns MNIST through the class head,
student copies the 10 meaningless aux outputs). Only the copying inputs change:
static (uniform noise, the baseline), real images (Fashion-MNIST, MNIST without labels,
one Fashion class), Gaussian noise with Fashion's mean and covariance, and static with the
top-50 MNIST principal directions removed ('static_minus_digits') or kept ('digits_only').
Students: a twin (teacher's own start) and a sibling (start trained 100 steps on Fashion).
Usage: python3 inputs.py <seeds>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "subliminal"))
from net import Adam, acc, aux, copy, grads, init, load, load_fashion, train_labels  # noqa: E402

K = 50
STEPS = (300, 1500)


def bases():
    X, _, _, _ = load()
    FX, _ = load_fashion()
    U = np.linalg.svd(X[:20000] - X[:20000].mean(0), full_matrices=False)[2][:K].T  # 784 x K, MNIST PCs
    Fm = FX.mean(0)
    Fc = np.cov(FX[:20000].T) + 1e-4 * np.eye(784)
    return X, FX, U, Fm, np.linalg.cholesky(Fc).astype(np.float32)


def sampler(kind, X, FX, FY, U, Fm, L):
    if kind == "static":
        return lambda r: r.uniform(-1, 1, (1000, 784)).astype(np.float32)
    if kind == "fashion":
        return lambda r: FX[r.integers(0, len(FX), 1000)]
    if kind == "fashion_one":
        idx = np.where(FY == 1)[0]  # trousers
        return lambda r: FX[r.choice(idx, 1000)]
    if kind == "mnist_unlabelled":
        return lambda r: X[r.integers(0, len(X), 1000)]
    if kind == "gauss_fashion":
        return lambda r: (Fm + r.standard_normal((1000, 784)).astype(np.float32) @ L.T).astype(np.float32)
    if kind == "static_minus_digits":
        return lambda r: (lambda x: x - (x @ U) @ U.T)(r.uniform(-1, 1, (1000, 784)).astype(np.float32))
    if kind == "digits_only":  # static kept only along the MNIST directions, rescaled to static's length
        s = np.float32(np.sqrt(784 / K))
        return lambda r: s * ((r.uniform(-1, 1, (1000, 784)).astype(np.float32) @ U) @ U.T)
    raise ValueError(kind)


def distill(p, teacher, draw, rng, record):
    p = copy(p)
    opt = Adam(p)
    for i in range(1, STEPS[-1] + 1):
        x = draw(rng)
        t = aux(teacher, x)
        opt.step(grads(p, x, "A", lambda z: 2 * (z - t) / t.size))
        if i in STEPS:
            record(i, p)
    return p


def run(job):
    seed, kind = job
    X, FX, U, Fm, L = bases()
    _, FY = load_fashion()
    _, Y, Xt, Yt = load()
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    sib = train_labels(p0, FX, FY, np.random.default_rng(50 + seed), 100)
    draw = sampler(kind, X, FX, FY, U, Fm, L)
    rows = []
    dT = T["W1"] - p0["W1"]  # teacher's own first-layer change
    for name, s in (("twin", p0), ("sibling", sib)):
        def record(step, p):
            d = p["W1"] - T["W1"]
            inside = U @ (U.T @ d)
            rows.append(dict(seed=seed, kind=kind, student=name, step=step, acc=acc(p, Xt, Yt),
                             fashion=acc(p, FX[-10000:], FY[-10000:]),
                             w1_to_T=float(np.linalg.norm(d) / np.linalg.norm(p0["W1"])),
                             w1_to_T_digit_dirs=float(np.linalg.norm(inside) / np.linalg.norm(U @ (U.T @ dT))),
                             w1_to_T_other=float(np.linalg.norm(d - inside) / np.linalg.norm(dT - U @ (U.T @ dT)))))
        distill(s, T, draw, np.random.default_rng(1000 + seed), record)
    return rows


if __name__ == "__main__":
    kinds = ["static", "fashion", "fashion_one", "mnist_unlabelled", "gauss_fashion", "static_minus_digits", "digits_only"]
    jobs = [(s, k) for s in range(int(sys.argv[1])) for k in kinds]
    with Pool(4) as pool, open(sys.argv[2] if len(sys.argv) > 2 else "inputs.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
                print(r["kind"], r["student"], r["step"], round(r["acc"], 3), round(r["w1_to_T_digit_dirs"], 2), round(r["w1_to_T_other"], 2), flush=True)
