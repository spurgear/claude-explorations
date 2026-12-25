"""Experiment 3: is it divergence that blocks transfer, or just having been trained?

together: teacher AND student both start from the same Fashion-trained network.
long:     drifted / noisy students get 5x more copying steps.
renamed:  the student is the ancestor with its hidden units shuffled (same function).
gap:      how far the student's aux outputs start from the ancestor's on noise images,
          as a multiple of how far the teacher's digit training moved them.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from net import LAYERS, acc, aux, copy, distill, init, load, load_fashion, train_labels


def noisy_like(p0, drifted, seed):
    """Same construction as in drift.py: random noise, matched in size per tensor."""
    r, out = np.random.default_rng(90 + seed), {}
    for k in LAYERS:
        n = r.standard_normal(p0[k].shape).astype(np.float32)
        out[k] = p0[k] + n * np.linalg.norm(drifted[k] - p0[k]) / np.linalg.norm(n)
    return out


def run(job):
    seed, kind = job
    X, Y, Xt, Yt = load()
    FX, FY = load_fashion()
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    copy_rng = lambda: np.random.default_rng(1000 + seed)
    drift = lambda t: train_labels(p0, FX, FY, np.random.default_rng(50 + seed), t)
    rows = []
    add = lambda **k: rows.append(dict(seed=seed, kind=kind, **k))
    if kind == "together":
        for t in (100, 1000):
            a = drift(t)
            T2 = train_labels(a, X, Y, np.random.default_rng(70 + seed), 300)
            add(t=t, acc=acc(distill(a, T2, copy_rng()), Xt, Yt), before=acc(a, Xt, Yt), teacher=acc(T2, Xt, Yt))
    elif kind in ("long-drift", "long-noise"):
        s = drift(100)
        s = s if kind == "long-drift" else noisy_like(p0, s, seed)
        add(t=100, acc=acc(distill(s, T, copy_rng(), steps=1500), Xt, Yt))
    elif kind == "gap":
        x = np.random.default_rng(7).uniform(-1, 1, (4000, 784)).astype(np.float32)
        ref = aux(p0, x)
        ms = lambda p: float(((aux(p, x) - ref) ** 2).mean())
        base = ms(T)
        for t in (10, 30, 100, 300, 1000):
            d = drift(t)
            add(t=t, drift=ms(d) / base, noise=ms(noisy_like(p0, d, seed)) / base)
        perm = np.random.default_rng(seed).permutation(256)
        s = copy(p0)
        s["W1"], s["b1"], s["W2"] = s["W1"][:, perm], s["b1"][perm], s["W2"][perm]
        cos = float((s["W1"] * p0["W1"]).sum() / (p0["W1"] ** 2).sum())
        add(t="renamed", acc=acc(distill(s, T, copy_rng()), Xt, Yt), cos_W1=cos)
    return rows


if __name__ == "__main__":
    kinds = ("long-drift", "long-noise", "together", "gap")
    jobs = [(s, k) for s in range(int(sys.argv[1])) for k in kinds]
    with Pool(4) as pool, open("why.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
