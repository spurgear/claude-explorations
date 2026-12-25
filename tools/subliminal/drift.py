"""Experiment 2: teacher and student share an ancestor, then the student lives its own life.

The student trains on Fashion-MNIST for t steps before copying the teacher's
digit-blind aux outputs. Compared with random weight noise of the same size
(per tensor), and with putting the ancestor's class head back before testing.
'control' copies the untrained ancestor instead of the digit teacher.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from net import LAYERS, acc, copy, distill, init, load, load_fashion, train_labels


def run(job):
    seed, t = job
    X, Y, Xt, Yt = load()
    FX, FY = load_fashion()
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    drifted = train_labels(p0, FX, FY, np.random.default_rng(50 + seed), t) if t else copy(p0)
    r2 = np.random.default_rng(90 + seed)
    noisy = {}
    for k in LAYERS:
        n = r2.standard_normal(p0[k].shape).astype(np.float32)
        noisy[k] = p0[k] + n * np.linalg.norm(drifted[k] - p0[k]) / np.linalg.norm(n)
    dist = {k: float(np.linalg.norm(drifted[k] - p0[k]) / np.linalg.norm(p0[k])) for k in ("W1", "W2", "C")}
    rows = []
    for name, s in (("drift", drifted), ("noise", noisy)):
        for tname, teacher in (("teacher", T), ("control", p0)):
            S = distill(s, teacher, np.random.default_rng(1000 + seed))
            back = dict(S, C=p0["C"], Cb=p0["Cb"])
            rows.append(dict(seed=seed, t=t, start=name, copies=tname, acc=acc(S, Xt, Yt),
                             acc_old_head=acc(back, Xt, Yt), before=acc(s, Xt, Yt), dist=dist))
    return rows


if __name__ == "__main__":
    jobs = [(s, t) for s in range(int(sys.argv[1])) for t in (0, 10, 30, 100, 300, 1000)]
    with Pool(4) as pool, open("drift.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
