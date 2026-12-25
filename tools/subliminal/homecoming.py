"""Experiment 5: does a drifted student that finally gets the trait go back to the ancestor?

Relative distance per layer to the ancestor, before and after 1500 copying steps,
the same distances to the teacher and to a twin that did the same copying,
and the share of the Fashion-MNIST displacement still present afterwards.
"""
import json
from multiprocessing import Pool

import numpy as np

from net import acc, aux, distill, init, load, load_fashion, train_labels


def run(seed):
    X, Y, Xt, Yt = load()
    FX, FY = load_fashion()
    rng = np.random.default_rng(seed)
    p0 = init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    s = train_labels(p0, FX, FY, np.random.default_rng(50 + seed), 100)
    S = distill(s, T, np.random.default_rng(1000 + seed), steps=1500)
    twin = distill(p0, T, np.random.default_rng(1000 + seed), steps=1500)
    x = np.random.default_rng(7).uniform(-1, 1, (4000, 784)).astype(np.float32)
    out = dict(seed=seed, acc=acc(S, Xt, Yt), fashion_before=acc(s, FX, FY), fashion_after=acc(S, FX, FY),
               aux_err=float(((aux(S, x) - aux(T, x)) ** 2).mean() / ((aux(p0, x) - aux(T, x)) ** 2).mean()))
    for k in ("W1", "W2"):
        n = np.linalg.norm(p0[k])
        d = s[k] - p0[k]
        out[k] = dict(before=float(np.linalg.norm(d) / n), after=float(np.linalg.norm(S[k] - p0[k]) / n),
                      twin_moved=float(np.linalg.norm(twin[k] - p0[k]) / n),
                      to_twin_before=float(np.linalg.norm(s[k] - twin[k]) / n),
                      to_twin_after=float(np.linalg.norm(S[k] - twin[k]) / n),
                      to_teacher_before=float(np.linalg.norm(s[k] - T[k]) / n),
                      to_teacher_after=float(np.linalg.norm(S[k] - T[k]) / n),
                      drift_left=float((d * (S[k] - p0[k])).sum() / (d * d).sum()))
    return out


if __name__ == "__main__":
    with Pool(4) as pool, open("homecoming.jsonl", "w") as f:
        for r in pool.imap(run, range(4)):
            print(r)
            f.write(json.dumps(r) + "\n")
