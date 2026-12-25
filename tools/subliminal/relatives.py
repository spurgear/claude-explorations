"""Experiment 1: how much of the student's init must match the teacher's?"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from net import HEADS, HIDDEN, LAYERS, acc, distill, init, load, mix, train_labels

CS = (1, 0.98, 0.95, 0.9, 0.8, 0.6, 0.3, 0)
GROUPS = {"all": LAYERS, "hidden": HIDDEN, "heads": HEADS, "class": ("C", "Cb"), "aux": ("A", "Ab")}


def run(seed):
    X, Y, Xt, Yt = load()
    rng = np.random.default_rng(seed)
    p0, q = init(rng), init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    rows = [dict(seed=seed, group="teacher", c=1, acc=acc(T, Xt, Yt), start=acc(p0, Xt, Yt))]
    for g, keys in GROUPS.items():
        for c in CS if g in ("all", "hidden", "heads") else (0.8, 0):
            if c == 1 and g != "all":
                continue
            s = mix(p0, q, c, keys)
            S = distill(s, T, np.random.default_rng(1000 + seed))
            rows.append(dict(seed=seed, group=g, c=c, acc=acc(S, Xt, Yt), start=acc(s, Xt, Yt)))
    return rows


if __name__ == "__main__":
    with Pool(4) as pool, open("relatives.jsonl", "w") as f:
        for rows in pool.imap_unordered(run, range(int(sys.argv[1]))):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
