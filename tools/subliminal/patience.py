"""Experiment 4: with more copying steps, which students eventually get the trait?"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from net import HIDDEN, LAYERS, acc, distill, init, load, load_fashion, mix, train_labels

STEPS = (30, 100, 300, 600, 1000, 1500, 2100)
CASES = ("twin", "drift100", "drift1000", "all0.6", "hidden0", "stranger")


def run(job):
    seed, case = job
    X, Y, Xt, Yt = load()
    rng = np.random.default_rng(seed)
    p0, q = init(rng), init(rng)
    T = train_labels(p0, X, Y, rng, 300)
    if case.startswith("drift"):
        s = train_labels(p0, *load_fashion(), np.random.default_rng(50 + seed), int(case[5:]))
    else:
        s = {"twin": p0, "all0.6": mix(p0, q, 0.6), "hidden0": mix(p0, q, 0, HIDDEN),
             "stranger": mix(p0, q, 0, LAYERS)}[case]
    curve = {}

    def probe(i, p):
        if i in STEPS:
            curve[i] = round(acc(p, Xt, Yt), 4)
    distill(s, T, np.random.default_rng(1000 + seed), steps=STEPS[-1], probe=probe)
    return dict(seed=seed, case=case, curve=curve)


if __name__ == "__main__":
    jobs = [(s, c) for s in range(int(sys.argv[1])) for c in CASES]
    with Pool(4) as pool, open("patience.jsonl", "w") as f:
        for r in pool.imap_unordered(run, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
