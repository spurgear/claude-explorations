"""Print mean and spread (SD over seeds) for the .jsonl files."""
import json
import sys
from collections import defaultdict

import numpy as np

for fn, keys, vals in (("relatives.jsonl", ("group", "c"), ("start", "acc")),
                       ("drift.jsonl", ("start", "t", "copies"), ("before", "acc", "acc_old_head"))):
    if len(sys.argv) > 1 and fn not in sys.argv:
        continue
    d = defaultdict(list)
    for line in open(fn):
        r = json.loads(line)
        d[tuple(r[k] for k in keys)].append([r[v] for v in vals])
    print(fn, "|", *vals)
    for k in d:
        a = np.array(d[k])
        print(*k, "n=%d" % len(a), *("%.3f±%.3f" % (m, s) for m, s in zip(a.mean(0), a.std(0))))
