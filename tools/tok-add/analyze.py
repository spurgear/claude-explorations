import json, sys, collections, glob
import numpy as np
for fn in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "res_*.jsonl")):
    rows = [json.loads(l) for l in open(fn)]
    last = rows[-1]
    print(f"\n== {fn}  curve:", " ".join(f"{r['step']}:{r['acc']:.3f}" for r in rows))
    if last["rec"] is None: continue
    rec = last["rec"]
    g = collections.defaultdict(list)
    for r in rec:
        a, b = r["a"], r["b"]; la, lb, lc = len(str(a)), len(str(b)), len(str(a+b))
        grows = lc > max(la, lb)
        al = (la % 2 == lb % 2 == lc % 2)
        g[("grows" if grows else "no-grow", "eq" if la == lb else "neq")].append(r["ok"])
        g[("parity-aligned" if al else "parity-misaligned",)].append(r["ok"])
        g[("lc-even" if lc % 2 == 0 else "lc-odd", "grows" if grows else "no-grow")].append(r["ok"])
        g[("first-token-ok",)].append(r["first_ok"])
        if not r["ok"]: g[("first-token-ok-among-wrong",)].append(r["first_ok"])
    for k in sorted(g): print(f"  {' / '.join(k):35s} n={len(g[k]):5d} acc={np.mean(g[k]):.3f}")
