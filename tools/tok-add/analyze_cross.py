# Analysis for the crossed input/output chunking runs (2026-12-21 am).
# usage: python3 analyze_cross.py res1.jsonl res2.jsonl ...
# Splits final-step accuracy by whether each example's tokenization is identical to the R2L/R2L one:
#   inputs-even  : a and b both even length (L2R and R2L input chunkings coincide)
#   answer-even  : c even length (L2R and R2L answer chunkings coincide)
import json, sys, collections
import numpy as np
for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]
    print(f"\n== {fn}  curve:", " ".join(f"{r['step']}:{r['acc']:.3f}" for r in rows))
    rec = rows[-1]["rec"]
    if rec is None: continue
    g = collections.defaultdict(list); grid = collections.defaultdict(list)
    for r in rec:
        a, b = r["a"], r["b"]; la, lb, lc = len(str(a)), len(str(b)), len(str(a+b))
        ie = la % 2 == 0 and lb % 2 == 0; ce = lc % 2 == 0
        g[("inputs-even" if ie else "inputs-not-all-even", "answer-even" if ce else "answer-odd")].append(r["ok"])
        g[("answer-even" if ce else "answer-odd",)].append(r["ok"])
        g[("inputs-even" if ie else "inputs-not-all-even",)].append(r["ok"])
        g[("max-len", str(max(la, lb)))].append(r["ok"])
        if not r["ok"]: g[("first-token-ok-among-wrong",)].append(r["first_ok"])
        grid[(la, lb)].append(r["ok"])
    for k in sorted(g): print(f"  {' / '.join(k):40s} n={len(g[k]):5d} acc={np.mean(g[k]):.3f}")
    print("      " + "  ".join(f"lb={j}" for j in range(1, 7)))
    for i in range(1, 7): print(f"la={i}  " + "  ".join(f"{np.mean(grid[(i,j)]):.2f}" for j in range(1, 7)))
