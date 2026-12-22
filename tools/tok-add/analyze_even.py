# Analysis for even-lengths-only training (2026-12-21 pm).
# usage: python3 analyze_even.py res1.jsonl ...  -> accuracy on the 9 all-even operand cells (2,4,6 x 2,4,6),
# split by answer parity (odd answer = carry out of the top digit, where L2R and R2L answer chunks differ).
import json, sys, collections
import numpy as np
EV = {2, 4, 6}
for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]
    print(f"\n== {fn}  curve(all 36 cells):", " ".join(f"{r['step']}:{r['acc']:.3f}" for r in rows))
    rec = rows[-1]["rec"]
    if rec is None: continue
    g = collections.defaultdict(list); grid = {}
    for r in rec:
        a, b = r["a"], r["b"]; la, lb, lc = len(str(a)), len(str(b)), len(str(a+b))
        if la in EV and lb in EV:
            g["even-cells"].append(r["ok"]); g["even-cells/answer-" + ("even" if lc % 2 == 0 else "odd")].append(r["ok"])
            grid.setdefault((la, lb), []).append(r["ok"])
            if not r["ok"]: g["even-cells/first-token-ok-among-wrong"].append(r["first_ok"])
        else:
            g["other-cells(OOD if trained even-only)"].append(r["ok"])
    for k in sorted(g): print(f"  {k:45s} n={len(g[k]):5d} acc={np.mean(g[k]):.3f}")
    print("        " + "  ".join(f"lb={j}" for j in (2, 4, 6)))
    for i in (2, 4, 6): print(f"la={i}    " + "  ".join(f"{np.mean(grid[(i,j)]):.2f}" for j in (2, 4, 6)))
