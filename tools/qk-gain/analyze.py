# Compare measured attention-on-target with the QK-norm ceiling, and accuracy with p*sqrt(n).
import json, sys, math
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
def ceil_p(c, n): return 1 / (1 + (n-1) * math.exp(-c * n / (n-1)))   # simplex-distractor ceiling
for r in sorted(rows, key=lambda r: (r['D'], r['mode'], r['seed'])):
    D = r['D']; m = r['mode']
    g = float(m[2:]) if m.startswith('g=') else (r['g'] if m == 'learned' else None)
    c = g * math.sqrt(D) if g else None
    head = f"{m:8s} D={D:3d} s{r['seed']} " + (f"c={c:5.2f}" if c else (f"s={r['g']:.3f}" if r['g'] else "       "))
    cells = []
    for n in ['16', '64', '256', '512']:
        v = r['res'][n]
        cp = f"/{ceil_p(c, int(n)):.2f}" if c else ""
        cells.append(f"n={n}: acc {v['acc']:.3f} att {v['att']:.3f}{cp} gap {v['gap_mean']:.1f} p√n {v['att']*math.sqrt(int(n)):.2f}")
    print(head, " | ".join(cells))
