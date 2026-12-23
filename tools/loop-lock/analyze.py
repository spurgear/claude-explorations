"""usage: analyze.py out.json ... : learned vs true hazard, fitted gamma, survival at each T"""
import sys, json
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f)); true = np.array(d["true"])
    lp = np.array([x[0] for x in d["lp"]]); hz = np.array(d["tempered"]["1.0"])   # [context, n]
    m = np.exp(np.log(hz).mean(0)); n = np.arange(1, len(m) + 1)
    print(f"== {d['src']} seed {d['seed']} loss {d['loss']:.4f}  (training window 256)")
    print("  n      " + " ".join(f"{k:8d}" for k in (1, 3, 10, 30, 100, 200, 235, 300, 400, 700)))
    for lab, v in (("true", true), ("model", m)):
        print(f"  {lab:6s} " + " ".join(f"{v[k-1]:8.4f}" for k in (1, 3, 10, 30, 100, 200, 235, 300, 400, 700)))
    for lo, hi in ((10, 230), (260, 700)):
        s = slice(lo - 1, hi); g = [-np.polyfit(np.log(n[s]), np.log(v[s]), 1)[0] for v in (true, m)]
        print(f"  gamma over n={lo}-{hi}: true {g[0]:.2f} model {g[1]:.2f}")
    for T in ("1.0", "0.8", "0.7", "0.5"):
        S = np.exp(np.cumsum(np.log1p(-np.minimum(np.array(d["tempered"][T]), 1 - 1e-7)), 1)).mean(0)
        tt = float(T); ht = 15 * (true / 15) ** (1 / tt); ht = ht / (ht + (1 - true) ** (1 / tt)); St = np.cumprod(1 - ht)
        print(f"  T={T} survive n=10/100/230/700: model", " ".join(f"{S[k-1]:.4f}" for k in (10, 100, 230, 700)),
              "| exact", " ".join(f"{St[k-1]:.4f}" for k in (10, 100, 230, 700)))
