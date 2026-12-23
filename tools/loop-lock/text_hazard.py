"""How fast does the chance of breaking a repeat fall in ordinary documents?
(1) copying: P(next char breaks the match | match with earlier text is n chars long)
(2) tandem: P(no further copy | c back-to-back copies of a unit of p chars)
usage: text_hazard.py label file-list"""
import sys
import numpy as np
from collections import Counter
label, files = sys.argv[1], [l.rstrip("\n") for l in open(sys.argv[2])]
seen, tot, brk, tan = set(), Counter(), Counter(), Counter()
chars = 0; MIN = 6
for f in files:
    try: s = open(f, encoding="utf8").read(200_000)
    except Exception: continue
    if len(s) < 2000 or hash(s) in seen: continue
    seen.add(hash(s)); chars += len(s)
    last, ptr, n = {}, -1, 0
    for i in range(MIN, len(s)):
        if n:
            tot[n] += 1
            if s[ptr] == s[i]: ptr += 1; n += 1
            else: brk[n] += 1; n = 0
        key = s[i - MIN + 1:i + 1]
        if not n and key in last:
            ptr = last[key] + 1; n = MIN
            while n < 2000 and ptr - 1 - n >= 0 and s[ptr - 1 - n] == s[i - n]: n += 1
        last[key] = i
    a = np.frombuffer(s.encode("utf-32-le"), np.uint32)
    for p in range(8, 121):
        eq = np.concatenate([[0], (a[p:] == a[:-p]).astype(np.int8), [0]]); d = np.diff(eq)
        for b, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e - b >= p:
                u = s[b:b + p]
                if (u + u).find(u, 1) == p: tan[1 + (e - b) // p] += 1   # primitive unit only
print(f"== {label}: {len(seen)} docs, {chars/1e6:.1f}M chars")
print("copy: n range, trials, breaks, hazard, n*hazard")
e = [6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024]
xs, ys, ws = [], [], []
for lo, hi in zip(e, e[1:]):
    t = sum(tot[n] for n in range(lo, hi)); k = sum(brk[n] for n in range(lo, hi))
    if k >= 10:
        c = np.sqrt(lo * hi); print(f"  {lo:4d}-{hi-1:<4d} {t:8d} {k:7d} {k/t:.4f} {c*k/t:.2f}")
        xs.append(np.log(c)); ys.append(np.log(k / t)); ws.append(np.sqrt(k))
for lab, sel in (("all", slice(None)), ("n<64", slice(0, 7)), ("n>=64", slice(7, None))):
    if len(xs[sel]) > 2: print(f"  gamma ({lab}) = {-np.polyfit(xs[sel], ys[sel], 1)[0]:.2f}")
print("tandem: copies c, runs reaching c, share stopping at c")
for c in range(2, 13):
    r = sum(v for k, v in tan.items() if k >= c)
    if r >= 10: print(f"  {c:3d} {r:6d} {tan[c]/r:.3f}")
