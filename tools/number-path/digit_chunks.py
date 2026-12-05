"""How nanochat's \\p{N}{1,2} left-to-right digit chunking lands on GSM8K numbers.
Python's re has no \\p{N}; for ASCII digits, \\d with the same {1,k} greedy rule matches."""
import json, re, collections
rows = [json.loads(l) for l in open("/tmp/gsm/train.jsonl")] + [json.loads(l) for l in open("/tmp/gsm/test.jsonl")]
def l2r(s, k): return [s[i:i+k] for i in range(0, len(s), k)]
def r2l(s, k): r = len(s) % k; return ([s[:r]] if r else []) + [s[i:i+k] for i in range(r, len(s), k)]
text = " ".join(r["question"] + " " + r["answer"] for r in rows)
runs = re.findall(r"\d+", text)
L = collections.Counter(len(x) for x in runs)
tot = sum(L.values())
print("digit runs:", tot, {k: f"{100*v/tot:.1f}%" for k, v in sorted(L.items()) if k <= 7})
for k in (1, 2, 3):
    print(f"  tokens for all digit runs with {k}-digit chunks: {sum(len(l2r(x,k)) for x in runs)}")
# comma-grouped numbers, e.g. 1,234,567: digit groups of 3, chunked 2+1 by nanochat
commas = re.findall(r"\d{1,3}(?:,\d{3})+", text)
print("comma-grouped numbers:", len(commas), "e.g.", commas[:3], "->", [ "|".join(sum((l2r(g,2) for g in c.split(',')), [])) for c in commas[:3]])
# place-value alignment for calculator additions/subtractions a +/- b = c (integers only)
stats = collections.Counter()
for r in rows:
    for inner in re.findall(r"<<([^>]+)>>", r["answer"]):
        m = re.fullmatch(r"\s*(\d+)\s*([+\-])\s*(\d+)\s*=\s*(\d+)\s*", inner.replace(",", ""))
        if not m: continue
        a, op, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
        if max(len(a), len(b), len(c)) < 3: stats["all_short"] += 1; continue
        stats["n"] += 1
        for k in (2, 3):
            # L2R chunks put boundaries at place values that depend on length mod k;
            # all three numbers line up only if their lengths agree mod k
            if not (len(a) % k == len(b) % k == len(c) % k): stats[f"misaligned_L2R{k}"] += 1
        if len(c) > max(len(a), len(b)): stats["answer_longer"] += 1
print("integer a±b=c calls with a number of >=3 digits:", stats["n"], "(skipped, all <3 digits:", stats["all_short"], ")")
for k in ("misaligned_L2R2", "misaligned_L2R3", "answer_longer"):
    print(f"  {k}: {stats[k]} ({100*stats[k]/stats['n']:.1f}%)")
