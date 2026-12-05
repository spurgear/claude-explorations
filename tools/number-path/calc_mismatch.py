"""For every GSM8K <<expr=result>> annotation: what training shows (annotated result)
vs what nanochat's engine would feed back at eval (str(use_calculator(expr)))."""
import json, re, sys, collections
sys.path.insert(0, sys.argv[1])  # nanochat repo root
src = open(sys.argv[1] + "/nanochat/engine.py").read()
# pull use_calculator + eval_with_timeout without importing torch
ns = {}
start = src.index("import signal") if "import signal" in src else 0
code = "import signal, warnings\nfrom contextlib import contextmanager\n" + src[src.index("@contextmanager"):src.index("class KVCache")]
exec(code, ns)
use_calculator = ns["use_calculator"]

def norm(s):
    s = s.replace(",", "").strip()
    try: return float(s)
    except: return None

for split in ["train", "test"]:
    rows = [json.loads(l) for l in open(f"/tmp/gsm/{split}.jsonl")]
    c = collections.Counter(); ex = collections.defaultdict(list)
    probs_affected = 0
    for r in rows:
        hit = False
        for inner in re.findall(r"<<([^>]+)>>", r["answer"]):
            if "=" not in inner: c["no_eq"] += 1; continue
            expr, ann = inner.rsplit("=", 1)
            c["calls"] += 1
            res = use_calculator(expr)
            if res is None:
                c["tool_returns_none"] += 1; ex["none"].append(inner); hit = True; continue
            s = str(res)
            if s == ann.strip():
                c["identical"] += 1; continue
            hit = True
            a = norm(ann)
            if a is not None and abs(float(res) - a) < 1e-9 * max(1, abs(a)):
                if s.endswith(".0") and s[:-2] == ann.strip().replace(",", ""):
                    c["same_value_trailing_.0"] += 1; ex[".0"].append((inner, s))
                elif "," in ann:
                    c["same_value_ann_has_comma"] += 1; ex[","].append((inner, s))
                else:
                    c["same_value_float_noise"] += 1; ex["noise"].append((inner, s))
            elif a is not None and abs(float(res) - a) <= 0.01 * max(1, abs(a)):
                c["ann_rounded"] += 1; ex["round"].append((inner, s))
            else:
                c["different_value"] += 1; ex["diff"].append((inner, s))
        probs_affected += hit
    print(f"== {split}: {len(rows)} problems, {probs_affected} ({100*probs_affected/len(rows):.1f}%) with >=1 call whose tool output != training output")
    for k, v in c.most_common(): print(f"  {k}: {v} ({100*v/c['calls']:.1f}% of calls)")
    for k, v in ex.items(): print("  e.g.", k, v[:4])
