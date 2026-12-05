"""Share of GSM8K problems whose final '#### N' equals a calculator result that the
nanochat tool would render differently (e.g. '24.0'). If the model copies the tool's
string into the final answer, evaluate()'s exact string match fails."""
import json, re, sys
src = open(sys.argv[1] + "/nanochat/engine.py").read()
ns = {}
exec("import signal, warnings\nfrom contextlib import contextmanager\n" + src[src.index("@contextmanager"):src.index("class KVCache")], ns)
use_calculator = ns["use_calculator"]
for split in ["train", "test"]:
    rows = [json.loads(l) for l in open(f"/tmp/gsm/{split}.jsonl")]
    n_at_risk = n_dot0 = n_noise = 0; noise_ex = []
    for r in rows:
        final = r["answer"].split("####")[-1].strip().replace(",", "")
        calls = [i.rsplit("=", 1) for i in re.findall(r"<<([^>]+)>>", r["answer"]) if "=" in i]
        # last call whose annotated result equals the final answer
        src_call = None
        for expr, ann in reversed(calls):
            if ann.strip().replace(",", "") == final: src_call = (expr, ann); break
        if not src_call: continue
        s = str(use_calculator(src_call[0]))
        if s != final:
            n_at_risk += 1
            if s.endswith(".0") and s[:-2] == final: n_dot0 += 1
            else: n_noise += 1; noise_ex.append((src_call[0], s, final))
    print(f"{split}: {n_at_risk}/{len(rows)} = {100*n_at_risk/len(rows):.1f}% final answers come from a call the tool renders differently "
          f"(trailing .0: {n_dot0}, other: {n_noise}) e.g. {noise_ex[:5]}")
    # genuine float noise across all calls
    noisy = sum(1 for r in rows for i in re.findall(r"<<([^>]+)>>", r["answer"]) if "=" in i
                and isinstance(use_calculator(i.rsplit("=",1)[0]), float)
                and len(repr(use_calculator(i.rsplit("=",1)[0])).split(".")[-1]) > 8)
    print(f"  calls with binary-float noise (>8 decimals): {noisy}")
