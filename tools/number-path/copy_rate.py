"""In GSM8K training text, how often does the text right after <<expr=result>> start with
exactly the result string (verbatim copy), vs a reformatted version of it?"""
import json, re, collections
rows = [json.loads(l) for l in open("/tmp/gsm/train.jsonl")]
c = collections.Counter(); ex = []
for r in rows:
    for m in re.finditer(r"<<([^>]+)=([^>=]*)>>([^\s]*)", r["answer"]):
        res, after = m.group(2).strip(), m.group(3)
        after_num = re.match(r"[\d.,]*\d", after)
        after_num = after_num.group(0) if after_num else ""
        c["calls"] += 1
        if after_num == res: c["verbatim"] += 1
        elif res.endswith(".00") or res.endswith(".0"):
            c["decimal_result"] += 1
            c["decimal_result_dropped" if after_num == res.split(".")[0] else "decimal_result_other"] += 1
            if len(ex) < 6: ex.append((m.group(0)[:60]))
        else: c["other"] += 1
print(dict(c)); print(ex)
