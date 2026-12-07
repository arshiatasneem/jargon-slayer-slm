import json, sys
out, toks = sys.argv[1], sys.argv[2:]   # tokens: F06 (whole family) or F09-03 (one message)
def load(f):
    return [json.loads(l) for l in open(f"data/raw/generated_by_family/{f}.jsonl", encoding="utf-8") if l.strip()]
rows = []
for t in toks:
    if "-" in t:
        f, n = t.split("-"); rows.append({"id": t, "message": load(f)[int(n)-1]["message"], "label": None})
    else:
        for i, r in enumerate(load(t)):
            rows.append({"id": f"{t}-{i+1:02d}", "message": r["message"], "label": None})
with open(out, "w", encoding="utf-8") as o:
    for r in rows: o.write(json.dumps(r, ensure_ascii=False) + "\n")