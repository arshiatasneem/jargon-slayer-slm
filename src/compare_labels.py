import json, sys
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); f, n = r["id"].split("-")
    gen = [json.loads(x) for x in open(f"data/raw/generated_by_family/{f}.jsonl", encoding="utf-8") if x.strip()][int(n)-1]
    if gen["label"] != r["label"]:
        print(r["id"], "|", r["message"]); print("  mine:", r["label"]); print("  llm :", gen["label"])