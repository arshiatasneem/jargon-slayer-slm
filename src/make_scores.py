import json
from common import parse_json
K = {"item","quantity","unit","color","intent"}
gold = {r["id"]: r["label"] for r in map(json.loads, open("data/test.jsonl", encoding="utf-8"))}
runs = {"base": "outputs/base_predictions.jsonl", "v1": "outputs/adapted_predictions_v1.jsonl", "v2": "outputs/adapted_predictions_v2.jsonl"}
out = {}
for name, path in runs.items():
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = {}
    for r in rows:
        p = parse_json(r["raw_output"]); g = gold[r["id"]]
        ok[r["id"]] = isinstance(p, dict) and set(p) == K and all(p[k] == g[k] and type(p[k]) == type(g[k]) for k in K)
    out[name] = {"correct": sum(ok.values()), "n": len(ok), "exact_match_pct": 100 * sum(ok.values()) / len(ok), "failed_ids": [i for i, v in ok.items() if not v]}
json.dump(out, open("outputs/scores.json", "w"), indent=2)
print(json.dumps(out, indent=2))