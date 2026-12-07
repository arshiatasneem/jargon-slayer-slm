import json, sys
from common import parse_json

KEYS = {"item", "quantity", "unit", "color", "intent"}
preds = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
gold = {json.loads(l)["id"]: json.loads(l) for l in open("data/test.jsonl", encoding="utf-8") if l.strip()}

def same(p, g):
    if not isinstance(p, dict) or set(p) != KEYS:
        return False
    for k in KEYS:
        a, b = p[k], g[k]
        if isinstance(a, bool) or type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if a != b:
            return False
    return True

correct = 0
for p in preds:
    g = gold[p["id"]]["label"]
    parsed = parse_json(p["raw_output"])
    ok = same(parsed, g)
    correct += ok
    if not ok:
        print(f"FAIL {p['id']} | {p['message']}\n  gold: {g}\n  got : {p['raw_output'][:150]!r}")
print(f"\nExact match: {100*correct/len(preds):.1f}% ({correct}/{len(preds)})")