import json, glob
KEYS = {"item","quantity","unit","color","intent"}
UNITS = {"m","kg","pcs","roll",None}
INTENTS = {"price_check","place_order","stock_check"}
COLORS = {"blue","black","white","red","green","yellow","pink","maroon","grey","beige","orange","navy blue","dark blue"}
for p in sorted(glob.glob("data/raw/generated_by_family/F*.jsonl")):
    for i, l in enumerate(open(p, encoding="utf-8")):
        if not l.strip(): continue
        r = json.loads(l); L = r["label"]; tag = f"{p[-9:-6]}-{i+1:02d}"
        if set(L) != KEYS: print(tag, "keys wrong")
        if L["quantity"] is not None and not isinstance(L["quantity"], (int, float)): print(tag, "quantity not a number")
        if L["unit"] not in UNITS: print(tag, "bad unit", L["unit"])
        if L["intent"] not in INTENTS: print(tag, "bad intent", L["intent"])
        for k in ("item", "color"):
            if L[k] is not None and L[k] != L[k].lower(): print(tag, k, "not lowercase")
        if L["item"] and any(c in L["item"].split() for c in COLORS): print(tag, "color inside item")