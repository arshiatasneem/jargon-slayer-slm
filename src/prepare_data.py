import json, glob, os

FAM_DIR = "data/raw/generated_by_family"
TEST_FAMS = {"F06", "F13"}

def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def write(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

hand = read("data/raw/hand_labels.jsonl")
hand_train = {h["id"]: h for h in hand if h["split"] == "train"}
test, train, manifest = [], [], {}

for p in sorted(glob.glob(f"{FAM_DIR}/F*.jsonl")):
    fam = os.path.basename(p)[:3]
    if fam in TEST_FAMS:
        # test = ONLY your own hand labels, never the LLM labels
        rows = [h for h in hand if h["split"] == "test" and h["id"].startswith(fam + "-")]
        for h in rows:
            test.append({"id": h["id"], "message": h["message"], "label": h["label"], "source": "hand"})
        manifest[fam] = {"split": "test", "n": len(rows)}
    else:
        rows = read(p)
        for i, r in enumerate(rows):
            rid = f"{fam}-{i+1:02d}"
            if rid in hand_train:
                h = hand_train[rid]
                train.append({"id": rid, "message": h["message"], "label": h["label"], "source": "hand"})
            else:
                train.append({"id": rid, "message": r["message"], "label": r["label"], "source": "synthetic"})
        manifest[fam] = {"split": "train", "n": len(rows)}

# sanity checks
assert len(test) == 20, f"test has {len(test)}, expected 20"
assert len(train) == 180, f"train has {len(train)}, expected 180"
assert sum(t["source"] == "hand" for t in train) == 30, "expected 30 hand-labeled train"
assert not ({t["message"] for t in test} & {t["message"] for t in train}), "LEAK: identical message"

# near-duplicate leakage: same item+quantity+unit+color combo in both splits
key = lambda r: (r["label"]["item"], r["label"]["quantity"], r["label"]["unit"], r["label"]["color"])
train_keys = {key(t) for t in train}
dupes = [t["id"] for t in test if key(t) in train_keys]
if dupes:
    print("WARNING: these test rows share an item/qty/unit/color combo with train:", dupes)
    print("-> rewrite those messages with a new combo, relabel, rerun.")
else:
    print("No combo overlap between test and train.")

write("data/train.jsonl", train)
write("data/test.jsonl", test)
json.dump(manifest, open("data/split_manifest.json", "w"), indent=2)
print(f"train={len(train)} test={len(test)} (hand in train: 30)")