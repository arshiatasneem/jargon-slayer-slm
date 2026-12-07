import argparse, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import build_messages

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ap = argparse.ArgumentParser()
ap.add_argument("--adapter")
ap.add_argument("--data", default="data/test.jsonl")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
with open(a.out, "w", encoding="utf-8") as f:
    for r in rows:
        prompt = tok.apply_chat_template(build_messages(r["message"]), tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=100, do_sample=False)
        text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"id": r["id"], "message": r["message"], "raw_output": text}, ensure_ascii=False) + "\n")
print("saved", a.out)