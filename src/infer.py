import argparse, json, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from common import build_messages, parse_json

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ap = argparse.ArgumentParser()
ap.add_argument("message")
ap.add_argument("--adapter", default="adapter_v2")
ap.add_argument("--compare", action="store_true", help="also print the base model's output")
a = ap.parse_args()
if not os.path.isdir(a.adapter):
    raise SystemExit(f"adapter folder '{a.adapter}' not found")

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
model = PeftModel.from_pretrained(base, a.adapter).eval()

def gen(msg):
    prompt = tok.apply_chat_template(build_messages(msg), tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=100, do_sample=False)  # same decoding as scoring
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

if a.compare:
    with model.disable_adapter():
        print("BASE   :", gen(a.message))
raw = gen(a.message)
print("ADAPTED:", raw)
parsed = parse_json(raw)
print("VALID JSON:", parsed is not None)
if parsed is not None:
    print(json.dumps(parsed, ensure_ascii=False, indent=2))