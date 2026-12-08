import json, math, random, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from common import build_messages

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SEED, EPOCHS, LR, BS = 42, 3, 2e-4, 4
R, ALPHA, DROPOUT = 16, 32, 0.05
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

random.seed(SEED); torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda")
model = get_peft_model(model, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                                         target_modules=TARGETS, task_type="CAUSAL_LM"))
for p in model.parameters():          # keep trainable LoRA weights in fp32 (T4 + fp16 stability)
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

rows = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8") if l.strip()]
assert len(rows) == 190 and not any(r["id"][:3] in ("F06", "F13") for r in rows), "test data in train!"

def encode(r):
    prompt = tok.apply_chat_template(build_messages(r["message"]), tokenize=False, add_generation_prompt=True)
    answer = json.dumps(r["label"], ensure_ascii=False) + "<|im_end|>"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a      # loss only on the JSON answer

data = [encode(r) for r in rows]

def batchify(items):
    L = max(len(x) for x, _ in items)
    ids = torch.full((len(items), L), tok.pad_token_id)
    lab = torch.full((len(items), L), -100)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for i, (x, y) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids.cuda(), att.cuda(), lab.cuda()

steps_per_epoch = math.ceil(len(data) / BS)
total = EPOCHS * steps_per_epoch
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
scaler = torch.amp.GradScaler("cuda")

model.train(); t0 = time.time(); step = 0
for ep in range(EPOCHS):
    random.shuffle(data); losses = []
    for i in range(0, len(data), BS):
        ids, att, lab = batchify(data[i:i + BS])
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        losses.append(loss.item()); step += 1
        if step % 10 == 0:
            print(f"step {step}/{total} loss {loss.item():.4f}")
    print(f"=== epoch {ep+1}/{EPOCHS} mean loss {sum(losses)/len(losses):.4f}")

model.save_pretrained("adapter")
json.dump(dict(model=MODEL, seed=SEED, epochs=EPOCHS, lr=LR, batch_size=BS, r=R, alpha=ALPHA,
               dropout=DROPOUT, targets=TARGETS, train_rows=len(rows)),
          open("adapter/train_config.json", "w"), indent=2)
print(f"done in {time.time()-t0:.0f}s")