# Jargon Slayer SLM

Turns a noisy Hinglish WhatsApp message from a textile buyer into a fixed JSON record:
`item`, `quantity`, `unit`, `color`, `intent`.

**Research question:** can a LoRA-adapted 1.5B model extract every field correctly from messages it has never seen, and does it beat the same model with a prompt alone?

| | |
|---|---|
| Base checkpoint | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, per its Hugging Face model card) |
| Method | LoRA (adapter only, base weights frozen) |
| Hardware | Google Colab free tier, NVIDIA T4 (15 GB), Python 3.13 |
| Repo tags | `v1-heldout-F06` (main experiment), `v2-added-F21` (follow-up) |
| Report | [`report/evaluation_report.pdf`](report/evaluation_report.pdf) |
| Loom demo | https://www.loom.com/share/338a9d316e744f389d4d1a847cdbc8e3 |

## Results

Exact match on 20 hand-labeled messages that were never used in training.
Same prompt and decoding for every model (greedy, max 100 new tokens). Invalid JSON, a missing or extra key, or a wrong type scores zero.

| Model | Train rows | Exact match | Raw outputs |
|---|---|---|---|
| Base (prompt only) | none | **10% (2/20)** | [`outputs/base_predictions.jsonl`](outputs/base_predictions.jsonl) |
| v1 adapter | 180 | **50% (10/20)** | [`outputs/adapted_predictions_v1.jsonl`](outputs/adapted_predictions_v1.jsonl) |
| v2 adapter | 190 | **90% (18/20)** | [`outputs/adapted_predictions_v2.jsonl`](outputs/adapted_predictions_v2.jsonl) |

Scores for all three are in [`outputs/scores.json`](outputs/scores.json), produced by `src/make_scores.py`.

By test family:

| Model | F06 (quantity, no unit) | F13 (abbreviations) |
|---|---|---|
| Base | 0/10 | 2/10 |
| v1 | 0/10 | 10/10 |
| v2 | 10/10 | 8/10 |

**Read this before the v2 number.** v1 follows the assignment exactly (200 messages, 180 train, 20 test) and is the clean result on unseen data. v2 added 10 training messages after I had seen the v1 test failures, so the test set influenced that decision. v2 is a documented follow-up, not a clean unseen estimate. With only 20 test messages, one row is 5 points.

## Research & Experimentation Log

### 1. GPU and stack
- Google Colab free tier, NVIDIA T4, Python 3.13. Packages: `torch`, `transformers`, `peft`, `datasets`, `accelerate`.
- Exact GPU and package versions are recorded in [`outputs/logs/env.txt`](outputs/logs/env.txt) and pinned in `requirements.txt`.
- The T4 has no bf16, so the frozen base runs in fp16 and the trainable LoRA weights are kept in fp32 with fp16 autocast and a gradient scaler.

### 2. Dataset
- **Schema:** [`SCHEMA.md`](SCHEMA.md). Five keys always present. Anything not stated in the message is `null`, never guessed. Quantity is a number only, unit is one of `m`, `kg`, `pcs`, `roll` or `null`.
- **Rules I fixed before labeling:** typos in the item are corrected (`lnen` becomes `linen`); unit variants map to the four units (`mtr`, `mtrs`, `meter` to `m`; `pc` to `pcs`; `rl` to `roll`; `kgs` to `kg`); Hindi and abbreviated colors become lowercase English (`काला` and `blk` to `black`); quantities written in words become digits; deadlines like "kal tak" are ignored because the schema has no deadline field; a rate request that also says it will order is `place_order` only if it confirms ("pakka", "bhej do", "final hai"), otherwise `price_check`; "chahiye" and "bhej do" without anything else mean `place_order`; messages with two items are excluded.
- **Generation:** 200 synthetic messages, 20 template families x 10 messages, generated with Claude (Anthropic) from a prompt I wrote that fixes the schema rules and one family per request. Families are in `data/raw/generated_by_family/` (F01 to F20). They cover price asks, orders, stock checks, missing fields, heavy typos, Devanagari mix, slang, long chatty messages, abbreviations, confirmed and unconfirmed rate-plus-order messages, quantity in words, deadlines, item-only messages, color-before-item and non-meter units.
- **Labels:** I hand-labeled 50 messages: all 20 test messages, plus 30 train messages chosen from the trickier families (stored in `data/raw/hand_labels.jsonl`). The remaining 150 train labels came from Claude and I checked them against `SCHEMA.md` with `src/validate_labels.py` and by reading them. I made no corrections to those 150 as i did not find anything to fix.
- **Split:** by template family, never by row. Test families are **F06** and **F13**, chosen before any training. Train is the other 18 families. See [`data/split_manifest.json`](data/split_manifest.json).
- **Test messages:** I rewrote the F06 and F13 messages so no item, quantity, unit and color combination also appears in train, and labeled the rewritten versions myself. `src/prepare_data.py` asserts that no test message appears in train, and it warned about two test rows (F13-03, F13-04) that still shared a combination with train; I rewrote those and reran until it was clean.
- **v2 only:** F21 adds 10 messages with a quantity and no unit (drafted with Claude, labels reviewed by me against the schema). Train becomes 190 rows (30 hand, 160 synthetic). The test set is unchanged.

### 3. Model choice
- **Why Qwen2.5-1.5B-Instruct:** small enough to fine-tune on a free T4 in about 80 seconds, already follows instructions, handles Hindi-English mixing reasonably, and has a permissive licence.
- **Why LoRA:** 180 examples is too few to safely change all 1.5B weights, and an adapter keeps the base model intact so the same checkpoint can be compared fairly.
- **Settings (all fixed before the first test run):** rank 16, alpha 32, dropout 0.05, applied to all linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Learning rate 2e-4 with 10% linear warmup, batch size 4, 3 epochs, seed 42.
- **Weights changed:** 18,464,768 of 1,562,179,072 parameters (1.18%). Everything else is frozen.
- **Loss:** computed only on the JSON answer tokens, not on the prompt.
- **Training logs and configs:** [`outputs/logs/train_log_v1.txt`](outputs/logs/train_log_v1.txt), [`outputs/logs/train_log_v2.txt`](outputs/logs/train_log_v2.txt), [`adapter_v1/train_config.json`](adapter_v1/train_config.json), [`adapter_v2/train_config.json`](adapter_v2/train_config.json).
- **Training time and loss:** v1 took 76 s (135 steps, mean epoch loss 0.043, 0.010, 0.004). v2 took 79 s (144 steps, 0.047, 0.007, 0.006). Loss near zero on 180 to 190 rows means the model has nearly memorized training, so I treat the test score as the only evidence of generalization.

### 4. Failed run and trouble
1. **Test labels contradicted their messages.** My first base run scored 5% (1/20) ([`outputs/logs/base_run1_buggy_gold.jsonl`](outputs/logs/base_run1_buggy_gold.jsonl)). Reviewing its failures showed three test rows (F06-04, F13-03, F13-04) where the message and gold label disagreed, a side effect of editing messages to remove leakage without updating the labels. I fixed them from the message text, before any training and without looking at model outputs for guidance, and reran the base model: 10% (2/20).
2. **v1 scored 0/10 on F06.** Every F06 miss is the same error: the model invents a unit (`pcs`, `kg`, and for "khadi 120 white book kardo boss" the verb `book` became `"unit": "book"`). Cause: holding out F06 removed the only family that taught a quantity with `unit: null`. This is a split-design flaw, not a modeling limit. Fix: add family F21 (v2). Same hyperparameters, only the data changed.
3. **v2 introduced a new failure.** F13-03 (`blk`) and F13-08 (`yel`) were copied through instead of normalized to `black` and `yellow`; v1 got both right. With one seed and a changed training set I cannot separate "F21 caused this" from run-to-run variance.

### 5. Evaluation and remaining errors
- Scores and raw outputs are linked in the Results section. Scoring code: [`src/score.py`](src/score.py).
- **Base:** typically returns `"item": null`, quantities as strings (`"375"`), an invented `"unit": "pcs"` on every F06 row, `rl` left unnormalized, and sometimes extra keys.
- **v1:** valid JSON, correct types, items, colors and abbreviations on every F13 row; fails only on the null-unit rule.
- **v2:** fixes the null-unit rule on all 10 F06 rows; fails F13-03 and F13-04's abbreviation pattern on `blk` and `yel`.
- **Not tested:** other fabrics, two-item messages, multiple seeds, or a fresh test set after v2.
- **Decision:** use the adapted model rather than the base for a pilot, because it is far better at format, types and null handling. Do not call it deployment-ready until it is tested on a new set of unseen messages with more abbreviations, ideally over several seeds.

## AI assistance
- **Tool:** Claude (Anthropic).
- **Code it helped write:** `src/common.py`, `src/prepare_data.py`, `src/train_lora.py`, `src/run_model.py`, `src/score.py`, `src/infer.py`, `src/make_scores.py`, and the label helper scripts. It also drafted the 200 synthetic messages with their labels, the 10 F21 messages, and this README.
- **What I owned:** the schema and every labeling rule, the choice of test families, hand-labeling all test labels and 30 train labels, rewriting the test messages, fixing the leakage and label bugs, and choosing to keep v1 as the clean result and report v2 separately.
- **One decision I made myself, with evidence:** when `src/prepare_data.py` printed `WARNING: these test rows share an item/qty/unit/color combo with train: ['F13-03', 'F13-04']`, I rewrote both messages and labels, reran it, and only then trained. The run before the fix and the clean run are in the git history (commit "data: fix test leakage in F13-03, F13-04").

## Repository layout
```
SCHEMA.md                  schema and labeling rules
data/raw/generated_by_family/   F01-F21 raw generated messages with labels
data/raw/hand_labels.jsonl      my 50 hand labels (20 test, 30 train)
data/train.jsonl, test.jsonl    final splits (v2 train = 190 rows)
data/split_manifest.json        family-to-split mapping
src/                       prepare_data, train_lora, run_model, score, make_scores, infer
adapter_v1/, adapter_v2/   LoRA adapters (load on top of the base checkpoint)
outputs/                   predictions for base, v1, v2, scores.json, logs/
notebooks/colab_run.ipynb  the Colab T4 notebook I ran
report/evaluation_report.pdf
```

## Setup and reproduce
```bash
pip install -r requirements.txt
python src/prepare_data.py                      # builds train/test and checks for leakage
python src/train_lora.py                        # writes adapter/ (v1 and v2 were renamed adapter_v1, adapter_v2)
python src/run_model.py --out outputs/base_predictions.jsonl
python src/run_model.py --adapter adapter_v2 --out outputs/adapted_predictions_v2.jsonl
python src/score.py outputs/adapted_predictions_v2.jsonl
python src/make_scores.py                       # writes outputs/scores.json
```
`prepare_data.py` currently builds the v2 split (190 train rows). To rebuild v1, remove `F21.jsonl` from `data/raw/generated_by_family/` and change the two row-count asserts back to 180. The v1 predictions and adapter are saved at tag `v1-heldout-F06`.

## Try it on a new message
```bash
python src/infer.py "bhai 250 linen cream ka rate kya hai" --compare
```
Prints the base output and the adapted output side by side, then the parsed JSON. Use `--adapter adapter_v1` to load v1.
