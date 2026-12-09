---
deck: infra/p2-fine-tuning.deck.json
read: 6
---

# LLM Fine-Tuning & Eval Cheat Sheet

Quick reference for LoRA/QLoRA fine-tuning, DPO preference tuning and execution-based evaluation (text-to-SQL). Covers Module 10, Lessons 05, 10 and 12.

## Mental Model

- **Freeze the base model, train a small adapter.** That's LoRA. Put the frozen base in 4 bits and it's QLoRA.
- **SFT** teaches from good examples. **DPO** then teaches from "this answer is better than that one".
- **Measure the base model first.** Same test set, same decoding, before and after.
- For SQL, **score the result, not the text**: run both queries and compare rows.

## Should You Fine-Tune?

| Need | Use |
|---|---|
| Better instructions / format | Prompting + few-shot |
| Facts that change | RAG |
| Consistent format, style, narrow skill | Fine-tuning (SFT) |
| Prefer good answers over bad ones | DPO after SFT |
| Cheaper model for one task | Fine-tune a small model |

## Memory by Method (7B model)

| Method | Trains | Memory | GPU |
|---|---|---|---|
| Full fine-tune | All weights | ~112 GB+ | Several A100/H100 |
| LoRA (bf16 base) | Adapter only | ~18–24 GB | A10G / L4 (tight) |
| QLoRA (4-bit base) | Adapter only | ~6–10 GB | T4 or better |

## Data

```json
{"messages": [
  {"role": "system", "content": "You write SQLite SQL. Return only SQL."},
  {"role": "user", "content": "Schema: ...\nQuestion: How many orders shipped in 2025?"},
  {"role": "assistant", "content": "SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND strftime('%Y', shipped_at) = '2025';"}
]}
```

- One JSON object per line (JSONL).
- Use the model's **chat template**; serve with the same one.
- **Loss on assistant tokens only.**
- **Dedupe**, split by question, keep the **test set frozen**.
- For SQL: **execute every gold query** and drop the ones that fail.

## QLoRA Training with TRL + PEFT

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

base = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
tok = AutoTokenizer.from_pretrained(base)

lora = LoraConfig(
    r=16,                         # rank
    lora_alpha=32,                # usually 2× rank
    lora_dropout=0.05,
    target_modules="all-linear",  # attention AND MLP
    task_type="CAUSAL_LM",
)

ds = load_dataset("json", data_files={"train": "train.jsonl", "validation": "val.jsonl"})
args = SFTConfig(
    output_dir="./output", num_train_epochs=3,
    per_device_train_batch_size=4, gradient_accumulation_steps=8,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
    bf16=True, gradient_checkpointing=True,
    eval_strategy="steps", eval_steps=100, save_steps=100,
    load_best_model_at_end=True, logging_steps=10, report_to="mlflow",
)
trainer = SFTTrainer(model=model, args=args, train_dataset=ds["train"],
                     eval_dataset=ds["validation"], peft_config=lora, processing_class=tok)
trainer.train()
trainer.save_model("adapter/")
```

TRL argument names change between versions; check the docs for yours.

| Hyperparameter | Start with | Notes |
|---|---|---|
| `r` | 16 | 8–64; higher for bigger datasets |
| `lora_alpha` | 2 × r | Scales the update |
| `target_modules` | `"all-linear"` | Attention-only underperforms |
| `learning_rate` | 1e-4 – 2e-4 | ~10× full fine-tuning |
| Epochs | 1–3 | Pick checkpoint by eval |
| Effective batch | 16–64 | batch × accumulation × GPUs |

## Use the Adapter

```python
from peft import PeftModel
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16), "adapter/")
merged = model.merge_and_unload()            # one plain model
merged.save_pretrained("merged/")
```

```bash
vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --enable-lora --lora-modules sql=./adapter
# request with "model": "sql"
```

## DPO After SFT

```json
{"prompt": "Schema: ...\nQuestion: ...", "chosen": "SELECT ... correct ...", "rejected": "SELECT ... wrong join ..."}
```

```python
from trl import DPOTrainer, DPOConfig

args = DPOConfig(output_dir="dpo-out", beta=0.1, learning_rate=5e-6,
                 num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=8, bf16=True)
trainer = DPOTrainer(model=sft_model, ref_model=None, args=args,
                     train_dataset=pairs, processing_class=tok, peft_config=lora)
trainer.train()
```

| Knob | Effect |
|---|---|
| `beta` 0.1 | Default; moderate pull away from the SFT model |
| `beta` 0.3+ | Stays closer to SFT, safer, smaller gains |
| Pairs from real failures | Best signal: the model's wrong answers vs gold |

Risks: **verbosity drift** and **reward hacking**. Re-run the same eval.

## Execution-Based Eval (Text-to-SQL)

```python
import sqlite3, time
from collections import Counter

def run(db_path, sql, timeout_s=5):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)    # read-only
    deadline = time.time() + timeout_s
    conn.set_progress_handler(lambda: time.time() > deadline, 10_000)  # aborts slow queries
    try:
        return Counter(conn.execute(sql).fetchall()), None
    except Exception as e:
        return None, type(e).__name__
    finally:
        conn.close()

def correct(db, pred_sql, gold_sql):
    pred, err = run(db, pred_sql)
    gold, _ = run(db, gold_sql)
    return err is None and pred == gold          # multiset compare; order ignored
```

| Step | Rule |
|---|---|
| Run safely | Read-only connection, timeout, block `DROP`/`UPDATE`/`DELETE` |
| Compare | Results as multisets; order only if the question asked for it |
| Decode | `temperature=0`, same prompt, same `max_tokens` |
| Report | Execution accuracy, error rate, accuracy by difficulty |
| Analyse | Bucket failures: syntax, wrong table, wrong join, wrong filter, wrong aggregation |
| Gate | CI fails if accuracy drops below the champion |

## Common Gotchas

- **Training and serving with different chat templates.**
- **Test questions in training data.** Dedupe across splits.
- **Picking the last checkpoint** instead of the best eval one.
- **Comparing base and tuned with different prompts or temperature.**
- **Exact-match SQL scoring** punishes correct alternatives.
- **Running generated SQL with write access.**

## See Also

- Lessons: [Fine-tuning infrastructure](../../lessons/mod-10-llm-infrastructure/05-llm-fine-tuning-infrastructure.md) · [Text-to-SQL eval](../../lessons/mod-10-llm-infrastructure/10-text-to-sql-and-execution-eval.md) · [DPO](../../lessons/mod-10-llm-infrastructure/12-preference-tuning-dpo.md)
- Cheat sheets: [Data quality](data-quality-cheat-sheet.md) · [MLOps](mlops-cheat-sheet.md)
- TRL docs: https://huggingface.co/docs/trl · PEFT docs: https://huggingface.co/docs/peft
