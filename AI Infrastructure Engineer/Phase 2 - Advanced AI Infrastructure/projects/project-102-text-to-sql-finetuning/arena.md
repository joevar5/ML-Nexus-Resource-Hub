---
arena: infra/project-102.arena.json
level: Intermediate to Advanced
---

# Project 102 Arena: Text-to-SQL Fine-Tuning

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop for the data, the scorer and the guard. Baseline and training need one GPU: a free Kaggle or Colab notebook can be enough for a 1.5B model.

1. Read the [brief](brief/README.md) and the [architecture](brief/ARCHITECTURE.md).
2. In the project folder, run `make setup`, `make test` and `make data`. The 21 tests should pass. This part is already written: the data split and the scorer.
3. Read `src/run_sql.py` and explain to yourself why it compares rows and not SQL text.
4. Write the baseline: let the untrained model answer the 200 test questions, and score it.
5. Fine-tune with LoRA, score again, then sort the wrong answers by type.
6. Add the guard: only a single `SELECT`, a read-only database and a time limit.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Model | Arena example | Your accuracy | Your invalid SQL |
|---|---|---|---|
| Untrained model | 61% |  |  |
| After LoRA | 78% |  |  |
| After fixing the biggest error group | 84% |  |  |

**Before you trust your number:** is any test question also in the training data? The brief shows how to check.
