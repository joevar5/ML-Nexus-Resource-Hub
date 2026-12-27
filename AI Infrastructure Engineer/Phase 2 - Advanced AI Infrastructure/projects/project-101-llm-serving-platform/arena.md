---
arena: infra/project-101.arena.json
level: Intermediate to Advanced
---

# Project 101 Arena: LLM Serving Platform

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** one NVIDIA GPU with 16 to 24 GB of memory. A free cloud notebook works with a smaller model, such as Qwen2.5-1.5B. Check today's GPU limits first.

1. Read the [brief](brief/README.md).
2. Serve the model with `vllm serve` and send it one request.
3. Run `vllm bench serve` with prompts as long as your users' prompts. Save the output: this is your baseline.
4. Change **one** thing, such as INT4 weights, and run the same benchmark again.
5. Work out the cost per million tokens from the GPU's real hourly price.
6. Write down one change that did **not** help. Interviewers ask about those.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Measure | Arena example | Yours: baseline | Yours: final |
|---|---|---|---|
| p95 TTFT | 2.4 s → 0.6 s |  |  |
| p95 TPOT | 58 ms → 31 ms |  |  |
| Goodput | 41% → 98% |  |  |
| Cost per 1M tokens | $0.222 |  |  |
| Quality on 20 of your own questions | not in the game |  |  |
