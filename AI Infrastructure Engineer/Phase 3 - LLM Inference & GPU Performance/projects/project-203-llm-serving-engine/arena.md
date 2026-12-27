---
arena: infra/project-203.arena.json
level: Advanced
---

# Project 203 Arena: LLM Serving Engine

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** one NVIDIA GPU. The brief uses an H100 and an 8B model. A smaller card and a smaller model work too, if vLLM runs on the same pair for comparison.

1. Read the [brief](brief/README.md), then follow it [step by step](brief/STEP_BY_STEP.md).
2. Start with a loop that serves one request at a time. Measure it.
3. Add continuous batching, and measure again.
4. Add the paged KV cache, then streaming.
5. Run vLLM on the same GPU with the same requests, and compare honestly.
6. Grade yourself with the [rubric](brief/rubric.md).

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Version | Goodput (requests/s) | p95 TTFT | p95 TPOT |
|---|---|---|---|
| One request at a time |  |  |  |
| Continuous batching |  |  |  |
| Paged KV cache |  |  |  |
| vLLM, same GPU |  |  |  |
