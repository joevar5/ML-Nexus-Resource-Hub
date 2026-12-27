---
arena: infra/project-201.arena.json
level: Intermediate to Advanced
---

# Project 201 Arena: Model Optimization Pipeline

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** an NVIDIA GPU. The targets in the brief are for an A100. Any recent NVIDIA card works if you compare with your own baseline on the same card.

1. Read the [brief](brief/README.md), then follow it [step by step](brief/STEP_BY_STEP.md).
2. Start with one model, ResNet-50, and one change, FP16. Get the whole loop working: convert, check accuracy, time it.
3. Add INT8. Stop the pipeline if accuracy falls below your limit.
4. Add ONNX and TensorRT.
5. Grade yourself with the [rubric](brief/rubric.md).

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Version | Accuracy | p50 latency | p99 latency | Size on disk |
|---|---|---|---|---|
| FP32 baseline |  |  |  |  |
| FP16 |  |  |  |  |
| INT8 |  |  |  |  |
| TensorRT |  |  |  |  |
