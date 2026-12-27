---
arena: infra/project-202.arena.json
level: Advanced
---

# Project 202 Arena: Custom GPU Kernels

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** an NVIDIA GPU with CUDA. Nsight Compute needs access to performance counters, which some cloud notebooks block.

1. Read the [brief](brief/README.md), then follow it [step by step](brief/STEP_BY_STEP.md).
2. Start with GELU, the smallest of the four kernels. Check its output against PyTorch before you time it.
3. Before you run it, write down the speed you expect from the roofline.
4. Profile it, and explain any gap between your guess and the result.
5. Move on to LayerNorm, then attention.
6. Grade yourself with the [rubric](brief/rubric.md).

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| Kernel | PyTorch | Yours | Speed you predicted | Why they differ |
|---|---|---|---|---|
| GELU |  |  |  |  |
| LayerNorm |  |  |  |  |
| RoPE |  |  |  |  |
| Attention |  |  |  |  |
