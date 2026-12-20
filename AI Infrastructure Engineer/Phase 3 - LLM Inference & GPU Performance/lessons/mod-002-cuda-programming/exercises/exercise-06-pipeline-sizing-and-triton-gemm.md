# Ex 06: Size a Pipeline, then Race a Triton GEMM against cuBLAS

**Goal:** turn Lessons 3 and 4 into numbers: predict how many pipeline stages a GEMM
needs, then measure a Triton GEMM against cuBLAS and say which resource binds.
**Time:** ~3 h. **Needs:** an NVIDIA GPU with BF16 tensor cores (A100, L4, H100;
Colab/Kaggle T4 has no BF16, use FP16), `pip install triton`.

## Part A: paper (no GPU)

For your GPU, look up SM count, HBM bandwidth, shared memory per SM, and dense
BF16 (or FP16) peak. Then compute for a 128 × 128 tile with `BK = 64`:

1. Bytes per stage (A tile + B tile, 2 bytes per element).
2. Bytes in flight per SM needed to saturate HBM, using an assumed latency of 600 ns
   (`bandwidth / SMs × latency`).
3. FLOPs per stage, and the time per stage at one SM's share of peak
   (`peak / SMs`).
4. The minimum number of stages so loads stay ahead of math (`ceil(latency / time per stage) + 1`).
5. The maximum number of stages that fit in the shared-memory budget.

## Part B: measure

1. Take the Triton GEMM from Lesson 4. Run it at `M = N = K = 4096` in BF16 with
   `BM, BN, BK = 128, 128, 32` and `num_stages ∈ {2, 3, 4, 5}`, `num_warps ∈ {4, 8}`.
2. Time with CUDA events: warm up 20 iterations, then take the median of 100.
   Flush L2 between runs (write a 100 MB buffer).
3. Time `torch.matmul` on the same inputs the same way.
4. Compute achieved TFLOPS = `2·M·N·K / time` and the percentage of your GPU's dense peak.

## Deliverable: `GEMM_REPORT.md`

| config | stages | warps | ms | TFLOPS | % of peak | vs cuBLAS |
|---|---|---|---|---|---|---|

Plus three paragraphs:

- Does your Part A stage count match the best `num_stages` you measured? If not, say what the model left out.
- Which resource binds the best config (compute, shared memory, registers, wave quantization)? Support it with one `ncu` number.
- Run again at `M = 16, N = K = 8192`. Is it compute- or memory-bound? Show the arithmetic intensity and the bytes-over-bandwidth floor next to your measurement.

## Pass criteria

- Part A numbers shown with units and the formula used.
- No result above the dense peak (if there is one, your harness is wrong; fix it and say what it was).
- The skinny-shape run is within 2× of the bandwidth floor or you explain the gap.
- A recommendation: for which shapes would you ship Triton, and for which cuBLAS?
