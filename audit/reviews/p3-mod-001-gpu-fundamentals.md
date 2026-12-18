# Review: Phase 3 · mod-001 GPU Fundamentals (pilot)

Reviewed 2026-12-18. Facts checked against NVIDIA datasheets, the CUDA C++ Programming Guide (compute-capability tables) and the arithmetic in each file. Status: **report only, nothing fixed yet.**

**Rubric** (1–5 each): **Cor**rect · **Cur**rent (as of Dec 2026) · **Deep** (explains why and the trade-offs) · **Prac**tical (code/exercises/answers work) · **Clr** clear.
**Verdict:** Keep · Fix (listed issues) · Rewrite · Cut.

## Scores

| File | Cor | Cur | Deep | Prac | Clr | Verdict |
|---|---|---|---|---|---|---|
| lecture-notes/01-gpu-architecture.md | 4 | 4 | 5 | 5 | 4 | Keep (minor fixes) |
| lecture-notes/02-cuda-programming-model.md | 3 | 4 | 4 | 4 | 4 | **Fix** |
| lecture-notes/03-cuda-memory-hierarchy.md | 3 | 4 | 5 | 4 | 4 | **Fix** |
| lecture-notes/04-warps-and-occupancy.md | 4 | 5 | 5 | 5 | 4 | **Fix** (1 error) |
| lecture-notes/05-roofline-model.md | 5 | 4 | 4 | 5 | 4 | Keep (+1 addition) |
| lecture-notes/06-gpu-generations.md | 3 | 2 | 4 | 4 | 4 | **Fix** (currency) |
| quizzes/module-001-quiz.md | 5 | 5 | 3 | 5 | 5 | Keep (+1 question) |
| exercises 01–06 (graders) | 5 | 4 | 4 | 4 | 4 | Keep |
| resources.md, source-digest.md | – | – | – | – | – | not reviewed |

**Overall: worth keeping.** The arithmetic is almost all right (every spec, ridge point and occupancy calculation I checked is correct), it explains *why* rather than just listing facts, and it is consistently structured. There are 6 outright errors and one stale lecture. All are fixable in about an hour.

## Must fix: wrong as written

| # | File · line | Problem | Fix |
|---|---|---|---|
| 1 | 02 · L570 (A2) | "253 threads hit the guard." 3907 × 256 − 1,000,003 = **189**. | Change 253 → 189. |
| 2 | 02 · L308–310 | "You don't need to synchronize within a warp." False since Volta (independent thread scheduling): lanes are not guaranteed to be in lockstep. Contradicts lecture 04's `_sync` section. | Say warp lanes *usually* converge but are not guaranteed to; use `__syncwarp()` / `_sync` intrinsics, never implicit warp-synchronous code. |
| 3 | 02 · L509–511 | "No separate stack, no preemption." GPU threads do have a per-thread stack in local memory (lecture 03 discusses stack frames), and compute preemption exists since Pascal. | Rewrite as: no OS scheduling or blocking syscalls, and a finished thread doesn't pick up new work. |
| 4 | 03 · L487–489 | Matmul reuse is swapped: "each row of A is read by … all of output column j". Row *i* of A is reused by all of output **row** *i*; column *j* of B by output **column** *j*. | Swap the two. |
| 5 | 03 · L577–581 (A4) | Amdahl contradiction: "half the kernel went 32× slower" gives ~16.5× total, not "~2×". | State the base: "if the conflicted accesses are 50% of the *slow* (unpadded) kernel, padding gives ~1.9×; removing it costs the same." |
| 6 | 04 · L83–88 | Little's Law applied backwards: "400 / 4 ≈ 100 slots". Concurrency = latency × throughput = 400 × 4 ≈ **1,600** independent warp-instructions per SM (≈400 per scheduler). The deep dive at L667 states it correctly. | Fix the formula and number. |
| 7 | 06 · L475–480 (A5) | Predicts a "1.5–2.5× speedup" moving to L40S. Speed-up = min(91.6, AI × 0.864) / 17.6 TFLOPS, so it depends entirely on AI: at AI = 10 it is a **2× slowdown**; it only breaks even near AI ≈ 20. | Work the AI-dependence; say it can be slower. |

## Should fix: imprecise or outdated

| File · line | Issue |
|---|---|
| 06 · L207–208 | "H100 … dominant training chip for frontier-scale models in 2026." By Dec 2026 that's GB200/GB300 (Blackwell). |
| 06 · L351–382 | Blackwell is still framed as a "preview … numbers too fluid". Blackwell (B200, B300/GB300 NVL72) has been shipping since 2025 with final datasheets. Needs a real table row (B200: ~180 GB HBM3e, ~8 TB/s, ~2.25 PFLOPS dense BF16, FP4) plus a line on rack-scale NVL72. Also add H200 (141 GB, 4.8 TB/s), mentioned only in passing. |
| 06 · L36–40 | Prices with no date: "~$10k at spot", and an 8-GPU node "~$200k" that's below the GPU cost at the quoted H100 price. Date them or drop the figures. |
| 06 · L77 | H100 max shared memory per block is **227 KB** (228 KB per SM). Lecture 03 has it right. |
| 06 · L104–107 | "Max warps dropped from 64 (Ampere) to 48 (Ada)." It's data-center vs consumer: GA102 (CC 8.6) was already 48. The training claim attached to it is speculative. |
| 06 · L281 | L40S L2 "*largest of any current SKU*": only true within the table. |
| 06 · L334 | "RTX 4090: No ECC." The 4090 supports GDDR6X ECC (off by default; enabled via `nvidia-smi -e 1`). **Verify, then reword.** |
| 06 · L340–341 | "Consumer drivers lack some MIG." MIG is a hardware feature of A100/A30/H100/H200/B200 only; L40S lacks it too. |
| 06 · L191–196 | "Consumer vs data-center has been the determinant since Ampere" for 64 vs 128 cores/SM, but H100 (data-center) has 128. |
| 01 · L76–77 | "~95% control logic / ~5% arithmetic" for a CPU has no source and is exaggerated. Drop the percentages and keep the shape. |
| 01 · L371 | "register / shared / L2 / global … since G80 (2006)": G80 had no L2 for global memory; that arrived with Fermi (2010). |
| 01 · L393–394 | "More threads reduce occupancy because each thread gets fewer registers" muddles cause and effect, and the "256 × 4 sweet spot" is folklore. Point to lecture 04's register-cap math instead. |
| 01 · L305 | "Tensor path is 4–16× faster": the table directly above shows 2× for the 4090 with FP32 accumulate. |
| 01 · L37, L46 | Server CPUs "8–128 cores": 2026 parts reach 192 (EPYC Turin) / 288 (Xeon 6 E-core). |
| 03 · L8, L337–341 | "8–32× cost of strided access": DRAM traffic waste is capped at 8× for FP32 (32-byte sectors). 32× is the *request* count, not bytes. |
| 03 · L288–290 | GDDR list stops at GDDR6X / 384-bit; RTX 50 uses GDDR7 at 28–30 Gbps on up to 512-bit. |
| 03 · P2/A2 | The answer assumes 256 threads/block, which the question never states. |
| 05 · L148 | GEMM AI 683 is "orders of magnitude above the ridge on *any* GPU": true for FP32 ridges, but only ~2× the H100 BF16 tensor-core ridge (~295). |
| 02 · L412–416 | The PyTorch stream example needs pinned memory for `non_blocking=True` to overlap, plus `wait_stream`/`record_stream` before using the result. As written it teaches a race. |

## Missing (depth)

- **05: tensor-core ridges in the main table.** The ridge table is FP32-only, but every LLM matmul runs on tensor cores. Add BF16/FP8 columns: A100 ≈ 153, H100 ≈ 295 / 590. Right now that only appears in the bolted-on deep dive.
- **Quiz:** the module README promises "Explain why LLM decode is memory-bound", but no question tests it. Add one (decode AI ≈ batch size vs ridge ≈ 295).
- **Module-wide:** each lecture has a "Deep dive" appended *after* "End of Lecture", which repeats the lecture. Either fold its unique bits (TMEM/tcgen05, decode derivation, reduction ladder) into the body, or retitle it "Going further".

## Mechanical (from the sweep)

- The Volkov SC08 paper link (`mc.stanford.edu/...SC08_Volkov_GPU.pdf`) is dead in 03 and 04. Replace it with the ACM DL / author copy.
- The exercise graders have no reference solution, so I could only confirm they reject the starter, not that they accept a correct answer. The hard-coded constants in 02 and 06 (A100 19.5 / 2,039 / 312; H100 67 / 3,350 / 989; 4090 82.6 / 1,008) all match the datasheets.
