---
interview: infra/p3-mock-interview.interview.json
level: Advanced
read: 30
---

# Mock Interview: 25 LLM Inference Questions

Every question with what the interviewer is testing, a plain-words explanation, a strong answer, the follow-up and the red flag.

## Round 1: GPU & kernels

### GPU pick

> **Interviewer:** "We need GPUs for a new 70B chat product. H100, H200, B200 or L40S?"

**What they're testing:** Matching hardware to the bound, and comparing price per token, not per hour.

**In plain words:** Delivery trucks: a bigger engine (FLOPs) doesn't help if the road is narrow and the trunk small (bandwidth and memory). Decode needs the road and the trunk.

**Short answer:** Decide by the bound: decode wants bandwidth and memory, prefill wants FLOPs, TP wants NVLink.

- **Mechanism:** decode is memory-bound, so tokens/s follows HBM bandwidth and KV room follows capacity. Prefill is compute-bound, so it follows tensor-core FLOPs. Tensor parallelism needs NVLink.
- **Numbers:** H100 has 80 GB, 3.35 TB/s and ~989 TFLOPS BF16. H200 has the same compute with 141 GB at 4.8 TB/s, so it wins on long context and big KV. B200 has ~192 GB, ~8 TB/s and FP4. L40S has 48 GB of GDDR6 at 864 GB/s and no NVLink: good for small models and cheap prefill, poor for 70B with TP.
- **Trade-off:** the cheapest per hour is rarely the cheapest per token. Compare tokens per dollar at your SLO.
- **Measure:** benchmark goodput on your own trace on each candidate, then divide by the hourly price.

**Number to remember:** H100 80 GB · 3.35 TB/s · H200 141 GB · 4.8 TB/s · same compute

**Follow-up:** "An H200 costs 30% more per hour than an H100. When is it worth it?" **Strong reply:** When decode throughput or KV room is the limit: 43% more bandwidth and 76% more memory allow bigger batches and fewer TP shards. If goodput per GPU rises by more than 30%, it's cheaper per token.

**Red flag:** Choosing on TFLOPS alone.

Learn: [GPU generations](../../lessons/mod-001-gpu-fundamentals/lecture-notes/06-gpu-generations.md) · Practice: [GPU Build Lab](../../lessons/mod-001-gpu-fundamentals/build-lab/p3-gpu-fundamentals-build-lab.md)

### Nsight triage

> **Interviewer:** "This model is slow. You have Nsight. How do you decide whether it's compute, bandwidth or launch overhead?"

**What they're testing:** A method that goes from wide to narrow.

**In plain words:** First watch the whole kitchen on CCTV (the timeline), then time one chef closely (one kernel).

**Short answer:** nsys shows where time goes (gaps, tiny kernels, copies); ncu shows why one kernel is slow.

- **Mechanism:** start with the `nsys` timeline. Gaps between kernels or thousands of short kernels mean launch or CPU overhead. Long memcpys or syncs mean host-bound work.
- **Then:** run `ncu` on the hottest kernel. High memory throughput % means it is bandwidth-bound. High SM/tensor % means compute-bound. Both low means latency, occupancy or a poor launch config.
- **Trade-off:** ncu replays kernels and is slow, so profile a few iterations under NVTX ranges, not the whole run.
- **Measure:** place the kernel on the roofline: arithmetic intensity against the ridge (~295 FLOP/byte on H100 BF16).

**Number to remember:** ncu Speed of Light: memory % vs compute %

**Follow-up:** "ncu says 30% memory throughput and 25% compute. Now what?" **Strong reply:** It's neither bound: it's latency-bound. Check occupancy, the launch configuration, the warp stall reasons and whether the kernel is simply too small to fill the GPU.

**Red flag:** Running ncu on everything first, or trusting nvidia-smi utilization.

Learn: [Nsight Systems & Compute](../../lessons/mod-003-performance-profiling/lecture-notes/01-nsys-nsight.md) · Practice: [Profiling Build Lab](../../lessons/mod-003-performance-profiling/build-lab/p3-profiling-build-lab.md)

### 30% utilization

> **Interviewer:** "Under load our GPU sits at 30% utilization. Debug it."

**What they're testing:** Recognising that the GPU is waiting on something else.

**In plain words:** A fast chef waiting for ingredients: the kitchen is at 30% because the runner is slow.

**Short answer:** Find what the GPU waits on: the CPU, launches, syncs, copies, or a batch that is too small.

- **Mechanism:** `nvidia-smi` utilization counts time with any kernel running, not how busy the SMs are. Low numbers mean the GPU is idle between kernels.
- **Usual causes:** CPU-side tokenization or data loading, Python launch overhead at small batch, `.item()` or other syncs in the loop, pageable host-to-device copies, a scheduler capped by `max_num_seqs`, or KV pressure causing preemptions.
- **Fixes:** larger batches, CUDA graphs for decode, pinned memory with async copies, removing syncs, and moving preprocessing off the critical path.
- **Measure:** an nsys timeline before and after, plus tokens/s and SM efficiency instead of util %.

**Number to remember:** "GPU util" only means a kernel was running

**Follow-up:** "max_num_seqs is already 256 and KV is only 40% used. What next?" **Strong reply:** The scheduler isn't the limit. Look at the CPU (tokenization, detokenization, Python per step), CUDA graphs for small decode batches, hidden syncs, and whether clients are sending too slowly to fill the batch.

**Red flag:** "Buy a bigger GPU."

Learn: [Finding the bottleneck](../../lessons/mod-003-performance-profiling/lecture-notes/02-bottleneck-identification.md) · Practice: [Profiling Build Lab](../../lessons/mod-003-performance-profiling/build-lab/p3-profiling-build-lab.md)

### Fused RMSNorm

> **Interviewer:** "Write a fused RMSNorm kernel. How do you know it's good?"

**What they're testing:** Memory-bound kernel design and honest benchmarking.

**In plain words:** Pick up each number once, do everything you need with it in hand, and put it down once.

**Short answer:** One block per row: vector loads, FP32 sum of squares, warp-shuffle reduce, scale, one write.

- **Mechanism:** load the row once with 16-byte loads, accumulate the sum of squares in FP32, reduce across the warp with shuffles and across warps with shared memory, compute `rsqrt(mean + eps)`, multiply by the weight from registers, and store once. One read and one write per element.
- **Numbers:** eager PyTorch launches several kernels and moves the data several times. A fused kernel usually lands at 2–4× faster and 80–90% of peak bandwidth.
- **Trade-off:** `torch.compile` often fuses this for you. Write the kernel when you need it fused into something larger (residual add, quantization).
- **Measure:** check max abs error first, then warm up, time with CUDA events, report median and p95, and state % of HBM peak.

**Number to remember:** memory-bound: target ≥ 80% of HBM bandwidth

**Follow-up:** "Your kernel is 3× faster than eager PyTorch. Is that good?" **Strong reply:** Compare with the roofline instead: bytes moved ÷ time against peak bandwidth. 3× over eager can still be 40% of peak. And compare with torch.compile, which is the real baseline.

**Red flag:** Timing without warmup or synchronize, or comparing only with eager.

Learn: [Kernel fusion](../../lessons/mod-004-transformer-optimization/lecture-notes/02-kernel-fusion.md) · Practice: [Project 202 Arena](../../projects/project-202-custom-gpu-kernels/arena.md)

### FlashAttention

> **Interviewer:** "FlashAttention computes exactly the same thing as normal attention. So why is it 2–4× faster?"

**What they're testing:** IO-awareness: thinking in bytes moved, not FLOPs.

**In plain words:** Instead of writing every intermediate result on a whiteboard across the room (HBM) and walking back to read it, keep a small notepad on your desk (SRAM).

**Short answer:** It never writes the N×N score matrix to HBM: tiles stay in SRAM and an online softmax rescales partial sums.

- **Mechanism:** standard attention writes S = QKᵀ to HBM, reads it back for softmax, writes P, then reads it again for PV. FlashAttention loads a Q tile into SRAM, streams K/V tiles past it, keeps a running max and denominator, rescales earlier sums when the max changes, and normalizes once at the end.
- **Numbers:** memory goes from O(N²) to O(N). At 4K tokens that is 32 MB of scores per head that never touch HBM, and the kernel becomes compute-bound instead of memory-bound.
- **Trade-off:** you need a custom kernel per GPU generation (FA2 for Ampere/Hopper, FA3 uses Hopper async features). Backward needs recomputation.
- **Measure:** speed-up against the SDPA math backend at the same dtype, and memory against sequence length.

**Number to remember:** 4K seq: 4,096² × 2 B = 32 MB of scores per head avoided

**Follow-up:** "Why does it need to rescale earlier results?" **Strong reply:** Softmax subtracts the row maximum for stability. Tiles arrive one by one, so when a new tile has a bigger max, earlier exponentials and sums were computed against a smaller one. Multiplying them by exp(m_old − m_new) puts everything on the same reference.

**Red flag:** "It does fewer FLOPs" or "it approximates attention".

Learn: [Attention optimization](../../lessons/mod-004-transformer-optimization/lecture-notes/01-attention-optimization.md) · Practice: [Project 202 Arena](../../projects/project-202-custom-gpu-kernels/arena.md)

## Round 2: Memory & decode speed

### KV cache size

> **Interviewer:** "How much memory does the KV cache need for a 70B model at 32K context with 100 concurrent users?"

**What they're testing:** Deriving it from the architecture, and knowing what GQA and precision do to it.

**In plain words:** Every token leaves a note (its K and V) in every layer for later tokens to re-read. The notes pile up per user, per token.

**Short answer:** bytes/token = 2 × layers × KV heads × head dim × bytes; for Llama-70B that is 320 KB in FP16.

- **Formula:** K and V for every layer: `2 × layers × kv_heads × head_dim × bytes_per_value`.
- **Numbers:** Llama-3-70B has 80 layers, 8 KV heads (GQA) and head dim 128. In FP16 that is 2 × 80 × 8 × 128 × 2 = 327,680 B ≈ 320 KB per token. 100 users × 32K = 3.2M tokens ≈ **1.05 TB**. FP8 KV halves it to ~520 GB. Without GQA (64 KV heads) it would be 8× larger.
- **Trade-off:** real users rarely sit at full context, so paged allocation sized to the average length (with preemption) needs far less. Plan for the p95 length, not the maximum.
- **Measure:** KV usage % and preemptions per second from the engine at your real length distribution.

**Number to remember:** 2·80·8·128·2 B = 320 KB/token → 1.05 TB for 3.2M tokens

**Follow-up:** "Would MLA or sliding-window attention change this?" **Strong reply:** Yes. MLA stores one small compressed latent per token per layer instead of per-head K and V, cutting KV several-fold. Sliding window caps how many tokens a layer keeps to the window size.

**Red flag:** Forgetting the factor 2 for K and V, or using the 64 query heads instead of the 8 KV heads.

Learn: [Memory profiling](../../lessons/mod-003-performance-profiling/lecture-notes/03-memory-profiling.md) · Practice: [Transformer Build Lab](../../lessons/mod-004-transformer-optimization/build-lab/p3-transformer-build-lab.md)

### PagedAttention

> **Interviewer:** "What problem does PagedAttention solve? Why not just allocate each request's KV cache up front?"

**What they're testing:** Understanding memory fragmentation and why it limits throughput.

**In plain words:** A hotel that books every guest the biggest suite for the longest possible stay is full while most rooms are empty. Paging hands out rooms night by night.

**Short answer:** KV memory fragmentation: KV lives in fixed blocks through a block table, like virtual memory.

- **Problem:** engines used to reserve contiguous KV for the maximum length of every request. Most of it was never used, and the gaps fragmented memory, so batches stayed small.
- **Mechanism:** KV is stored in fixed blocks (e.g. 16 tokens) allocated on demand; a per-sequence block table maps logical positions to physical blocks, and the attention kernel reads through it.
- **Bonus:** blocks can be shared with reference counts, which enables prefix caching and parallel sampling with copy-on-write.
- **Measure:** KV usage %, fragmentation and max concurrent sequences before and after.

**Number to remember:** waste falls from 60–80% to under 4% → 2–4× more concurrent requests

**Follow-up:** "What does paging cost?" **Strong reply:** An extra indirection: the attention kernel looks up the block table. Smaller blocks waste less but cost more lookups. The kernel overhead is a few percent, far outweighed by the bigger batches.

**Red flag:** Saying it makes the attention math faster.

Learn: [Serving frameworks](../../lessons/mod-007-production-deployment/lecture-notes/01-serving-frameworks.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

### Quantization pick

> **Interviewer:** "We serve a 70B on H100s. FP8, INT8, INT4 or NVFP4: which, and how do you know it didn't hurt quality?"

**What they're testing:** Matching the format to the hardware, and evaluation discipline.

**In plain words:** Like compressing photos: artifacts invisible in a thumbnail can ruin a print. Test on what your users actually look at.

**Short answer:** Default to FP8 on Hopper; INT4 weight-only for memory-bound small batches; NVFP4 on Blackwell.

- **FP8 (E4M3):** native on H100/Ada, weights and KV, close to lossless with per-tensor or per-channel scales. The default on Hopper.
- **INT8 W8A8:** works on A100, but activation outliers need SmoothQuant-style scaling. **INT4 weight-only** (GPTQ, AWQ): 4× smaller, great for low-batch decode, but more loss and dequant overhead at high batch. **NVFP4:** Blackwell only, micro-block scales.
- **Trade-off:** fewer bits means fewer bytes per token and more batch room, at a quality cost that grows with harder tasks and long reasoning.
- **Measure:** task evals (not just perplexity) against the BF16 baseline, plus latency and throughput at your real batch size, behind a canary.

**Number to remember:** FP8 = ½ the bytes, usually < 1% loss on task evals

**Follow-up:** "Perplexity changed by only 0.02. Can we ship?" **Strong reply:** Not on perplexity alone. Run task evals (coding, math, long context), compare outputs on real prompts, then canary with quality metrics. Small perplexity changes can hide large drops on reasoning.

**Red flag:** Picking INT4 because it's smallest, or measuring only perplexity.

Learn: [Quantization](../../lessons/mod-005-model-compression/lecture-notes/01-quantization.md) · Practice: [Project 201 Arena](../../projects/project-201-llm-optimization-pipeline/arena.md)

### Speculative decoding

> **Interviewer:** "Would you turn on speculative decoding for our API? When does it help and when does it hurt?"

**What they're testing:** Knowing it trades spare compute for latency, so the answer depends on load.

**In plain words:** An assistant drafts the next few words and the expert approves a whole draft at a glance. Great when the expert is idle, wasteful when they're swamped.

**Short answer:** A cheap draft proposes k tokens and the target verifies them in one pass: it helps memory-bound, low-batch decode.

- **Mechanism:** decode at small batch is limited by reading the weights. Verifying k drafted tokens costs about one forward pass, so every accepted token is nearly free. Rejection sampling keeps the output distribution exactly the same.
- **Helps:** low batch, latency-sensitive traffic, and predictable text (code, structured output, edits) with a high acceptance rate.
- **Hurts:** high batch, where the GPU is already compute-bound and rejected tokens are wasted work, and low-acceptance traffic. Draft models also need memory and KV.
- **Measure:** acceptance rate and TPOT at your real batch sizes; turn it off above the batch where it stops paying.

**Number to remember:** 2–3× at batch 1 with high acceptance; can lose at high batch

**Follow-up:** "The acceptance rate is 40%. Is it worth it?" **Strong reply:** Expected tokens per verification are (1 − α^(k+1)) ÷ (1 − α): with α = 0.4 and k = 4, about 1.65, before paying for the draft. That's marginal: worth it only at very low batch. Otherwise try a better draft (e.g. EAGLE) or turn it off.

**Red flag:** Saying it lowers quality (with proper rejection sampling it doesn't), or turning it on everywhere.

Learn: [Speculative decoding](../../lessons/mod-004-transformer-optimization/lecture-notes/03-speculative-decoding.md) · Practice: [Transformer Build Lab](../../lessons/mod-004-transformer-optimization/build-lab/p3-transformer-build-lab.md)

### Lower ITL

> **Interviewer:** "Product wants faster streaming, with lower inter-token latency, but finance won't accept lower throughput. What do you do?"

**What they're testing:** Knowing which levers make each step cheaper without shrinking the batch.

**In plain words:** Make each stop faster instead of taking fewer passengers.

**Short answer:** Remove what each decode step waits on: launch overhead, prefill stalls and extra bytes.

- **CUDA graphs:** capture decode so hundreds of launches become one; this matters most at small batch.
- **Chunked prefill:** stops long prompts from stalling steps. **FP8 weights and KV** cut the bytes read per step.
- **Batch knee:** TPOT is flat while decode is memory-bound and climbs once it turns compute-bound; run just below that knee. Speculative decoding helps at low load only.
- **Measure:** TPOT p50/p99 against batch size, before and after each change.

**Number to remember:** a decode step ≥ weight bytes ÷ bandwidth (16 GB ÷ 3.35 TB/s ≈ 4.8 ms)

**Follow-up:** "CUDA graphs helped at batch 4 but not at batch 128. Why?" **Strong reply:** At small batch a step is dominated by CPU launch overhead for hundreds of short kernels. At large batch the kernels are long, the GPU is the bottleneck, and launch overhead is already hidden.

**Red flag:** Reducing the batch size as the only lever.

Learn: [CUDA graphs & streams](../../lessons/mod-008-advanced-topics/lecture-notes/01-cuda-graphs-streams.md) · Practice: [Advanced Build Lab](../../lessons/mod-008-advanced-topics/build-lab/p3-advanced-build-lab.md)

## Round 3: Serving engine

### Request → first token

> **Interviewer:** "A user hits send in our chat app. Walk me through everything that happens until the first token shows on their screen."

**What they're testing:** Whether you know the whole path, and which part dominates TTFT under load.

**In plain words:** Like a restaurant order: it's taken at the door, waits for a table, and the kitchen has to cook the starter (prefill) before the first plate leaves.

**Short answer:** Gateway → tokenize → queue → admit (KV fits) → prefill → sample → detokenize → flush over SSE.

- **Path:** the gateway authenticates and rate-limits, the server tokenizes, the scheduler queues the request, admits it when its KV blocks fit, runs prefill (compute-bound, ~2 × params × prompt tokens FLOPs), samples the first token, detokenizes and flushes it as an SSE event.
- **Numbers:** an 8B model with a 2,000-token prompt needs ~32 TFLOPs; at ~50% of 989 TFLOPS that is ~65 ms. Queueing often dominates under load.
- **Trade-off:** larger batches raise throughput but add queueing and prefill interference to TTFT.
- **Measure:** TTFT split into queue time and prefill time, per prompt-length bucket.

**Number to remember:** TTFT = queue + prefill + network; 8B, 2K prompt ≈ 65 ms prefill on H100

**Follow-up:** "TTFT p99 jumped from 400 ms to 3 s, but prefill time didn't change. Where do you look?" **Strong reply:** Queue time. If prefill is flat, requests are waiting: either arrivals exceed capacity, or admission is blocked because the KV cache is full. I'd check requests waiting, KV usage and preemptions.

**Red flag:** Treating TTFT as pure model compute and forgetting queueing.

Learn: [Request lifecycle](../../lessons/mod-007-production-deployment/lecture-notes/04-request-lifecycle-streaming.md) · Practice: [Production Build Lab](../../lessons/mod-007-production-deployment/build-lab/p3-production-build-lab.md)

### SSE & cancel

> **Interviewer:** "We stream tokens over SSE. Users say answers arrive in bursts, and our GPU bill shows tokens nobody read. What's wrong?"

**What they're testing:** Production streaming details end to end, and whether cancellation reaches the engine.

**In plain words:** Like a radio broadcast: if someone in the middle records and replays every few seconds (proxy buffering), listeners hear bursts; and if the listener has left, stop talking.

**Short answer:** `data: …` plus a blank line per event, no proxy buffering, heartbeats, and disconnect → abort → free KV.

- **Format:** each event is `data: <json>\n\n`, ending with `data: [DONE]`. Flush after every token.
- **Proxies:** turn buffering off (`proxy_buffering off` or `X-Accel-Buffering: no`) and send a `: keep-alive` comment every ~15 s so idle timeouts don't cut long pauses.
- **Cancel:** watch for the client disconnect, call the engine's abort, and the scheduler frees the KV blocks at the next step. Propagate disconnects through every hop (gateway → router → engine).
- **Measure:** generated tokens vs delivered tokens; a gap means ghost generations.

**Number to remember:** one leaked sequence per disconnect drains the KV pool in hours

**Follow-up:** "How would you prove the GPU is generating for closed tabs?" **Strong reply:** Compare generated tokens with delivered tokens, and gateway disconnects with engine aborts. If the gateway saw 40,000 disconnects and the engine 0 aborts, cancellation isn't propagated.

**Red flag:** "Just use WebSockets" without dealing with buffering or cancellation.

Learn: [Request lifecycle & streaming](../../lessons/mod-007-production-deployment/lecture-notes/04-request-lifecycle-streaming.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

### Continuous batching

> **Interviewer:** "Explain continuous batching. Why is it better than static batching, and how do you still meet latency deadlines?"

**What they're testing:** Iteration-level scheduling, plus SLO-aware limits on it.

**In plain words:** A bus that leaves only when full and doesn't return until the last passenger gets off, versus a train that picks up and drops off at every stop.

**Short answer:** Requests join and leave the batch every decode step, so nobody waits for the longest sequence.

- **Static:** a batch starts together and ends when its longest sequence finishes; short requests sit idle and new arrivals wait for the whole batch.
- **Continuous (iteration-level, Orca):** the scheduler rebuilds the batch every step, admitting new requests as soon as KV blocks free up.
- **Deadlines:** cap each iteration with a token budget so TPOT stays under the SLO, and admit only what the KV pool can hold.
- **Measure:** goodput (requests per second meeting TTFT and TPOT) across a rate sweep.

**Number to remember:** several times the throughput of static batching at the same latency

**Follow-up:** "Why not make the batch as large as possible?" **Strong reply:** Once decode turns compute-bound, each step gets slower, raising TPOT for everyone; and the KV pool runs out, causing preemptions. Choose the largest batch that keeps TPOT p99 under the SLO.

**Red flag:** Confusing it with dynamic batching (waiting a few ms to group requests).

Learn: [Serving frameworks](../../lessons/mod-007-production-deployment/lecture-notes/01-serving-frameworks.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

### Chunked prefill

> **Interviewer:** "One customer pastes 100K-token documents, and every other chat freezes for seconds. Fix it."

**What they're testing:** Knowing why prefill stalls decode, and how scheduling fixes it.

**In plain words:** One huge order blocks the counter. Slice it, and serve everyone else between the slices.

**Short answer:** Split long prefills into chunks that share each iteration with everyone's decode tokens.

- **Mechanism (Sarathi-Serve):** each iteration has a token budget (e.g. 512–2,048). Running sequences get their decode token first; the rest of the budget goes to a slice of the long prompt.
- **Effect:** no step takes seconds, so TPOT for everyone stays smooth; the long prompt finishes a little later.
- **Also:** a separate long-context pool, or prefill/decode disaggregation at scale, and per-tenant limits on prompt length.
- **Measure:** inter-token latency p99 against prompt length of concurrent requests.

**Number to remember:** 100K-token prefill on an 8B ≈ 3 s stall if done in one step

**Follow-up:** "How do you pick the chunk size?" **Strong reply:** It's a trade-off: small chunks keep decode smooth but make prefill less efficient and that request's TTFT longer. Pick the largest chunk that keeps each iteration under the TPOT SLO, usually 512–2,048 tokens, and watch ITL p99.

**Red flag:** Only "limit the prompt length".

Learn: [Serving frameworks](../../lessons/mod-007-production-deployment/lecture-notes/01-serving-frameworks.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

### Pick an engine

> **Interviewer:** "vLLM, TensorRT-LLM or SGLang: how would you choose for us?"

**What they're testing:** Fair benchmarking methodology.

**In plain words:** Test-drive the cars on your own commute, not the brochure's track.

**Short answer:** Same trace, Poisson arrivals, a rate sweep, goodput per dollar at your SLO; then weigh features and operations.

- **Method:** replay your real prompt and output lengths with Poisson arrivals, sweep the rate, and find where each engine stops meeting TTFT and TPOT for 95% of requests.
- **Profiles:** vLLM has the broadest model and hardware support; SGLang is strong on shared prefixes (RadixAttention) and structured output; TensorRT-LLM can have the highest peak on NVIDIA, but supports fewer models and only NVIDIA GPUs.
- **Trade-off:** a few percent of throughput is rarely worth slower model onboarding or a harder upgrade path.
- **Measure:** goodput per GPU-hour, start-up time, and quality parity on the same quantization.

**Number to remember:** goodput capacity = highest rate with ≥ 95% of requests in SLO

**Follow-up:** "A vendor says their engine does 2× the tokens per second. Do you trust it?" **Strong reply:** Ask which lengths, open or closed loop, which SLO, which quantization and which GPU. Tokens/s at unlimited latency isn't goodput. Re-run it on our trace.

**Red flag:** Picking from published benchmarks.

Learn: [Serving frameworks](../../lessons/mod-007-production-deployment/lecture-notes/01-serving-frameworks.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

## Round 4: Fleet at scale

### Prefix caching & routing

> **Interviewer:** "Our chats share a long system prompt and history. How do you avoid recomputing it across 20 replicas?"

**What they're testing:** Prefix caching inside the engine and cache-aware routing across replicas.

**In plain words:** Reheat the leftovers in the kitchen where they're stored, instead of sending the order to a random kitchen that has to cook from scratch.

**Short answer:** Reuse KV for shared prefixes, and route each request to the replica that already holds its prefix, within a load cap.

- **Prefix caching:** KV blocks are keyed by a hash of their tokens and everything before them (RadixAttention keeps a tree), so a shared system prompt or chat history is computed once.
- **Routing:** a round-robin load balancer sends each turn of a chat to a random replica, so every cache is cold. Route on the prefix (consistent hash or longest match), and fall back to the least-loaded replica when the preferred one is too busy.
- **Trade-off:** pure affinity creates hot spots; bound it by load.
- **Measure:** prefix hit rate per replica, prefill tokens per second, and TTFT p50.

**Number to remember:** a 78% hit rate skips most prefill; round-robin scatters it

**Follow-up:** "Prefix routing has overloaded one replica. Fix it." **Strong reply:** Bounded-load routing: prefer the replica holding the prefix unless its load is above about 1.25× the average, then fall back to the next best. Replicate very hot prefixes.

**Red flag:** Caching whole responses by prompt: chats almost never repeat exactly.

Learn: [Load balancing](../../lessons/mod-006-distributed-inference/lecture-notes/03-load-balancing.md) · Practice: [Distributed Build Lab](../../lessons/mod-006-distributed-inference/build-lab/p3-distributed-build-lab.md)

### MoE: TP vs PP vs EP

> **Interviewer:** "We're serving a large MoE like DeepSeek-V3. How do you parallelize it?"

**What they're testing:** TP vs PP vs EP, and the cost of all-to-all.

**In plain words:** Specialists in different offices: each token is mailed to its few specialists and the answers are mailed back.

**Short answer:** Experts go on different GPUs (EP) with all-to-all per MoE layer; attention uses TP or DP; PP only to span nodes.

- **TP:** shards every matrix and all-reduces each layer: fine inside an NVLink node. **PP** splits layers across GPUs: cheap links but pipeline bubbles. **EP** places whole experts on different GPUs and sends each token to its top-k experts with an all-to-all dispatch and combine.
- **Typical layout (DeepSeek-V3 style):** attention with DP or TP, experts with EP, and specialised all-to-all kernels (DeepEP).
- **Trade-off:** hot experts unbalance the GPUs; replicate them (EPLB). Keep EP inside the fastest interconnect domain you can.
- **Measure:** all-to-all time per layer, expert load imbalance, and tokens/s per GPU.

**Number to remember:** all-to-all bytes ∝ tokens × top-k × hidden, twice per MoE layer

**Follow-up:** "One expert gets 5× the traffic. What happens?" **Strong reply:** Its GPU becomes the straggler and the all-to-all waits for it, so the whole layer slows. Replicate hot experts (EPLB) and rebalance placement.

**Red flag:** Using TP for everything across nodes.

Learn: [Tensor & pipeline parallel](../../lessons/mod-006-distributed-inference/lecture-notes/01-tensor-pipeline-parallel.md) · Practice: [Distributed Build Lab](../../lessons/mod-006-distributed-inference/build-lab/p3-distributed-build-lab.md)

### Disaggregation

> **Interviewer:** "Should we disaggregate prefill and decode?"

**What they're testing:** Knowing why it helps, and when it isn't worth it.

**In plain words:** Separate the prep kitchen from the plating line, and carry the prepared dishes across (the KV transfer).

**Short answer:** Prefill is compute-bound and decode memory-bound: separate pools stop interference and can be sized for TTFT and TPOT separately.

- **Why:** on one GPU a prefill stalls every decode stream, and both phases must share one parallelism setup. DistServe, Splitwise and Mooncake run them in separate pools.
- **How:** after prefill, KV blocks move to a decode GPU over NVLink or RDMA (e.g. NIXL), ideally layer by layer while prefill continues.
- **Cost:** transfer bandwidth (2,000 tokens × 320 KB ≈ 640 MB for a 70B in FP16), more scheduling complexity, and two pools to size. It pays at large scale with strict SLOs, not for a few replicas.
- **Measure:** TTFT and TPOT goodput per GPU against a colocated baseline at the same cost.

**Number to remember:** 70B, 2K prompt ≈ 640 MB of FP16 KV to move per request

**Follow-up:** "When would you not do it?" **Strong reply:** Small fleets, short prompts or loose TTFT SLOs: chunked prefill on shared replicas gets most of the benefit without moving KV. Without a fast interconnect, the transfer cost dominates.

**Red flag:** "It's always better."

Learn: [Distributed source digest](../../lessons/mod-006-distributed-inference/source-digest.md) · Practice: [Distributed Build Lab](../../lessons/mod-006-distributed-inference/build-lab/p3-distributed-build-lab.md)

### Cold starts

> **Interviewer:** "Traffic doubles in minutes every morning, but a new GPU replica takes 11 minutes to start. What do you do?"

**What they're testing:** Leading signals, headroom and faster cold starts.

**In plain words:** Open extra checkout lanes before the rush, and keep a cashier on standby.

**Short answer:** Scale on a leading signal (queue depth), keep headroom and a warm spare, and make start-up fast.

- **Signal:** scale on queue depth or `num_requests_waiting`, not GPU util; add predictive scaling for the daily curve and scale down slowly.
- **Faster starts:** warm node pool, pre-pulled images, weights on local NVMe or in host memory (ServerlessLLM-style loading), and cached CUDA graphs or compiled engines.
- **Trade-off:** each warm spare costs money all day; ~10% headroom usually beats provisioning for peak.
- **Measure:** time from scale decision to first served request, and SLO misses during ramps.

**Number to remember:** cold start = node + 10 GB image + 70–140 GB weights + warmup: 11 min → ~2 min

**Follow-up:** "Which metric triggers scaling?" **Strong reply:** Queue depth (waiting requests), which leads; not GPU utilization, which saturates early and lags. Add schedule-based pre-scaling and scale down slowly.

**Red flag:** Scaling on CPU or GPU utilization.

Learn: [Replicas & autoscaling](../../lessons/mod-006-distributed-inference/lecture-notes/02-multi-replica-autoscaling.md) · Practice: [Final Project](../../projects/project-204-million-user-inference/arena.md)

### Multi-tenant fairness

> **Interviewer:** "One tenant runs a batch job, and every chat user's latency goes up. How do you design fairness?"

**What they're testing:** Limits, token-based fairness, priorities and admission control.

**In plain words:** A shared kitchen where each customer gets a turn weighted by how much food they order, not by how loudly they ask.

**Short answer:** Limits at the gateway, fair queuing on tokens, priorities, and early rejection when the SLO can't be met.

- **Limits:** per-tenant tokens-per-minute and concurrency caps at the gateway.
- **Fairness:** count service in tokens, not requests (Virtual Token Counter), so one tenant with long prompts can't take the batch. Interactive traffic gets priority over batch jobs.
- **Admission:** when the queue already implies a missed TTFT, reject early so admitted requests still meet the SLO; preempt low-priority work first.
- **Measure:** goodput and TTFT p99 per tenant under a noisy-neighbour test.

**Number to remember:** reject early with 429 + Retry-After rather than serve everyone late

**Follow-up:** "Why count tokens rather than requests?" **Strong reply:** A request can be 50 tokens or 50,000. Counting requests lets long-prompt tenants take most of the GPU time. A virtual token counter tracks weighted input and output tokens served.

**Red flag:** Only a global rate limit.

Learn: [Load balancing](../../lessons/mod-006-distributed-inference/lecture-notes/03-load-balancing.md) · Practice: [Project 203 Arena](../../projects/project-203-llm-serving-engine/arena.md)

## Round 5: Operations & cost

### Observability

> **Interviewer:** "What's on your LLM serving dashboard?"

**What they're testing:** Knowing LLM-specific metrics, not just generic request metrics.

**In plain words:** A car's dashboard: speedometer (TTFT, TPOT), fuel gauge (KV usage), traffic ahead (queue) and the bill (cost per token).

**Short answer:** Histograms for TTFT and TPOT, gauges for queue, KV and preemptions, counters for tokens, and goodput and $/1M tokens on top.

- **Latency:** TTFT and TPOT histograms (p50/p95/p99), labelled by model, replica and tenant.
- **Engine state:** requests waiting and running, KV usage %, preemptions, prefix-cache hit rate.
- **Business:** input and output tokens/s, goodput (% of requests in SLO), and cost per 1M output tokens.
- **Alerting:** on SLO burn rate, not on single spikes.

**Number to remember:** $/1M tokens = $/hour ÷ (tokens/s × 3,600) × 10⁶

**Follow-up:** "Average TTFT looks fine, but users complain. Which panel do you open?" **Strong reply:** Percentiles split by tenant and prompt length, and goodput %. Averages hide the tail.

**Red flag:** Only GPU utilization and requests per second.

Learn: [Observability & tail latency](../../lessons/mod-007-production-deployment/lecture-notes/05-observability-tail-latency.md) · Practice: [Production Build Lab](../../lessons/mod-007-production-deployment/build-lab/p3-production-build-lab.md)

### p99 = 10× p50

> **Interviewer:** "p99 latency is 10× p50. Diagnose it."

**What they're testing:** A systematic method for finding tail causes.

**In plain words:** Most cars move; a few are stuck at one intersection. Find which intersection.

**Short answer:** Split the latency (queue vs prefill vs decode), then slice by prompt length, replica and tenant.

- **Usual causes:** queueing near capacity, long prompts sharing a batch, preemption and recompute when KV is full, cold starts during scale-up, prefix-cache misses on one replica, a noisy tenant, or CPU and GC pauses.
- **Method:** break TTFT into queue time and prefill time, then group slow requests by prompt length, replica and tenant until one bucket explains the tail.
- **Fix the cause:** chunked prefill, more KV headroom, faster scale-up, cache-aware routing or tenant limits.
- **Measure:** p99 per bucket before and after; trace a few slow requests end to end.

**Number to remember:** past ~80% utilization, queueing makes the tail explode

**Follow-up:** "The slow requests are spread across every replica and tenant. Now what?" **Strong reply:** That points to a system-wide cause: queueing near capacity, or periodic events (autoscaler churn, long prefills, GC). Line up slow timestamps with long prompts and preemption counters.

**Red flag:** Adding replicas before finding the cause.

Learn: [Observability & tail latency](../../lessons/mod-007-production-deployment/lecture-notes/05-observability-tail-latency.md) · Practice: [Production Build Lab](../../lessons/mod-007-production-deployment/build-lab/p3-production-build-lab.md)

### Safe rollout

> **Interviewer:** "We're switching to FP8 next week. How do you roll it out safely?"

**What they're testing:** A staged rollout with quality gates, not just latency gates.

**In plain words:** Let a few diners taste the new recipe before changing the menu, and keep the old recipe ready.

**Short answer:** Offline eval gate → shadow traffic → small canary with automatic rollback → ramp, with the old version kept warm.

- **Gate:** task evals against the current version, with fixed thresholds.
- **Shadow:** mirror real traffic, compare outputs, latency and memory without serving them.
- **Canary:** 1–5% of traffic, judged on SLO metrics and quality signals (judge scores, thumbs-down); roll back automatically on a breach, then ramp.
- **Version everything:** model, quantization, engine version and config. Keep the old pool warm until the ramp is done.

**Number to remember:** rollback is a routing switch: seconds, not a redeploy

**Follow-up:** "Quality metrics are noisy at 2% canary traffic. How long do you wait?" **Strong reply:** Long enough to detect the regression you care about: work out the sample size, run a fixed eval set through both versions, and judge canary outputs offline. Never ramp on latency alone.

**Red flag:** Only latency SLOs as canary criteria.

Learn: [Deployment patterns](../../lessons/mod-007-production-deployment/lecture-notes/02-deployment-patterns.md) · Practice: [Production Build Lab](../../lessons/mod-007-production-deployment/build-lab/p3-production-build-lab.md)

### Cut cost 70%

> **Interviewer:** "Cut our cost per million tokens by 70% without hurting quality."

**What they're testing:** Knowing the levers, their order, and which need quality gates.

**In plain words:** Stop paying for empty tables, reuse prep work, and switch to cheaper ingredients only if diners can't tell.

**Short answer:** Multiply levers that remove different waste: autoscaling and prefix caching first, then FP8 and routing behind evals.

- **Free levers (same outputs):** autoscale to the daily curve (× 0.38 against provisioning for peak), prefix caching (× 0.74), spot GPUs for offline work.
- **Gated levers (outputs change):** FP8 weights and KV (× 0.63), routing easy requests to a small model (× 0.58). Each goes behind task evals and a canary.
- **Maths:** the levers multiply: 0.38 × 0.63 ≈ 0.24 is already −76%; add caching and routing for about −90%.
- **Measure:** $/1M output tokens and quality metrics side by side, per lever.

**Number to remember:** autoscale × 0.38 · FP8 × 0.63 → 0.24 = −76%

**Follow-up:** "Why do the savings multiply instead of add?" **Strong reply:** Cost per token is GPU-hours ÷ tokens. Autoscaling cuts GPU-hours for the same tokens; FP8 raises tokens per GPU-hour. Each removes a different fraction of waste, so the factors multiply.

**Red flag:** One big lever, or quantizing first without evals.

Learn: [Cost optimization](../../lessons/mod-007-production-deployment/lecture-notes/03-cost-optimization.md) · Practice: [Final Project](../../projects/project-204-million-user-inference/arena.md)

### 1M daily users

> **Interviewer:** "Design inference for a ChatGPT-style product with 1 million daily users."

**What they're testing:** Turning assumptions into load, GPUs and dollars, out loud.

**In plain words:** From headcount to tables to staff to the wage bill.

**Short answer:** 5M req/day → 173.6 peak req/s → 70B FP8 TP=2 at 3.1 req/s/replica → 124 GPUs at peak, ~47 on average, ≈ $2,800/day.

- **Load:** 1M users × 5 chats = 5M requests/day = 57.9 req/s on average, 173.6 at a 3× peak; with 400 output tokens that is ~69K output tokens/s at peak.
- **Replica:** a 70B in FP8 is 70 GB, so TP=2 on H100s leaves ~40 GB per GPU for FP8 KV. Per request: 0.133 s prefill + 400 × 20 ms ÷ 64 = 0.258 replica-seconds → 3.9 req/s, planned at 80% → 3.1.
- **Fleet:** 173.6 ÷ 3.1 = 56 replicas, +10% headroom = 62 replicas = 124 GPUs at peak. Autoscaled average ≈ 47 GPUs × 24 h × $2.50 ≈ $2,800/day, against $7,440 if you provision for peak.
- **Measure:** replace the estimate with goodput measured on your real trace before buying, and re-plan when traffic drifts ~20%.

**Number to remember:** 173.6 req/s · 56 replicas · 124 GPUs · $1.40 per 1M output tokens

**Follow-up:** "Your estimate says 124 GPUs. How confident are you?" **Strong reply:** Maybe ±30%: requests per user, lengths, the peak factor and per-replica throughput dominate. Replace the per-replica estimate with measured goodput on a real trace, keep headroom, and re-plan when assumptions drift.

**Red flag:** Skipping the assumptions, or sizing for the average.

Learn: [Capacity planning](../../lessons/mod-007-production-deployment/lecture-notes/06-capacity-planning.md) · Practice: [Final Project](../../projects/project-204-million-user-inference/arena.md)

Keep the [LLM Inference & GPU Performance cheat sheet](../cheat-sheets/llm-inference-perf-cheat-sheet.md) open for the numbers. Back to the [Phase 3 learning plan](../../phase-3-learning-plan.md).
