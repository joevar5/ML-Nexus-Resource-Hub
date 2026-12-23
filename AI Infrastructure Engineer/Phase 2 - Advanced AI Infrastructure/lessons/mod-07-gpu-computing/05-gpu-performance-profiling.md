# Lesson 05: GPU Performance Profiling and Optimization

## Learning Objectives

By the end of this lesson, you will be able to:

1. Check whether your GPU is busy, waiting, or badly used
2. Use the PyTorch Profiler to find the slowest part of a training step
3. Tune the DataLoader so the GPU never waits for data
4. Read a full CPU and GPU timeline with Nsight Systems
5. Find the batch size that gives the best speed

## Introduction

In lesson 04 you made the model fit. Now you make it fast. A slow training job is like a slow kitchen: before you buy a bigger oven, find out who is waiting for whom.

- **What it is:** measuring where the time goes, then fixing the biggest part.
- **Why it matters:** you pay for the GPU by the hour, also when it waits.
- **How it came about:** GPUs got faster much more quickly than disks and CPUs did. So today the GPU is often the one that waits.
- **What it can't do:** make a job faster than its slowest part. If the disk is the limit, a better GPU changes nothing.

**The one rule of this lesson:** measure, change one thing, measure again. Guessing takes longer.

**The big picture** (what we do in this lesson):

1. Check in a minute if there is a problem.
2. Use a profiler to see where the time goes.
3. Fix the most common cause: slow data loading.
4. Look deeper with a full timeline.
5. Choose the best batch size.

## Is the GPU Busy?

Start with a tool you already have. It takes one minute, and it tells you which part of this lesson you need.

<figure class="viz">
<svg viewBox="0 0 340 190" role="img" aria-hidden="true"><rect class="g" x="10" y="10" width="160" height="28" rx="14"/><text class="t" x="90" y="28" text-anchor="middle">GPU use &lt; 80%?</text><text class="s" x="182" y="28">check nvidia-smi -l 1</text><line class="gl" x1="90" y1="38" x2="90" y2="46"/><rect class="g" x="10" y="46" width="160" height="28" rx="14"/><text class="t" x="90" y="64" text-anchor="middle">Slow data loading?</text><text class="s" x="182" y="64">more workers, pin_memory</text><line class="gl" x1="90" y1="74" x2="90" y2="82"/><rect class="g" x="10" y="82" width="160" height="28" rx="14"/><text class="t" x="90" y="100" text-anchor="middle">Batch too small?</text><text class="s" x="182" y="100">raise it if memory allows</text><line class="gl" x1="90" y1="110" x2="90" y2="118"/><rect class="g" x="10" y="118" width="160" height="28" rx="14"/><text class="t" x="90" y="136" text-anchor="middle">Slow CPU prep?</text><text class="s" x="182" y="136">move to GPU or simplify</text><line class="gl" x1="90" y1="146" x2="90" y2="154"/><rect class="g" x="10" y="154" width="160" height="28" rx="14"/><text class="t" x="90" y="172" text-anchor="middle">Hidden syncs?</text><text class="s" x="182" y="172">drop .item() and .cpu()</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="10" width="160" height="28" rx="14"/><text class="ta" x="90" y="28" text-anchor="middle">GPU use &lt; 80%?</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="10" y="46" width="160" height="28" rx="14"/><text class="ta" x="90" y="64" text-anchor="middle">Slow data loading?</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="10" y="82" width="160" height="28" rx="14"/><text class="ta" x="90" y="100" text-anchor="middle">Batch too small?</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="10" y="118" width="160" height="28" rx="14"/><text class="ta" x="90" y="136" text-anchor="middle">Slow CPU prep?</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="10" y="154" width="160" height="28" rx="14"/><text class="ta" x="90" y="172" text-anchor="middle">Hidden syncs?</text></g></svg>
<figcaption>Check in this order and fix the first thing that applies.</figcaption>
</figure>

**The first check, step by step**

1. Start your training.
2. Run `nvidia-smi dmon -s um` in a second window. It prints a new line every second.
3. Look at the column `sm`, in percent. That is how often the GPU was working.
4. Always above 90%? Good. Go to the profiler to see *what* it is working on.
5. Jumping between 0 and 100? The GPU is waiting for something, most often for data.

**Three numbers that people mix up**

| Number | What it really says | What it does not say |
|---|---|---|
| GPU utilization (`sm`) | how often *any* work was running | whether the whole GPU was used |
| Memory utilization (`mem`) | how often memory was being read or written | how *full* the memory is |
| Memory used (`fb`) | how full the memory is, in MB | how fast it is |

So "memory utilization 90%" does **not** mean that you are close to running out. It means that the memory is busy.

**Worked example: what does waiting cost?**

1. Your GPU is busy 40% of the time. The run takes 10 hours at $2 per hour: $20.
2. Only 4 of those 10 hours are real work.
3. You fix the data loading, and now it is busy 90% of the time: 4 / 0.9 = 4.4 hours.
4. The same training now costs **$8.90**, on the same GPU.

**What you see, and where to go**

| What you see | Probably | Go to |
|---|---|---|
| Jumps between 0% and 100% | waiting for data | Optimizing Data Loading |
| Steady, but low | small batch, or the CPU is slow | the profiler, then the batch size |
| Steady and high, but still slow | the work itself is slow | the profiler, mixed precision |

**Why this matters to you**

- 100% utilization can still be slow. One tiny task that never stops also counts as 100%.
- A low number is good news: you can go faster without paying more.

## The PyTorch Profiler

A **profiler** records how long each operation takes on the CPU and the GPU. You fix the slowest part instead of guessing.

<figure class="viz">
<svg viewBox="0 0 340 152" role="img" aria-hidden="true"><text class="s" x="10" y="40">CPU</text><text class="s" x="10" y="86">GPU</text><rect class="g" x="44" y="24" width="110" height="24"/><text class="t" x="99" y="40" text-anchor="middle">load batch</text><rect class="g" x="194" y="24" width="136" height="24"/><text class="t" x="262" y="40" text-anchor="middle">load next batch</text><rect class="g" x="44" y="70" width="110" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="99" y="86" text-anchor="middle">idle</text><rect class="g" x="154" y="70" width="40" height="24"/><text class="t" x="174" y="86" text-anchor="middle">copy</text><rect class="g" x="194" y="70" width="136" height="24"/><text class="t" x="262" y="86" text-anchor="middle">compute</text><line class="gl" x1="44" y1="108" x2="330" y2="108"/><text class="s" x="330" y="122" text-anchor="end">time</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="44" y="24" width="110" height="24"/><text class="ta" x="99" y="40" text-anchor="middle">load batch</text><text class="ta" x="170" y="144" text-anchor="middle">1. CPU loads the batch</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="154" y="70" width="40" height="24"/><text class="ta" x="174" y="86" text-anchor="middle">copy</text><text class="ta" x="170" y="144" text-anchor="middle">2. Copy it to the GPU</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="194" y="70" width="136" height="24"/><text class="ta" x="262" y="86" text-anchor="middle">compute</text><text class="ta" x="170" y="144" text-anchor="middle">3. GPU computes</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="44" y="70" width="110" height="24" stroke-dasharray="4 3"/><text class="ta" x="99" y="86" text-anchor="middle">idle</text><text class="ta" x="170" y="144" text-anchor="middle">4. GPU idle: waiting for data</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="194" y="24" width="136" height="24"/><text class="ta" x="262" y="40" text-anchor="middle">load next batch</text><text class="ta" x="170" y="144" text-anchor="middle">5. Fix: load the next batch during compute</text></g></svg>
<figcaption>A trace is a timeline. Gaps on the GPU row are wasted time: here the GPU waits while the CPU loads data.</figcaption>
</figure>

- **What it is:** a recorder that times every operation (matrix multiply, copy, data loading) on the CPU and the GPU.
- **Why it matters:** GPU hours are expensive. A GPU that is busy 40% of the time wastes 60% of the bill, and the profiler shows where that time goes.
- **How it came about:** `torch.profiler` arrived in PyTorch 1.8.1 (2021), built with Microsoft, replacing `torch.autograd.profiler`. It reads GPU timings through NVIDIA's CUPTI library.
- **What it can't do:** it shows *where* time goes, not *why* one kernel is slow (use Nsight Compute for that), and it slows the run while recording.

**Which tool when**

| Tool | Answers | Overhead |
|---|---|---|
| `nvidia-smi` | Is the GPU busy? Memory used? | none |
| `torch.profiler` | Which PyTorch ops are slow | medium |
| Nsight Systems | Full CPU/GPU timeline, gaps, multi-GPU | low |
| Nsight Compute | Why one kernel is slow | high |

`nvidia-smi` "GPU-Util" is the share of time *any* kernel was running, not how much of the GPU it used. 100% can still be slow.

**Read the profiler table, step by step**

1. Sort by `cuda_time_total` (or `self_cuda_time_total` to leave out time spent in child ops). In newer PyTorch versions these are called `device_time_total` and `self_device_time_total`; the old names still work for sorting.
2. Look at the top 3-5 rows and their `# of Calls`.
3. Match the pattern:

| You see | Means | Try |
|---|---|---|
| `aten::copy_` | CPU-GPU copies | keep data on GPU, pinned memory |
| 1000s of tiny kernels | launch overhead | bigger batch, `torch.compile` |
| GPU gaps in trace | waiting for data | more workers (next part) |
| long sync waits | `.item()` makes the CPU wait | drop it in the loop |
| `matmul`, `conv` | compute-bound: good | mixed precision |

**Why this matters to you**

- Measure before you change anything. The slow part is often not where you expect.
- Profile a few steps, not the whole run. The trace files get large.
- Change one thing at a time, then profile again to confirm it helped.

### Using PyTorch Profiler

```python
from torch.profiler import (
    profile, ProfilerActivity)

acts = [ProfilerActivity.CPU,
        ProfilerActivity.CUDA]
with profile(activities=acts) as prof:
    for _ in range(10):
        ...  # one training step

print(prof.key_averages().table(
    sort_by="cuda_time_total",
    row_limit=10))
# open at ui.perfetto.dev
prof.export_chrome_trace("trace.json")
```

### Advanced Profiling

The schedule below, in plain words (the first batches are often slow, so they are skipped):

| Setting | Value | What the profiler does |
|---|---|---|
| `skip_first` | 5 | ignores the first 5 batches, once |
| `wait` | 1 | idle for 1 batch |
| `warmup` | 2 | starts recording but throws the data away |
| `active` | 3 | records 3 batches and keeps them |
| `repeat` | 2 | does wait, warmup, active two times |

```python
from torch.profiler import (
    profile, schedule,
    tensorboard_trace_handler)

sched = schedule(skip_first=5, wait=1,
                 warmup=2, active=3,
                 repeat=2)
handler = tensorboard_trace_handler('./log')
with profile(schedule=sched,
             on_trace_ready=handler,
             profile_memory=True) as prof:
    for data, target in loader:
        ...  # one training step
        prof.step()  # a step ended
# traces land in ./log as .json files
```

## Optimizing Data Loading

The GPU is only fast if it always has a batch ready. The **DataLoader** prepares batches on the CPU, and if it is slow the GPU sits idle.

<figure class="viz">
<svg viewBox="0 0 340 176" role="img" aria-hidden="true"><text class="s" x="10" y="14">num_workers=0</text><text class="s" x="10" y="38">CPU</text><text class="s" x="10" y="64">GPU</text><rect class="g" x="50" y="24" width="70" height="20"/><text class="t" x="85" y="38" text-anchor="middle">load 1</text><rect class="g" x="120" y="24" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="155" y="38" text-anchor="middle">idle</text><rect class="g" x="190" y="24" width="70" height="20"/><text class="t" x="225" y="38" text-anchor="middle">load 2</text><rect class="g" x="260" y="24" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="295" y="38" text-anchor="middle">idle</text><rect class="g" x="50" y="50" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="85" y="64" text-anchor="middle">idle</text><rect class="g" x="120" y="50" width="70" height="20"/><text class="t" x="155" y="64" text-anchor="middle">compute</text><rect class="g" x="190" y="50" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="225" y="64" text-anchor="middle">idle</text><rect class="g" x="260" y="50" width="70" height="20"/><text class="t" x="295" y="64" text-anchor="middle">compute</text><line class="gl" x1="10" y1="82" x2="330" y2="82"/><text class="s" x="10" y="96">num_workers=4</text><text class="s" x="10" y="116">CPU</text><text class="s" x="10" y="142">GPU</text><rect class="g" x="50" y="102" width="70" height="20"/><text class="t" x="85" y="116" text-anchor="middle">load 1</text><rect class="g" x="120" y="102" width="70" height="20"/><text class="t" x="155" y="116" text-anchor="middle">load 2</text><rect class="g" x="190" y="102" width="70" height="20"/><text class="t" x="225" y="116" text-anchor="middle">load 3</text><rect class="g" x="260" y="102" width="70" height="20"/><text class="t" x="295" y="116" text-anchor="middle">load 4</text><rect class="g" x="50" y="128" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="85" y="142" text-anchor="middle">idle</text><rect class="g" x="120" y="128" width="70" height="20"/><text class="t" x="155" y="142" text-anchor="middle">compute</text><rect class="g" x="190" y="128" width="70" height="20"/><text class="t" x="225" y="142" text-anchor="middle">compute</text><rect class="g" x="260" y="128" width="70" height="20"/><text class="t" x="295" y="142" text-anchor="middle">compute</text><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="50" y="24" width="70" height="20"/><text class="ta" x="85" y="38" text-anchor="middle">load 1</text><rect class="a" x="50" y="50" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="85" y="64" text-anchor="middle">idle</text><text class="ta" x="170" y="168" text-anchor="middle">1. One process loads; the GPU waits</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="120" y="50" width="70" height="20"/><text class="ta" x="155" y="64" text-anchor="middle">compute</text><rect class="a" x="120" y="24" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="155" y="38" text-anchor="middle">idle</text><text class="ta" x="170" y="168" text-anchor="middle">2. GPU computes; the CPU sits idle</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="190" y="50" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="225" y="64" text-anchor="middle">idle</text><rect class="a" x="260" y="24" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="295" y="38" text-anchor="middle">idle</text><text class="ta" x="170" y="168" text-anchor="middle">3. GPU waits again, every single step</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="120" y="102" width="70" height="20"/><text class="ta" x="155" y="116" text-anchor="middle">load 2</text><rect class="a" x="120" y="128" width="70" height="20"/><text class="ta" x="155" y="142" text-anchor="middle">compute</text><text class="ta" x="170" y="168" text-anchor="middle">4. Workers load ahead during compute</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="120" y="128" width="70" height="20"/><text class="ta" x="155" y="142" text-anchor="middle">compute</text><rect class="a" x="190" y="128" width="70" height="20"/><text class="ta" x="225" y="142" text-anchor="middle">compute</text><rect class="a" x="260" y="128" width="70" height="20"/><text class="ta" x="295" y="142" text-anchor="middle">compute</text><text class="ta" x="170" y="168" text-anchor="middle">5. GPU runs back to back</text></g></svg>
<figcaption>Top: one process, so the GPU waits every step. Bottom: workers load the next batch during compute, so the GPU never waits.</figcaption>
</figure>

- **What it is:** `DataLoader` reads, decodes and batches samples on the CPU, then hands each batch to the GPU.
- **Why it matters:** a GPU with no batch ready does nothing. Many slow jobs are input-bound, not compute-bound.
- **How it came about:** Python's GIL stops threads from decoding in parallel, so `DataLoader` uses separate worker processes. CUDA can only copy asynchronously from page-locked (pinned) RAM, hence `pin_memory`.
- **What it can't do:** fix slow storage or heavy per-sample work. Then preprocess offline, use a streaming format (WebDataset), or decode on the GPU (NVIDIA DALI).

**The four settings**

| Setting | What it does | Cost |
|---|---|---|
| `num_workers=4` | 4 processes load batches in parallel | CPU, RAM |
| `pin_memory=True` | pinned RAM: faster, async copy to GPU | RAM that can't swap |
| `prefetch_factor=2` | each worker keeps 2 batches ready | RAM per worker |
| `persistent_workers=True` | workers survive between epochs | RAM held |

With `num_workers=0` one process loads every batch while the GPU waits. With 4 workers the next batch is usually ready.

**Tune it, step by step**

1. Profile: gaps on the GPU row mean you are input-bound.
2. Set `num_workers=4`, `pin_memory=True`, and `non_blocking=True` on `.to()`.
3. Benchmark 0, 4 and 8 workers (code below); keep the fastest.
4. Still slow? Move decoding and augmentation offline or onto the GPU.

**Why this matters to you**

- If the GPU is idle between steps, fix data loading before touching the model.
- Start `num_workers` at 4, then measure. Gains flatten after about 4-8.
- `non_blocking=True` only helps when `pin_memory=True`.

### Pin Memory and Num Workers

```python
loader = DataLoader(
    dataset, batch_size=32, shuffle=True,
    num_workers=4,      # parallel loading
    pin_memory=True,    # faster copy to GPU
    prefetch_factor=2,  # batches ready per worker
    persistent_workers=True,  # keep alive
)
```

### Benchmark Data Loading

```python
def batches_per_sec(loader, n=100):
    t = time.time()
    for i, (x, y) in enumerate(loader):
        if i >= n: break
        x.to(device, non_blocking=True)
    torch.cuda.synchronize()  # wait for copies
    return n / (time.time() - t)

for w in [0, 4, 8]:
    loader = DataLoader(dataset, batch_size=32,
                        num_workers=w,
                        pin_memory=True)
    print(w, "workers:", batches_per_sec(loader))
```

## The Full Timeline: Nsight Systems

The PyTorch Profiler shows PyTorch's own work. **Nsight Systems** is NVIDIA's tool that records *everything* on one timeline: CPU threads, disk waits, copies and GPU work. Use it when the profiler shows a gap, but not the reason for it.

- **What it is:** a recorder for the whole program, started from the command line with `nsys`.
- **Why it matters:** the reason for a gap is often outside PyTorch, for example a CPU thread that waits for a file.
- **What it can't do:** explain why one single GPU kernel is slow. That is a job for **Nsight Compute** (`ncu`), which you will use in Phase 3.

**The core idea, step by step**

1. Give names to the parts of your step, so that you can find them on the timeline.
2. Record about 20 seconds from the middle of the training, not the slow start.
3. Open the file, and look at the GPU row.
4. Find a gap, and look straight up: what is the CPU doing at that moment?
5. That is the thing to fix.

### Name the Parts of Your Step

These names are called **NVTX ranges**. They cost almost nothing.

```python
from torch.cuda import nvtx

batches = iter(loader)
for step in range(steps):
    with nvtx.range("load"):
        x, y = next(batches)
        x, y = x.to(device), y.to(device)
    with nvtx.range("forward"):
        loss = criterion(model(x), y)
    with nvtx.range("backward"):
        loss.backward()
    with nvtx.range("update"):
        optimizer.step()
        optimizer.zero_grad()
```

Loading gets its own `next(...)` line. In a normal `for x, y in loader` the waiting happens in the `for` line itself, where you can't put a name around it.

### Record and Open It

```bash
nsys profile --trace=cuda,nvtx,osrt \
    --delay=60 --duration=20 \
    --output=train python train.py
```

| Part | Meaning |
|---|---|
| `--trace=cuda,nvtx,osrt` | record GPU work, your names, and waiting in the operating system |
| `--delay=60` | skip the first 60 seconds |
| `--duration=20` | then record for 20 seconds |
| `--output=train` | write `train.nsys-rep` |

Open the file in the Nsight Systems app on your own computer.

**How to read what you see**

| On the timeline | Means | Fix |
|---|---|---|
| A long "load" and an empty GPU row under it | slow data | more workers, simpler preparation |
| Many tiny GPU blocks with gaps | the CPU can't start work fast enough | bigger batch, `torch.compile` |
| Long copy blocks (`memcpy`) | too much moving between CPU and GPU | keep data on the GPU, pin memory |
| The GPU row is full | the GPU is the limit. Good! | mixed precision, then a faster GPU |

**Worked example**

One step takes 200 ms. On the timeline, "load" takes 80 ms, and the GPU is empty during that time.

1. The GPU works 120 of 200 ms: 60%.
2. With enough workers, loading happens *during* the GPU's work.
3. The step then takes about 120 ms. That is 200 / 120 = **1.7 times faster**.
4. Without the timeline you might have bought a faster GPU. If it halves the 120 ms, the step still takes 80 + 60 = 140 ms.

**Why this matters to you**

- Look for the *gaps*. The coloured blocks are the part that already works.
- The deeper tools and the roofline model come in Phase 3: [Nsight in detail](../../../Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/lessons/mod-003-performance-profiling/lecture-notes/01-nsys-nsight.md).

## Finding the Best Batch Size

A GPU has thousands of small cores. A small batch doesn't give all of them something to do. A bigger batch does, until all the cores are busy. After that, a bigger batch only uses more memory.

<figure class="viz">
<svg viewBox="0 0 340 166" role="img" aria-hidden="true"><text class="s" x="4" y="30">batch 16</text><text class="s" x="4" y="54">batch 32</text><text class="s" x="4" y="78">batch 64</text><text class="s" x="4" y="102">batch 128</text><text class="s" x="4" y="126">batch 256</text><rect class="g" x="62" y="17" width="68.0" height="18"/><text class="t" x="96.0" y="30.0" text-anchor="middle">400</text><rect class="g" x="62" y="41" width="129.2" height="18"/><text class="t" x="126.6" y="54.0" text-anchor="middle">760</text><rect class="g" x="62" y="65" width="221.0" height="18"/><text class="t" x="172.5" y="78.0" text-anchor="middle">1,300</text><rect class="g" x="62" y="89" width="241.4" height="18"/><text class="t" x="182.7" y="102.0" text-anchor="middle">1,420</text><rect class="g" x="62" y="113" width="250" height="18" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="187.0" y="126.0" text-anchor="middle">out of memory</text><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="62" y="17" width="68.0" height="18"/><text class="ta" x="96.0" y="30.0" text-anchor="middle">400</text><text class="ta" x="170" y="158" text-anchor="middle">1. Small batch: the GPU is half asleep</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="62" y="41" width="129.2" height="18"/><text class="ta" x="126.6" y="54.0" text-anchor="middle">760</text><text class="ta" x="170" y="158" text-anchor="middle">2. Double the batch: almost double the speed</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="62" y="65" width="221.0" height="18"/><text class="ta" x="172.5" y="78.0" text-anchor="middle">1,300</text><text class="ta" x="170" y="158" text-anchor="middle">3. Still worth it: 1.7 times faster</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="62" y="89" width="241.4" height="18"/><text class="ta" x="182.7" y="102.0" text-anchor="middle">1,420</text><text class="ta" x="170" y="158" text-anchor="middle">4. Only 9% more speed for twice the memory</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="62" y="113" width="250" height="18" stroke-dasharray="4 3"/><text class="ta" x="187.0" y="126.0" text-anchor="middle">out of memory</text><text class="ta" x="170" y="158" text-anchor="middle">5. And then it no longer fits</text></g></svg>
<figcaption>Images per second (example numbers, to show the pattern). The best batch here is 64.</figcaption>
</figure>

- **What it is:** trying a few batch sizes and measuring examples per second.
- **Why it matters:** it is often the easiest speed-up, and it takes ten minutes.
- **What it can't do:** promise the same training result. The batch size also changes *how* the model learns.

**The core idea, step by step** (follow the figure)

1. Batch 16: 400 images per second. Many cores have nothing to do.
2. Batch 32: 760. Almost double.
3. Batch 64: 1,300. Still much better.
4. Batch 128: 1,420. Only 9% more, for twice the memory.
5. Batch 256: out of memory.

Choose **64**. It is nearly as fast as 128, and leaves memory free for a longer text or a bigger image. This point, where the gains get small, is called the **knee**.

### Measure It

```python
import time

def examples_per_sec(step, size, n=20):
    # step(size) does one full training step
    # on `size` examples: forward to update
    for _ in range(3):  # warm-up
        step(size)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(n):
        step(size)
    torch.cuda.synchronize()
    return size * n / (time.time() - start)

for size in [16, 32, 64, 128, 256]:
    try:
        speed = examples_per_sec(step, size)
        print(size, f"{speed:.0f}/s")
    except torch.cuda.OutOfMemoryError:
        print(size, "out of memory")
        break
```

- Measure a **full training step**, not only the forward pass. Training needs much more memory.
- Three warm-up steps also create Adam's notes, so you see the real peak ([lesson 04](04-gpu-memory-management.md#which-step-ran-out)).

**When you change the batch size, check the training too**

1. A bigger batch means fewer updates per epoch.
2. A common starting rule: batch 2 times bigger, learning rate 2 times bigger, with a slow warm-up. With Adam, many people use a smaller increase.
3. Compare the validation loss after the same number of examples. Faster is no use if the model gets worse.

**Why this matters to you**

- Don't fill the memory just because it is there. Go to the knee and stop.
- You need a big batch for the training, but it doesn't fit? Use [accumulation](04-gpu-memory-management.md#gradient-accumulation). It doesn't make training faster, but it gives the same result as the big batch.

## Common Performance Issues

Most slow training comes from a short list of causes. A **synchronization** is a point where the CPU stops and waits for the GPU, such as `.item()` or `.cpu()`.

| Symptom | Likely cause | First fix |
|---|---|---|
| GPU use under 80% | slow data, small batch, or many waits | more workers, bigger batch, no `.item()` in the loop |
| Fast at first, then slower | the GPU gets hot and slows itself down | check temperature and clock with `nvidia-smi` |
| FP16 is not faster | sizes that are not a multiple of 8, or no Tensor Cores | [sizes that Tensor Cores like](03-pytorch-gpu-acceleration.md#sizes-that-tensor-cores-like) |
| The first steps are slow | warm-up | normal: don't measure them |

### Waiting for the GPU in Every Step

```python
# wrong: the CPU waits in every step
losses.append(loss.item())

# right: keep it on the GPU, read it once
losses.append(loss.detach())
mean = torch.stack(losses).mean().item()
```

`print(loss)` and `if loss > 5:` also make the CPU wait. Do such checks every 50 steps, not in every step.

### Two Quick Wins

```python
# faster FP32 maths on Ampere and newer
torch.set_float32_matmul_precision('high')

# join many small operations into bigger ones
model = torch.compile(model)
```

- The first steps after `torch.compile` are slow, because it is building the faster version. Skip them when you measure.
- It works best when the input always has the same shape. If shapes keep changing, it has to build again and again.

**Why this matters to you**

- Fix the first cause that applies, then measure again. The next problem is often a different one.

## Practical Exercises

### Exercise 1: Read the Symptoms

`nvidia-smi` shows 35% utilization, jumping between 0 and 100. The memory is 90% full. A colleague wants a GPU with more memory. Do you agree?

<details>
<summary>Answer</summary>

No. The jumping means that the GPU waits, most often for data. More memory doesn't change that. Raise `num_workers`, turn on `pin_memory`, and measure again. A full memory is not a problem if nothing crashes.
</details>

### Exercise 2: Profile and Fix

```python
# TODO: profile this loop, find the problems
for x, y in loader:  # num_workers=0
    x, y = x.to(device), y.to(device)
    loss = criterion(model(x), y)
    print(loss.item())
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

Profile it, change **one** thing, and profile it again. Write down examples per second after each change.

### Exercise 3: Find the Knee

Run the batch size test on your own model. Which batch size do you choose, and how much memory does it leave free?

## Summary

In this lesson, you learned:

1. **The first check**: is the GPU busy, or waiting?
2. **The PyTorch Profiler**: which operation takes the most time
3. **Data loading**: workers, pinned memory and prefetching
4. **Nsight Systems**: the full timeline, for gaps you can't explain
5. **Batch size**: go to the knee, not to the limit
6. **Common causes**: waits in the loop, and tiny operations

## Key Takeaways

- **Measure first**, then change one thing
- **Fix the waiting before you buy a faster GPU**
- **GPU utilization** says "busy", not "well used"
- **Memory utilization** is not how full the memory is

## Further Reading

- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [PyTorch Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/)
- [Monitoring GPUs in Production](../mod-04-kubernetes/02-gpu-scheduling.md) - The DCGM exporter and Grafana, in Module 04

## Next Steps

Next, **Distributed Data Parallel (DDP) Training**: one GPU now works well, so we add more of them.
