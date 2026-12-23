# Lesson 06: Distributed Data Parallel (DDP) Training

## Learning Objectives

By the end of this lesson, you will be able to:

1. Decide whether you need more GPUs, and for which reason
2. Explain how GPUs agree on one gradient with AllReduce
3. Write a complete DDP program and start it with `torchrun`
4. Share gradients less often with accumulation and `no_sync()`
5. Train on several computers, and save checkpoints safely
6. Measure how well your GPUs work together, and fix a job that hangs

## Introduction

Imagine you have a huge pile of exam papers to mark. One person would need weeks, so you ask a team: each person marks some papers, and now and then they stop and agree on the rules. Distributed training is the same idea, with GPUs as the team.

- **What it is:** many GPUs working together to train one model.
- **Why it matters:** big models are too large, or too slow to train, on one GPU.
- **How it came about:** early systems (Google, 2012) sent everything through central servers. Since about 2017 most GPUs talk directly to each other.
- **What it can't do:** fix slow code. If one GPU is slow because of bad data loading, eight GPUs will be slow too.

**Words you need first**

| Word | In plain English |
|---|---|
| **Weights** (or parameters) | the numbers inside the model that it learns |
| **Batch** | the group of examples used in one training step |
| **Gradient** | for each weight, which way to change it, and by how much |
| **Activations** | the results one layer passes to the next layer |
| **Optimizer** | the part that uses the gradients to change the weights |
| **Sync** | GPUs stop and share their results, so they all agree |

**One training step on one GPU**

1. Take a batch of examples.
2. Forward: the model makes a guess for each one.
3. Backward: work out the gradients, from how wrong the guesses were.
4. Update: change the weights a little.
5. Repeat, many thousands of times.

This whole lesson is about sharing those steps between several GPUs, each with a **full copy** of the model. If the model is too big for one GPU, you need [lesson 07](07-model-parallelism.md).

## Why Distributed Training?

One GPU can fail you in two ways: the model is too **big** to fit, or the training is too **slow**. More GPUs help with both. But a team also has to stop and talk, so 4 GPUs are never quite 4 times faster.

<figure class="viz">
<svg viewBox="0 0 340 188" role="img" aria-hidden="true"><text class="s" x="4" y="28">1 GPU</text><rect class="g" x="50" y="14" width="70" height="20"/><text class="t" x="85" y="28" text-anchor="middle">part 1</text><rect class="g" x="120" y="14" width="70" height="20"/><text class="t" x="155" y="28" text-anchor="middle">part 2</text><rect class="g" x="190" y="14" width="70" height="20"/><text class="t" x="225" y="28" text-anchor="middle">part 3</text><rect class="g" x="260" y="14" width="70" height="20"/><text class="t" x="295" y="28" text-anchor="middle">part 4</text><text class="s" x="4" y="61">4 GPUs</text><rect class="g" x="50" y="48" width="70" height="19"/><text class="t" x="85" y="61.5" text-anchor="middle">part 1</text><rect class="g" x="120" y="48" width="8.4" height="19"/><rect class="g" x="50" y="71" width="70" height="19"/><text class="t" x="85" y="84.5" text-anchor="middle">part 2</text><rect class="g" x="120" y="71" width="8.4" height="19"/><rect class="g" x="50" y="94" width="70" height="19"/><text class="t" x="85" y="107.5" text-anchor="middle">part 3</text><rect class="g" x="120" y="94" width="8.4" height="19"/><rect class="g" x="50" y="117" width="70" height="19"/><text class="t" x="85" y="130.5" text-anchor="middle">part 4</text><rect class="g" x="120" y="117" width="8.4" height="19"/><text class="s" x="136" y="96">thin block: sync, 3 s</text><line class="gl" x1="50" y1="144" x2="330" y2="144"/><text class="s" x="50" y="158">0 s</text><text class="s" x="128.4" y="158" text-anchor="middle">28 s</text><text class="s" x="330" y="158" text-anchor="end">100 s</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="50" y="14" width="70" height="20"/><text class="ta" x="85" y="28" text-anchor="middle">part 1</text><rect class="a" x="50" y="48" width="70" height="19"/><text class="ta" x="85" y="61.5" text-anchor="middle">part 1</text><rect class="a" x="50" y="71" width="70" height="19"/><text class="ta" x="85" y="84.5" text-anchor="middle">part 2</text><rect class="a" x="50" y="94" width="70" height="19"/><text class="ta" x="85" y="107.5" text-anchor="middle">part 3</text><rect class="a" x="50" y="117" width="70" height="19"/><text class="ta" x="85" y="130.5" text-anchor="middle">part 4</text><text class="ta" x="170" y="180" text-anchor="middle">1. 4 GPUs take all 4 parts at once</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="120" y="14" width="70" height="20"/><text class="ta" x="155" y="28" text-anchor="middle">part 2</text><rect class="a" x="120" y="48" width="8.4" height="19"/><rect class="a" x="120" y="71" width="8.4" height="19"/><rect class="a" x="120" y="94" width="8.4" height="19"/><rect class="a" x="120" y="117" width="8.4" height="19"/><text class="ta" x="170" y="180" text-anchor="middle">2. They average gradients: the sync cost</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="190" y="14" width="70" height="20"/><text class="ta" x="225" y="28" text-anchor="middle">part 3</text><line stroke="#f0a020" stroke-width="2.5" x1="128.4" y1="42" x2="128.4" y2="146"/><text class="ta" x="170" y="180" text-anchor="middle">3. The 4 GPUs are done at 28 s</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="260" y="14" width="70" height="20"/><text class="ta" x="295" y="28" text-anchor="middle">part 4</text><text class="ta" x="170" y="180" text-anchor="middle">4. The single GPU is still on part 4</text></g><g class="vs vs5 k" style="--T:8s;--d:6.4s"><line stroke="#f0a020" stroke-width="2.5" x1="128.4" y1="42" x2="128.4" y2="146"/><line stroke="#f0a020" stroke-width="2.5" x1="330" y1="10" x2="330" y2="146"/><text class="ta" x="170" y="180" text-anchor="middle">5. 100 s vs 28 s: 3.6x faster, not 4x</text></g></svg>
<figcaption>One epoch split over 4 GPUs. The sync really happens a little on every step; here it is drawn as one block.</figcaption>
</figure>

- **What it is:** sharing one training job between many GPUs.
- **Why it matters:** some models can't be trained at all on one GPU, and others would take months.
- **How it came about:** models grew about 270 times in five years (GPT-2 to Llama 3 405B). GPU memory grew only from 32 GB to 80 GB.
- **What it can't do:** make 4 GPUs exactly 4 times faster. Some time always goes on sharing results.

**The core idea, step by step** (follow the figure)

You have 100 seconds of work, cut into 4 equal parts.

1. With 4 GPUs, each one takes a part, and they all work at the same time. That takes 25 seconds.
2. Then they must share their results. Say that takes 3 seconds.
3. The 4 GPUs are done: 25 + 3 = 28 seconds.
4. One GPU alone does the parts one after another. It is still working on the last part.
5. It ends at 100 seconds. 100 / 28 = 3.6 times faster with 4 GPUs. Good, but not 4 times.

**Which problem do you have?**

| Problem | How you notice | What to do |
|---|---|---|
| **Too slow** | it runs, but takes days or weeks | share the **data**: this lesson |
| **Too big** | "out of memory", even with 1 example | split the **model**: [lesson 07](07-model-parallelism.md) |
| **Both** | too big and too slow | both lessons together |

**Worked example: Llama 3 405B**

This model has 405 billion weights. From lesson 04: training needs about 16 bytes of memory for each weight.

1. Memory needed: 405 billion x 16 bytes = 6,480 GB.
2. One big GPU has 80 GB.
3. 6,480 / 80 = **81 GPUs**, just to hold it.
4. Meta used up to **16,000** GPUs. The extra ones were for speed, not for memory.

**Why this matters to you**

- First ask: is my problem size or speed? The answer tells you what to split.
- If one bigger GPU solves it, use that. One GPU is always simpler than a team.

### The Scale Challenge

How much memory the weights alone need, at 2 bytes each. Training needs about 8 times more.

| Model | Number of weights | Memory |
|---|---|---|
| GPT-2 (2019) | 1.5B | 3 GB |
| GPT-3 (2020) | 175B | 350 GB |
| PaLM (2022) | 540B | 1,080 GB |
| Llama 3 405B (2024), 126 layers | 405B | 810 GB |

One A100 or H100 holds 80 GB, so every model here except GPT-2 needs several GPUs, even just to load it.

**Try it yourself:** open the [GPU memory calculator](04-gpu-memory-management.md#memory-calculator) in lesson 04.

1. Choose **Inference**, **405B** and **BF16**. The "Weights" line shows 810 GB, the same as this table.
2. Now choose **Full training**, and see how much the memory grows.
3. Turn on **Gradient checkpointing** (it saves memory by redoing some work).
4. Move the **GPUs** slider until it says "Fits".

### Training Time Reduction

A real test from 2017 (Goyal et al.): training ResNet-50, a model that recognises pictures.

| GPUs | Total batch size | Training time |
|---|---|---|
| 8 (Tesla P100) | 256 | 29 hours |
| 256 | 8,192 | 1 hour |

They used 32 times more GPUs, and it was 29 times faster. 29 / 32 = 91%, so only about 10% was lost.

### Data Parallelism in Four Lines

This lesson is about the first row: the model fits on one GPU, and you want to go faster. The plan is called **data parallelism**.

1. Every GPU has a full copy of the model.
2. Each GPU gets its own part of the batch, and works out its own gradients.
3. The GPUs average their gradients.
4. Every GPU makes the same change to its weights, so all copies stay the same.

It is like a team marking exam papers: everyone has the full marking guide, and each person marks different papers. PyTorch's tool for it is **DDP**, short for DistributedDataParallel.

## Collective Communication

After each step, the GPUs must share their gradients and agree on the average. An action that the whole group does together is called a **collective**. The most important one is **AllReduce**: add up everyone's numbers, and give everyone the answer.

<figure class="viz">
<svg viewBox="0 0 340 178" role="img" aria-hidden="true"><text class="s" x="93" y="15" text-anchor="middle">chunk 1</text><text class="s" x="183" y="15" text-anchor="middle">chunk 2</text><text class="s" x="273" y="15" text-anchor="middle">chunk 3</text><text class="s" x="10" y="42">GPU 0</text><text class="s" x="10" y="92">GPU 1</text><text class="s" x="10" y="142">GPU 2</text><rect class="g" x="62" y="24" width="62" height="28"/><text class="t" x="93" y="42" text-anchor="middle">1</text><rect class="g" x="152" y="24" width="62" height="28"/><text class="t" x="183" y="42" text-anchor="middle">2</text><rect class="g" x="242" y="24" width="62" height="28"/><text class="t" x="273" y="42" text-anchor="middle">3</text><rect class="g" x="62" y="74" width="62" height="28"/><text class="t" x="93" y="92" text-anchor="middle">4</text><rect class="g" x="152" y="74" width="62" height="28"/><text class="t" x="183" y="92" text-anchor="middle">5</text><rect class="g" x="242" y="74" width="62" height="28"/><text class="t" x="273" y="92" text-anchor="middle">6</text><rect class="g" x="62" y="124" width="62" height="28"/><text class="t" x="93" y="142" text-anchor="middle">7</text><rect class="g" x="152" y="124" width="62" height="28"/><text class="t" x="183" y="142" text-anchor="middle">8</text><rect class="g" x="242" y="124" width="62" height="28"/><text class="t" x="273" y="142" text-anchor="middle">9</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="242" y="24" width="62" height="28"/><text class="ta" x="273" y="42" text-anchor="middle">12</text><rect class="a" x="62" y="74" width="62" height="28"/><text class="ta" x="93" y="92" text-anchor="middle">5</text><rect class="a" x="152" y="124" width="62" height="28"/><text class="ta" x="183" y="142" text-anchor="middle">13</text><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M93 54V68"/><path fill="#f0a020" d="M89 66h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M183 104V118"/><path fill="#f0a020" d="M179 116h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M305 138H316V38H311"/><path fill="#f0a020" d="M312 34v8l-7 -4z"/><text class="ta" x="170" y="170" text-anchor="middle">1. Send one chunk on; the receiver adds it</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="152" y="24" width="62" height="28"/><text class="ta" x="183" y="42" text-anchor="middle">15</text><rect class="g" x="242" y="24" width="62" height="28"/><text class="t" x="273" y="42" text-anchor="middle">12</text><rect class="g" x="62" y="74" width="62" height="28"/><text class="t" x="93" y="92" text-anchor="middle">5</text><rect class="a" x="242" y="74" width="62" height="28"/><text class="ta" x="273" y="92" text-anchor="middle">18</text><rect class="a" x="62" y="124" width="62" height="28"/><text class="ta" x="93" y="142" text-anchor="middle">12</text><rect class="g" x="152" y="124" width="62" height="28"/><text class="t" x="183" y="142" text-anchor="middle">13</text><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M273 54V68"/><path fill="#f0a020" d="M269 66h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M93 104V118"/><path fill="#f0a020" d="M89 116h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M215 138H226V38H221"/><path fill="#f0a020" d="M222 34v8l-7 -4z"/><text class="ta" x="170" y="170" text-anchor="middle">2. Again: each GPU now has one full sum</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="62" y="24" width="62" height="28"/><text class="ta" x="93" y="42" text-anchor="middle">12</text><rect class="g" x="152" y="24" width="62" height="28"/><text class="t" x="183" y="42" text-anchor="middle">15</text><rect class="g" x="242" y="24" width="62" height="28"/><text class="t" x="273" y="42" text-anchor="middle">12</text><rect class="g" x="62" y="74" width="62" height="28"/><text class="t" x="93" y="92" text-anchor="middle">5</text><rect class="a" x="152" y="74" width="62" height="28"/><text class="ta" x="183" y="92" text-anchor="middle">15</text><rect class="g" x="242" y="74" width="62" height="28"/><text class="t" x="273" y="92" text-anchor="middle">18</text><rect class="g" x="62" y="124" width="62" height="28"/><text class="t" x="93" y="142" text-anchor="middle">12</text><rect class="g" x="152" y="124" width="62" height="28"/><text class="t" x="183" y="142" text-anchor="middle">13</text><rect class="a" x="242" y="124" width="62" height="28"/><text class="ta" x="273" y="142" text-anchor="middle">18</text><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M183 54V68"/><path fill="#f0a020" d="M179 66h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M273 104V118"/><path fill="#f0a020" d="M269 116h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M125 138H136V38H131"/><path fill="#f0a020" d="M132 34v8l-7 -4z"/><text class="ta" x="170" y="170" text-anchor="middle">3. Pass the full sums on; receiver copies</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="g" x="62" y="24" width="62" height="28"/><text class="t" x="93" y="42" text-anchor="middle">12</text><rect class="g" x="152" y="24" width="62" height="28"/><text class="t" x="183" y="42" text-anchor="middle">15</text><rect class="a" x="242" y="24" width="62" height="28"/><text class="ta" x="273" y="42" text-anchor="middle">18</text><rect class="a" x="62" y="74" width="62" height="28"/><text class="ta" x="93" y="92" text-anchor="middle">12</text><rect class="g" x="152" y="74" width="62" height="28"/><text class="t" x="183" y="92" text-anchor="middle">15</text><rect class="g" x="242" y="74" width="62" height="28"/><text class="t" x="273" y="92" text-anchor="middle">18</text><rect class="g" x="62" y="124" width="62" height="28"/><text class="t" x="93" y="142" text-anchor="middle">12</text><rect class="a" x="152" y="124" width="62" height="28"/><text class="ta" x="183" y="142" text-anchor="middle">15</text><rect class="g" x="242" y="124" width="62" height="28"/><text class="t" x="273" y="142" text-anchor="middle">18</text><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M93 54V68"/><path fill="#f0a020" d="M89 66h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M183 104V118"/><path fill="#f0a020" d="M179 116h8l-4 7z"/><path fill="none" stroke="#f0a020" stroke-width="1.8" d="M305 138H316V38H311"/><path fill="#f0a020" d="M312 34v8l-7 -4z"/><text class="ta" x="170" y="170" text-anchor="middle">4. Once more: everyone has every sum</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="62" y="24" width="62" height="28"/><text class="ta" x="93" y="42" text-anchor="middle">4</text><rect class="a" x="152" y="24" width="62" height="28"/><text class="ta" x="183" y="42" text-anchor="middle">5</text><rect class="a" x="242" y="24" width="62" height="28"/><text class="ta" x="273" y="42" text-anchor="middle">6</text><rect class="a" x="62" y="74" width="62" height="28"/><text class="ta" x="93" y="92" text-anchor="middle">4</text><rect class="a" x="152" y="74" width="62" height="28"/><text class="ta" x="183" y="92" text-anchor="middle">5</text><rect class="a" x="242" y="74" width="62" height="28"/><text class="ta" x="273" y="92" text-anchor="middle">6</text><rect class="a" x="62" y="124" width="62" height="28"/><text class="ta" x="93" y="142" text-anchor="middle">4</text><rect class="a" x="152" y="124" width="62" height="28"/><text class="ta" x="183" y="142" text-anchor="middle">5</text><rect class="a" x="242" y="124" width="62" height="28"/><text class="ta" x="273" y="142" text-anchor="middle">6</text><text class="ta" x="170" y="170" text-anchor="middle">5. Divide by 3: the average, on every GPU</text></g></svg>
<figcaption>Ring AllReduce on 3 GPUs: 2(N-1) = 4 steps. Each GPU only ever talks to its neighbours in the ring.</figcaption>
</figure>

- **What it is:** a group action. Every GPU joins in, and every GPU must call it.
- **Why it matters:** it happens on every training step, so if it is slow, all your training is slow.
- **How it came about:** a 2009 paper showed that passing data round in a ring sends as little as possible. Baidu used it for deep learning in 2017.
- **What it can't do:** finish if someone is missing. If one GPU doesn't join, all the others wait.

**The core idea, step by step** (follow the figure)

Think of 3 people round a table. Each passes a note only to the next person. Each GPU's numbers are cut into 3 chunks.

1. Everyone passes one chunk on. The next GPU **adds** it to its own.
2. Do it again. Now each GPU has the final total for one chunk.
3. Everyone passes on the chunk that is finished. The next GPU **copies** it.
4. Do it again. Now everyone has all the totals.
5. Divide by 3 to get the average.

Nobody is the boss who has to collect everything, so nobody becomes a traffic jam.

**The group actions**

| Name | What it does | Example use |
|---|---|---|
| **AllReduce** | add everyone's numbers, give all the answer | average the gradients |
| **Broadcast** | one GPU sends a copy to all | start with the same weights |
| **AllGather** | everyone gets everyone's piece | put a split model back together |
| **Reduce** | add everyone's numbers, only one gets the answer | print a total |
| **Scatter / Gather** | one hands out pieces / one collects them | share out work, collect results |

**Worked example: how long does one sync take?**

A model with 1 billion weights, on 8 GPUs.

1. The gradients: 1 billion x 4 bytes = 4 GB.
2. In a ring, each GPU sends a bit less than double that: **7 GB**. (The exact rule: 2 x 7/8 x 4 GB.)
3. Time = data / speed of the connection:

| Connection | Speed, one way | Time |
|---|---|---|
| NVLink (NVIDIA's fast GPU-to-GPU link, A100) | 300 GB/s | 23 ms |
| PCIe Gen4 (the normal slot in a computer) | 32 GB/s | 219 ms |

Same work, but about 9 times slower on the slower connection. NVIDIA's pages show double these speeds (600 and 64 GB/s; an H100 has 900), because they count both directions.

**Why this matters to you**

- The connection between GPUs matters as much as the GPUs themselves.
- One slow connection slows the whole ring.
- More GPUs hardly change how much each one sends: 7 GB with 8 GPUs, 7.9 GB with 64.

### AllReduce

Three GPUs start with different numbers. They add them up, then divide by 3. Now all have the same average:

| GPU | Before | After the average |
|---|---|---|
| 0 | [1, 2, 3] | [4, 5, 6] |
| 1 | [4, 5, 6] | [4, 5, 6] |
| 2 | [7, 8, 9] | [4, 5, 6] |

```python
# every rank runs this
dist.all_reduce(grad, op=dist.ReduceOp.SUM)
grad /= dist.get_world_size()
```

### Ring AllReduce

This is how AllReduce is done in the figure above. With N GPUs, cut the numbers into N chunks. Then:

1. **Add round (N - 1 steps):** pass a chunk on, and the next GPU adds it. At the end, each GPU has one finished total. The official name is *reduce-scatter*.
2. **Copy round (N - 1 steps):** pass the finished totals on. At the end, everyone has all of them. The official name is *all-gather*.

| | Formula | 3 GPUs |
|---|---|---|
| Steps | 2(N - 1) | 4 |
| Sent per GPU, share of the data | 2(N - 1) / N | 4/3 |

More GPUs means more steps, and each step has a small delay. For small messages that adds up, so NVIDIA's library (NCCL) also has other methods, and picks one for you.

### Other Collective Operations

```python
# 2 ranks: rank 0 has [1, 2], rank 1 has [3, 4]
rank = dist.get_rank()
data = [[1, 2], [3, 4]]
t = torch.tensor(data[rank])

# Broadcast: both get [1, 2]
x = t.clone()
dist.broadcast(x, src=0)

# Reduce: rank 0 gets [4, 6]
# (do not use x on the other ranks)
x = t.clone()
dist.reduce(x, dst=0, op=dist.ReduceOp.SUM)

# AllGather: both get [1, 2] and [3, 4]
parts = [torch.zeros_like(t) for _ in data]
dist.all_gather(parts, t)

# Scatter: rank 0 gets [1, 2], rank 1 [3, 4]
x = torch.zeros_like(t)
dist.scatter(x, parts if rank == 0 else None)

# Gather: rank 0 gets [1, 2] and [3, 4]
dist.gather(t, parts if rank == 0 else None)
```

## PyTorch Distributed Basics

PyTorch starts one copy of your program for each GPU. All copies run the same code, and each copy gets a number, called its **rank**, so it knows which part of the data is its own.

<figure class="viz">
<svg viewBox="0 0 340 196" role="img" aria-hidden="true"><text class="s" x="10" y="37">shuffled</text><text class="s" x="80" y="14" text-anchor="middle">0</text><text class="s" x="113" y="14" text-anchor="middle">1</text><text class="s" x="146" y="14" text-anchor="middle">2</text><text class="s" x="179" y="14" text-anchor="middle">3</text><text class="s" x="212" y="14" text-anchor="middle">4</text><text class="s" x="245" y="14" text-anchor="middle">5</text><text class="s" x="278" y="14" text-anchor="middle">6</text><text class="s" x="311" y="14" text-anchor="middle">7</text><text class="s" x="10" y="14">position</text><rect class="g" x="66" y="22" width="28" height="22"/><text class="t" x="80" y="37" text-anchor="middle">4</text><rect class="g" x="99" y="22" width="28" height="22"/><text class="t" x="113" y="37" text-anchor="middle">0</text><rect class="g" x="132" y="22" width="28" height="22"/><text class="t" x="146" y="37" text-anchor="middle">7</text><rect class="g" x="165" y="22" width="28" height="22"/><text class="t" x="179" y="37" text-anchor="middle">3</text><rect class="g" x="198" y="22" width="28" height="22"/><text class="t" x="212" y="37" text-anchor="middle">2</text><rect class="g" x="231" y="22" width="28" height="22"/><text class="t" x="245" y="37" text-anchor="middle">5</text><rect class="g" x="264" y="22" width="28" height="22"/><text class="t" x="278" y="37" text-anchor="middle">1</text><rect class="g" x="297" y="22" width="28" height="22"/><text class="t" x="311" y="37" text-anchor="middle">6</text><text class="s" x="10" y="81">rank 0</text><text class="s" x="10" y="107">rank 1</text><text class="s" x="10" y="133">rank 2</text><text class="s" x="10" y="159">rank 3</text><line class="gl" x1="80" y1="44" x2="80" y2="66"/><line class="gl" x1="113" y1="44" x2="113" y2="92"/><line class="gl" x1="146" y1="44" x2="146" y2="118"/><line class="gl" x1="179" y1="44" x2="179" y2="144"/><line class="gl" x1="212" y1="44" x2="212" y2="66"/><line class="gl" x1="245" y1="44" x2="245" y2="92"/><line class="gl" x1="278" y1="44" x2="278" y2="118"/><line class="gl" x1="311" y1="44" x2="311" y2="144"/><rect class="g" x="66" y="66" width="28" height="22"/><text class="t" x="80" y="81" text-anchor="middle">4</text><rect class="g" x="198" y="66" width="28" height="22"/><text class="t" x="212" y="81" text-anchor="middle">2</text><rect class="g" x="99" y="92" width="28" height="22"/><text class="t" x="113" y="107" text-anchor="middle">0</text><rect class="g" x="231" y="92" width="28" height="22"/><text class="t" x="245" y="107" text-anchor="middle">5</text><rect class="g" x="132" y="118" width="28" height="22"/><text class="t" x="146" y="133" text-anchor="middle">7</text><rect class="g" x="264" y="118" width="28" height="22"/><text class="t" x="278" y="133" text-anchor="middle">1</text><rect class="g" x="165" y="144" width="28" height="22"/><text class="t" x="179" y="159" text-anchor="middle">3</text><rect class="g" x="297" y="144" width="28" height="22"/><text class="t" x="311" y="159" text-anchor="middle">6</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="66" y="22" width="28" height="22"/><text class="ta" x="80" y="37" text-anchor="middle">4</text><rect class="a" x="99" y="22" width="28" height="22"/><text class="ta" x="113" y="37" text-anchor="middle">0</text><rect class="a" x="132" y="22" width="28" height="22"/><text class="ta" x="146" y="37" text-anchor="middle">7</text><rect class="a" x="165" y="22" width="28" height="22"/><text class="ta" x="179" y="37" text-anchor="middle">3</text><rect class="a" x="198" y="22" width="28" height="22"/><text class="ta" x="212" y="37" text-anchor="middle">2</text><rect class="a" x="231" y="22" width="28" height="22"/><text class="ta" x="245" y="37" text-anchor="middle">5</text><rect class="a" x="264" y="22" width="28" height="22"/><text class="ta" x="278" y="37" text-anchor="middle">1</text><rect class="a" x="297" y="22" width="28" height="22"/><text class="ta" x="311" y="37" text-anchor="middle">6</text><text class="ta" x="170" y="188" text-anchor="middle">1. Same seed: all ranks get this order</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="66" y="22" width="28" height="22"/><text class="ta" x="80" y="37" text-anchor="middle">4</text><line stroke="#f0a020" stroke-width="2.5" x1="80" y1="45" x2="80" y2="65"/><rect class="a" x="198" y="22" width="28" height="22"/><text class="ta" x="212" y="37" text-anchor="middle">2</text><line stroke="#f0a020" stroke-width="2.5" x1="212" y1="45" x2="212" y2="65"/><rect class="a" x="66" y="66" width="28" height="22"/><text class="ta" x="80" y="81" text-anchor="middle">4</text><rect class="a" x="198" y="66" width="28" height="22"/><text class="ta" x="212" y="81" text-anchor="middle">2</text><text class="ta" x="170" y="188" text-anchor="middle">2. Rank 0 takes positions 0 and 4</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="99" y="22" width="28" height="22"/><text class="ta" x="113" y="37" text-anchor="middle">0</text><line stroke="#f0a020" stroke-width="2.5" x1="113" y1="45" x2="113" y2="91"/><rect class="a" x="231" y="22" width="28" height="22"/><text class="ta" x="245" y="37" text-anchor="middle">5</text><line stroke="#f0a020" stroke-width="2.5" x1="245" y1="45" x2="245" y2="91"/><rect class="a" x="99" y="92" width="28" height="22"/><text class="ta" x="113" y="107" text-anchor="middle">0</text><rect class="a" x="231" y="92" width="28" height="22"/><text class="ta" x="245" y="107" text-anchor="middle">5</text><text class="ta" x="170" y="188" text-anchor="middle">3. Rank 1 takes positions 1 and 5</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="132" y="22" width="28" height="22"/><text class="ta" x="146" y="37" text-anchor="middle">7</text><line stroke="#f0a020" stroke-width="2.5" x1="146" y1="45" x2="146" y2="117"/><rect class="a" x="264" y="22" width="28" height="22"/><text class="ta" x="278" y="37" text-anchor="middle">1</text><line stroke="#f0a020" stroke-width="2.5" x1="278" y1="45" x2="278" y2="117"/><rect class="a" x="132" y="118" width="28" height="22"/><text class="ta" x="146" y="133" text-anchor="middle">7</text><rect class="a" x="264" y="118" width="28" height="22"/><text class="ta" x="278" y="133" text-anchor="middle">1</text><text class="ta" x="170" y="188" text-anchor="middle">4. Rank 2 takes positions 2 and 6</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="165" y="22" width="28" height="22"/><text class="ta" x="179" y="37" text-anchor="middle">3</text><line stroke="#f0a020" stroke-width="2.5" x1="179" y1="45" x2="179" y2="143"/><rect class="a" x="297" y="22" width="28" height="22"/><text class="ta" x="311" y="37" text-anchor="middle">6</text><line stroke="#f0a020" stroke-width="2.5" x1="311" y1="45" x2="311" y2="143"/><rect class="a" x="165" y="144" width="28" height="22"/><text class="ta" x="179" y="159" text-anchor="middle">3</text><rect class="a" x="297" y="144" width="28" height="22"/><text class="ta" x="311" y="159" text-anchor="middle">6</text><text class="ta" x="170" y="188" text-anchor="middle">5. Rank 3 takes positions 3 and 7: no overlap</text></g></svg>
<figcaption>DistributedSampler dealing 8 samples to 4 ranks (its real output for seed 0, epoch 0).</figcaption>
</figure>

- **What it is:** `torch.distributed`, the part of PyTorch that connects the copies.
- **Why it matters:** all multi-GPU training in PyTorch is built on it.
- **How it came about:** the ideas and names (rank, broadcast) come from supercomputers in the 1990s.
- **What it can't do:** share out your data by itself. You need a **sampler** for that.

**The core idea, step by step** (follow the figure)

It works like dealing cards. There are 8 examples and 4 GPUs.

1. All GPUs shuffle the list in the same way, so they all see the same order.
2. Rank 0 takes positions 0 and 4.
3. Rank 1 takes positions 1 and 5.
4. Rank 2 takes positions 2 and 6.
5. Rank 3 takes positions 3 and 7. Everything is used, and nothing is used twice.

**The words**

| Word | Meaning | With 2 computers, 4 GPUs each |
|---|---|---|
| **World size** | how many copies in total | 8 |
| **Rank** | the number of this copy | 0 to 7 |
| **Local rank** | its number on its own computer | 0 to 3 |
| **Backend** | the tool that moves the data | `nccl` for GPUs, `gloo` for CPUs |
| **Master address** | where they all meet at the start | `10.0.0.1:29500` |

**Worked example: 10,000 examples, 8 GPUs, batch size 32**

1. Each GPU gets 10,000 / 8 = 1,250 examples.
2. Each GPU does 1,250 / 32 = 39.06, so 40 steps.
3. One GPU alone would need 313 steps.
4. In each step, 8 x 32 = **256** examples are used in total.

**What your code must do**

1. Start one copy per GPU.
2. Connect them with `init_process_group`.
3. Give each copy its own GPU.
4. Load data with a `DistributedSampler`.
5. Call `set_epoch` at the start of every epoch (one pass over all the data), to get a new shuffle.
6. Close the group at the end.

**Why this matters to you**

- The batch size you write is for *one* GPU. The real batch is bigger: multiply by the number of GPUs.
- If you forget `set_epoch`, the order is the same every time, and no error tells you.

### Distributed Data Loading

```python
from torch.utils.data import DataLoader
from torch.utils.data.distributed import (
    DistributedSampler)

def get_loader(dataset, batch_size):
    # rank and world size come from the group
    sampler = DistributedSampler(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size,
        sampler=sampler,  # instead of shuffle
        num_workers=4, pin_memory=True)
    return loader, sampler
```

```python
loader, sampler = get_loader(dataset, 32)
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # new shuffle
    for batch in loader:
        ...  # one training step
```

What if the examples can't be shared equally? The sampler repeats a few, so every GPU gets the same number. With `drop_last=True` it leaves some out instead.

**`num_workers` is for each GPU.** With 8 GPUs, `num_workers=8` starts 64 programs. And one slow loader makes *all* GPUs wait, because they share gradients at the same moment. Lesson 05 explains [how to tune data loading](05-gpu-performance-profiling.md#optimizing-data-loading).

## One DDP Step by Hand

Before the full program, here is one training step with numbers so small that you can check them yourself: one weight, two GPUs and two examples.

<figure class="viz">
<svg viewBox="0 0 340 186" role="img" aria-hidden="true"><text class="s" x="133" y="13" text-anchor="middle">rank 0</text><text class="s" x="265" y="13" text-anchor="middle">rank 1</text><text class="s" x="10" y="35">weight</text><text class="s" x="10" y="64">sample</text><text class="s" x="10" y="93">gradient</text><text class="s" x="10" y="122">AllReduce</text><text class="s" x="10" y="151">new w</text><line class="gl" x1="133" y1="42" x2="133" y2="49"/><line class="gl" x1="265" y1="42" x2="265" y2="49"/><line class="gl" x1="133" y1="71" x2="133" y2="78"/><line class="gl" x1="265" y1="71" x2="265" y2="78"/><line class="gl" x1="133" y1="100" x2="133" y2="107"/><line class="gl" x1="265" y1="100" x2="265" y2="107"/><line class="gl" x1="133" y1="129" x2="133" y2="136"/><line class="gl" x1="265" y1="129" x2="265" y2="136"/><rect class="g" x="72" y="20" width="122" height="22"/><text class="t" x="133" y="35" text-anchor="middle">w = 1</text><rect class="g" x="204" y="20" width="122" height="22"/><text class="t" x="265" y="35" text-anchor="middle">w = 1</text><rect class="g" x="72" y="49" width="122" height="22"/><text class="t" x="133" y="64" text-anchor="middle">x = 1, y = 3</text><rect class="g" x="204" y="49" width="122" height="22"/><text class="t" x="265" y="64" text-anchor="middle">x = 2, y = 6</text><rect class="g" x="72" y="78" width="122" height="22"/><text class="t" x="133" y="93" text-anchor="middle">-4</text><rect class="g" x="204" y="78" width="122" height="22"/><text class="t" x="265" y="93" text-anchor="middle">-16</text><rect class="g" x="72" y="107" width="254" height="22"/><text class="t" x="199" y="122" text-anchor="middle">average: (-4 - 16) / 2 = -10</text><rect class="g" x="72" y="136" width="122" height="22"/><text class="t" x="133" y="151" text-anchor="middle">w = 2</text><rect class="g" x="204" y="136" width="122" height="22"/><text class="t" x="265" y="151" text-anchor="middle">w = 2</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="72" y="20" width="122" height="22"/><text class="ta" x="133" y="35" text-anchor="middle">w = 1</text><rect class="a" x="204" y="20" width="122" height="22"/><text class="ta" x="265" y="35" text-anchor="middle">w = 1</text><text class="ta" x="170" y="178" text-anchor="middle">1. DDP copies rank 0's weights to all</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="72" y="49" width="122" height="22"/><text class="ta" x="133" y="64" text-anchor="middle">x = 1, y = 3</text><rect class="a" x="204" y="49" width="122" height="22"/><text class="ta" x="265" y="64" text-anchor="middle">x = 2, y = 6</text><text class="ta" x="170" y="178" text-anchor="middle">2. Each rank loads its own sample</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="72" y="78" width="122" height="22"/><text class="ta" x="133" y="93" text-anchor="middle">-4</text><rect class="a" x="204" y="78" width="122" height="22"/><text class="ta" x="265" y="93" text-anchor="middle">-16</text><text class="ta" x="170" y="178" text-anchor="middle">3. Backward: two different gradients</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="72" y="107" width="254" height="22"/><text class="ta" x="199" y="122" text-anchor="middle">average: (-4 - 16) / 2 = -10</text><text class="ta" x="170" y="178" text-anchor="middle">4. AllReduce: both now hold the average</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="72" y="136" width="122" height="22"/><text class="ta" x="133" y="151" text-anchor="middle">w = 2</text><rect class="a" x="204" y="136" width="122" height="22"/><text class="ta" x="265" y="151" text-anchor="middle">w = 2</text><text class="ta" x="170" y="178" text-anchor="middle">5. Same step on both: 1 + 0.1 x 10 = 2</text></g></svg>
<figcaption>One DDP step for the model y = w x with squared error and learning rate 0.1. Both copies end up identical.</figcaption>
</figure>

- **What it is:** a normal training loop with four extra lines.
- **Why it matters:** you can use the same shape for a tiny model or a huge one.
- **How it came about:** DDP does the averaging inside `backward()`, so your loop hardly changes.
- **What it can't do:** train a model that is too big for one GPU. Every GPU holds a full copy.

**The core idea, step by step** (follow the figure)

The model has one weight, `w`. Its guess is w times x. The right answer is w = 3, and we start at w = 1.

1. Both GPUs start with the same weight: w = 1.
2. Each GPU gets a different example.
3. Each GPU works out its own gradient: -4 and -16.
4. They average: (-4 - 16) / 2 = **-10**.
5. Both make the same change: w = 1 + 0.1 x 10 = **2**. Closer to 3, and still the same on both.

**Worked example: where do -4 and -16 come from?**

The error is (w x X - Y) squared, so the gradient is 2 x X x (guess - Y).

| GPU | Guess, right answer | Gradient |
|---|---|---|
| 0, with X = 1 | 1, should be 3 | 2 x 1 x (1 - 3) = -4 |
| 1, with X = 2 | 2, should be 6 | 2 x 2 x (2 - 6) = -16 |

One GPU with both examples would get the same average, -10. So two GPUs give the same answer as one, but share the work.

**The four extra lines**

| Line | What it does | If you forget it |
|---|---|---|
| `init_process_group` | connects the copies | you get an error |
| `DistributedSampler` | gives each GPU its own data | all GPUs learn from the same data |
| `DDP(model)` | averages the gradients | the copies become different models |
| `set_epoch` | new shuffle every epoch | same order every time |

**Why this matters to you**

- "Do all ranks have the same weights?" is a quick test for any DDP job. If the answer is no, something is broken.

## A Complete DDP Program

Now one complete program that you can copy, run and change. You write **one** file, and a tool called `torchrun` starts it once for each GPU. The program also runs on a laptop without a GPU.

<figure class="viz">
<svg viewBox="0 0 340 142" role="img" aria-hidden="true"><text class="s" x="4" y="24">rank 0</text><text class="s" x="4" y="52">rank 1</text><text class="s" x="4" y="80">rank 2</text><text class="s" x="4" y="108">rank 3</text><rect class="g" x="58" y="8" width="53" height="24"/><text class="t" x="84.5" y="24" text-anchor="middle">start</text><rect class="g" x="113" y="8" width="53" height="24"/><text class="t" x="139.5" y="24" text-anchor="middle">join</text><rect class="g" x="168" y="8" width="53" height="24"/><text class="t" x="194.5" y="24" text-anchor="middle">train</text><rect class="g" x="223" y="8" width="53" height="24"/><text class="t" x="249.5" y="24" text-anchor="middle">save</text><rect class="g" x="278" y="8" width="53" height="24"/><text class="t" x="304.5" y="24" text-anchor="middle">close</text><rect class="g" x="58" y="36" width="53" height="24"/><text class="t" x="84.5" y="52" text-anchor="middle">start</text><rect class="g" x="113" y="36" width="53" height="24"/><text class="t" x="139.5" y="52" text-anchor="middle">join</text><rect class="g" x="168" y="36" width="53" height="24"/><text class="t" x="194.5" y="52" text-anchor="middle">train</text><rect class="g" x="223" y="36" width="53" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="249.5" y="52" text-anchor="middle">wait</text><rect class="g" x="278" y="36" width="53" height="24"/><text class="t" x="304.5" y="52" text-anchor="middle">close</text><rect class="g" x="58" y="64" width="53" height="24"/><text class="t" x="84.5" y="80" text-anchor="middle">start</text><rect class="g" x="113" y="64" width="53" height="24"/><text class="t" x="139.5" y="80" text-anchor="middle">join</text><rect class="g" x="168" y="64" width="53" height="24"/><text class="t" x="194.5" y="80" text-anchor="middle">train</text><rect class="g" x="223" y="64" width="53" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="249.5" y="80" text-anchor="middle">wait</text><rect class="g" x="278" y="64" width="53" height="24"/><text class="t" x="304.5" y="80" text-anchor="middle">close</text><rect class="g" x="58" y="92" width="53" height="24"/><text class="t" x="84.5" y="108" text-anchor="middle">start</text><rect class="g" x="113" y="92" width="53" height="24"/><text class="t" x="139.5" y="108" text-anchor="middle">join</text><rect class="g" x="168" y="92" width="53" height="24"/><text class="t" x="194.5" y="108" text-anchor="middle">train</text><rect class="g" x="223" y="92" width="53" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="249.5" y="108" text-anchor="middle">wait</text><rect class="g" x="278" y="92" width="53" height="24"/><text class="t" x="304.5" y="108" text-anchor="middle">close</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="8" width="53" height="24"/><text class="ta" x="84.5" y="24" text-anchor="middle">start</text><rect class="a" x="58" y="36" width="53" height="24"/><text class="ta" x="84.5" y="52" text-anchor="middle">start</text><rect class="a" x="58" y="64" width="53" height="24"/><text class="ta" x="84.5" y="80" text-anchor="middle">start</text><rect class="a" x="58" y="92" width="53" height="24"/><text class="ta" x="84.5" y="108" text-anchor="middle">start</text><text class="ta" x="170" y="134" text-anchor="middle">1. torchrun starts 4 copies of train.py</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="113" y="8" width="53" height="24"/><text class="ta" x="139.5" y="24" text-anchor="middle">join</text><rect class="a" x="113" y="36" width="53" height="24"/><text class="ta" x="139.5" y="52" text-anchor="middle">join</text><rect class="a" x="113" y="64" width="53" height="24"/><text class="ta" x="139.5" y="80" text-anchor="middle">join</text><rect class="a" x="113" y="92" width="53" height="24"/><text class="ta" x="139.5" y="108" text-anchor="middle">join</text><text class="ta" x="170" y="134" text-anchor="middle">2. The copies find each other</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="168" y="8" width="53" height="24"/><text class="ta" x="194.5" y="24" text-anchor="middle">train</text><rect class="a" x="168" y="36" width="53" height="24"/><text class="ta" x="194.5" y="52" text-anchor="middle">train</text><rect class="a" x="168" y="64" width="53" height="24"/><text class="ta" x="194.5" y="80" text-anchor="middle">train</text><rect class="a" x="168" y="92" width="53" height="24"/><text class="ta" x="194.5" y="108" text-anchor="middle">train</text><text class="ta" x="170" y="134" text-anchor="middle">3. Each one trains on its own data</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="223" y="8" width="53" height="24"/><text class="ta" x="249.5" y="24" text-anchor="middle">save</text><rect class="a" x="223" y="36" width="53" height="24" stroke-dasharray="4 3"/><text class="ta" x="249.5" y="52" text-anchor="middle">wait</text><rect class="a" x="223" y="64" width="53" height="24" stroke-dasharray="4 3"/><text class="ta" x="249.5" y="80" text-anchor="middle">wait</text><rect class="a" x="223" y="92" width="53" height="24" stroke-dasharray="4 3"/><text class="ta" x="249.5" y="108" text-anchor="middle">wait</text><text class="ta" x="170" y="134" text-anchor="middle">4. Rank 0 saves; the others wait</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="278" y="8" width="53" height="24"/><text class="ta" x="304.5" y="24" text-anchor="middle">close</text><rect class="a" x="278" y="36" width="53" height="24"/><text class="ta" x="304.5" y="52" text-anchor="middle">close</text><rect class="a" x="278" y="64" width="53" height="24"/><text class="ta" x="304.5" y="80" text-anchor="middle">close</text><rect class="a" x="278" y="92" width="53" height="24"/><text class="ta" x="304.5" y="108" text-anchor="middle">close</text><text class="ta" x="170" y="134" text-anchor="middle">5. All leave the group and stop</text></g></svg>
<figcaption>The life of one training job on 4 GPUs. Every row runs the same file.</figcaption>
</figure>

- **What it is:** a full training program, plus the command that starts it.
- **Why it matters:** most of your multi-GPU programs will have this same shape.
- **How it came about:** people used to start each copy by hand, with its own number. `torchrun` now does that for you.
- **What it can't do:** choose good settings. Batch size and learning rate are still up to you.

**The core idea, step by step** (follow the figure)

1. You run `torchrun` once. It starts one copy of your program per GPU, and tells each copy its number.
2. The copies find each other and form a group.
3. Each copy trains on its own part of the data. After every batch, they average the gradients.
4. Rank 0 saves the model. The others wait.
5. All copies leave the group and stop.

**Worked example: what does one epoch look like?**

The program below has 10,000 examples and a batch size of 32. With 4 GPUs:

1. Each GPU gets 10,000 / 4 = 2,500 examples.
2. 2,500 / 32 = 78.1, so each GPU does **79** steps.
3. In one step, the team uses 4 x 32 = **128** examples.
4. One GPU alone would need 313 steps.

**Run it**

1. Save the program as `train.py`.
2. No GPU? Start 2 copies on your CPU: `torchrun --standalone --nproc_per_node=2 train.py`
3. On a Mac, and nothing happens? Add `--local-addr=127.0.0.1` before `train.py`. Some Macs can't find their own address.
4. With 4 GPUs, use `--nproc_per_node=4`.
5. The loss should go down. Only rank 0 prints, so you see each line once.

**Why this matters to you**

- Test with 2 copies on your laptop first. Most mistakes show up there, for free.
- Never write a rank number in your code. Read it from `torchrun`.

### Single-File DDP Setup

```python
import argparse
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import (
    DistributedDataParallel as DDP)
from torch.utils.data import (
    DataLoader, TensorDataset)
from torch.utils.data.distributed import (
    DistributedSampler)

def setup():
    gpu = torch.cuda.is_available()
    dist.init_process_group(
        'nccl' if gpu else 'gloo')
    if not gpu:
        return 'cpu'
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return f'cuda:{local_rank}'

def make_data():
    # same seed, so every rank has the same data
    g = torch.Generator().manual_seed(0)
    x = torch.randn(10000, 20, generator=g)
    y = x[:, :10].argmax(dim=1)  # to learn
    return TensorDataset(x, y)

def main(args):
    device = setup()
    rank = dist.get_rank()
    model = nn.Sequential(
        nn.Linear(20, 64), nn.ReLU(),
        nn.Linear(64, 10)).to(device)
    model = DDP(model)

    data = make_data()
    sampler = DistributedSampler(data)
    loader = DataLoader(
        data, batch_size=args.batch_size,
        sampler=sampler)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        total = torch.zeros(1, device=device)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        # average the loss over all GPUs
        dist.all_reduce(total)
        n = len(loader) * dist.get_world_size()
        if rank == 0:
            avg = total.item() / n
            print(f"epoch {epoch}: {avg:.3f}")

    if rank == 0:
        torch.save(model.module.state_dict(),
                   'model.pt')
    dist.barrier()  # wait for the save
    dist.destroy_process_group()

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int,
                   default=5)
    p.add_argument('--batch-size', type=int,
                   default=32)
    main(p.parse_args())
```

### Launch Scripts

**One computer with 4 GPUs:**

```bash
torchrun --standalone --nproc_per_node=4 \
    train.py --epochs 10 --batch-size 32
```

| Part | Meaning |
|---|---|
| `--standalone` | everything runs on this one computer |
| `--nproc_per_node=4` | start 4 copies, one per GPU |
| after `train.py` | settings for your own program |

In old projects you may see `python -m torch.distributed.launch`. PyTorch plans to remove it. Use `torchrun` instead.

### Old Code: DataParallel

In old projects you may find `model = nn.DataParallel(model)`. The name is almost the same, but it is a different tool. One GPU is the boss: it hands out the data, collects all the answers and updates the weights, while the others wait.

| | DataParallel (DP) | DDP |
|---|---|---|
| Programs running | one, for all GPUs | one per GPU |
| Extra work for GPU 0 | yes, a lot | no |
| More than one computer | no | yes |
| Use it? | no | **yes** |

Is GPU 0 full while the others are half empty? Look for `nn.DataParallel` in the code, and change it to DDP. PyTorch recommends DDP even on one computer.

## When DDP Shares Gradients

Sharing gradients takes time, so when should you do it? PyTorch's tool for this is **DDP** (DistributedDataParallel). By default it shares after every batch, and it hides most of the waiting by sending early.

<figure class="viz">
<svg viewBox="0 0 340 156" role="img" aria-hidden="true"><text class="s" x="10" y="33">backward</text><text class="s" x="10" y="65">AllReduce</text><text class="s" x="10" y="97">optimizer</text><rect class="g" x="68" y="18" width="42" height="22"/><text class="t" x="89" y="33" text-anchor="middle">L4</text><rect class="g" x="110" y="18" width="42" height="22"/><text class="t" x="131" y="33" text-anchor="middle">L3</text><rect class="g" x="152" y="18" width="42" height="22"/><text class="t" x="173" y="33" text-anchor="middle">L2</text><rect class="g" x="194" y="18" width="42" height="22"/><text class="t" x="215" y="33" text-anchor="middle">L1</text><rect class="g" x="152" y="50" width="58" height="22"/><text class="t" x="181" y="65" text-anchor="middle">bucket 1</text><rect class="g" x="236" y="50" width="58" height="22"/><text class="t" x="265" y="65" text-anchor="middle">bucket 2</text><rect class="g" x="294" y="82" width="36" height="22"/><text class="t" x="312" y="97" text-anchor="middle">step</text><line class="gl" x1="68" y1="114" x2="330" y2="114"/><text class="s" x="330" y="128" text-anchor="end">time</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="68" y="18" width="42" height="22"/><text class="ta" x="89" y="33" text-anchor="middle">L4</text><rect class="a" x="110" y="18" width="42" height="22"/><text class="ta" x="131" y="33" text-anchor="middle">L3</text><text class="ta" x="170" y="148" text-anchor="middle">1. Backward starts at the last layer</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="152" y="50" width="58" height="22"/><text class="ta" x="181" y="65" text-anchor="middle">bucket 1</text><text class="ta" x="170" y="148" text-anchor="middle">2. Bucket 1 is full: send it at once</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="152" y="18" width="42" height="22"/><text class="ta" x="173" y="33" text-anchor="middle">L2</text><rect class="a" x="194" y="18" width="42" height="22"/><text class="ta" x="215" y="33" text-anchor="middle">L1</text><rect class="a" x="152" y="50" width="58" height="22"/><text class="ta" x="181" y="65" text-anchor="middle">bucket 1</text><text class="ta" x="170" y="148" text-anchor="middle">3. Backward carries on during the send</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="236" y="50" width="58" height="22"/><text class="ta" x="265" y="65" text-anchor="middle">bucket 2</text><text class="ta" x="170" y="148" text-anchor="middle">4. Only bucket 2 is left to wait for</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="294" y="82" width="36" height="22"/><text class="ta" x="312" y="97" text-anchor="middle">step</text><text class="ta" x="170" y="148" text-anchor="middle">5. Gradients averaged: optimizer step</text></g></svg>
<figcaption>DDP groups gradients into buckets and sends each one while backward is still running, which hides most of the wait.</figcaption>
</figure>

- **What it is:** the rules for *when* GPUs share their gradients.
- **Why it matters:** on a slow connection, sharing can take longer than the real work.
- **How it came about:** the PyTorch team described these tricks in a 2020 paper about DDP.
- **What it can't do:** make the gradients smaller. You only choose when, and how often, to send them.

**The core idea, step by step** (follow the figure)

The backward step works from the last layer (L4) to the first (L1). DDP doesn't wait until the end. It packs gradients into boxes called **buckets**, and sends each box when it is full.

1. L4 and L3 are done. That fills bucket 1.
2. Send bucket 1 right away.
3. Meanwhile, keep working on L2 and L1.
4. Send bucket 2. This is the only real waiting.
5. All gradients are averaged. Change the weights.

**The three ways**

| Way | When it shares | Use it when |
|---|---|---|
| **Normal DDP** | after every batch | your batch fits in memory |
| **Accumulation** | after every small batch | you want a bigger batch than fits |
| **Accumulation + `no_sync`** | once, at the end | the same, but with less sending |

**Accumulation** means: do several small batches, add up their gradients, and only then change the weights. It acts like one big batch.

**Worked example: 4 small batches, 8 GPUs, 1 billion weights**

One sync sends 7 GB per GPU (from the AllReduce example).

1. Without `no_sync`: 4 syncs x 7 GB = 28 GB.
2. With `no_sync`: 1 sync x 7 GB = **7 GB**.
3. The result is the same, with a quarter of the sending.
4. With 32 examples per small batch, this acts like a batch of 32 x 4 x 8 = 1,024.

**What to do**

1. Start with normal DDP.
2. Out of memory? Use smaller batches with accumulation, and divide the loss by the number of small batches.
3. Put every small batch except the last inside `no_sync()`.

**Why this matters to you**

- Accumulation alone still shares every time. Add `no_sync` to save the sending.
- Put the forward step inside `no_sync()` too. If you don't, DDP shares anyway and doesn't warn you.

### Standard DDP (Default)

```python
loss = criterion(ddp_model(x), y)
loss.backward()   # AllReduce happens in here
optimizer.step()  # uses averaged gradients
optimizer.zero_grad()
```

### Gradient Accumulation

```python
accum = 4  # micro-batches per optimizer step

for i, (x, y) in enumerate(loader):
    loss = criterion(ddp_model(x), y) / accum
    loss.backward()  # still syncs every time
    if (i + 1) % accum == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### No Sync Context

```python
from contextlib import nullcontext

for i, (x, y) in enumerate(loader):
    last = (i + 1) % accum == 0
    ctx = (nullcontext() if last
           else ddp_model.no_sync())
    with ctx:  # forward must be inside too
        out = ddp_model(x)
        loss = criterion(out, y) / accum
        loss.backward()  # syncs only on last
    if last:
        optimizer.step()
        optimizer.zero_grad()
```

### Gradient Clipping in DDP

Sometimes a gradient is suddenly huge, and one bad step ruins the model. **Clipping** sets a limit: if all the gradients together are too big, make them all smaller.

```python
from torch.nn.utils import clip_grad_norm_

loss.backward()  # gradients are averaged now
clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

Clip after `backward()` and before `step()`. At that point all GPUs have the same gradients, so they all clip by the same amount and stay equal.

### Mixed Precision with DDP

Nothing changes: put `torch.autocast` around the forward pass and the loss, as in [lesson 03](03-pytorch-gpu-acceleration.md#mixed-precision-training). The weights stay 32-bit, so the gradients that DDP sends don't get smaller. If you use FP16 and clip, call `scaler.unscale_(optimizer)` before you clip.

### Why Everyone Waits

DDP is **synchronous**: nobody goes on until all gradients are averaged. So the slowest GPU sets the speed. There is also an **asynchronous** way, where nobody waits. But then a slow GPU sends gradients for weights that have already changed, and the model learns worse. That is why almost nobody uses it today.

**Worked example:** seven GPUs need 100 ms per step, and one needs 150 ms. Each uses 32 examples.

1. All wait for the slow one: 8 x 32 / 0.150 s = 1,707 examples per second.
2. You replace the slow GPU: 8 x 32 / 0.100 s = **2,560** per second.

So find the slow GPU and fix it. The debugging part below shows how.

## Training on Several Computers

One computer usually has at most 8 GPUs. Need more? Join several computers into one team. Each computer is called a **node**, and this is **multi-node** training. Your program stays the same. The start command and the speed of the network change.

<figure class="viz">
<svg viewBox="0 0 340 150" role="img" aria-hidden="true"><text class="s" x="84" y="14" text-anchor="middle">computer A</text><text class="s" x="256" y="14" text-anchor="middle">computer B</text><rect class="g" x="12" y="24" width="34" height="24"/><text class="t" x="29.0" y="40.0" text-anchor="middle">0</text><rect class="g" x="49" y="24" width="34" height="24"/><text class="t" x="66.0" y="40.0" text-anchor="middle">1</text><rect class="g" x="86" y="24" width="34" height="24"/><text class="t" x="103.0" y="40.0" text-anchor="middle">2</text><rect class="g" x="123" y="24" width="34" height="24"/><text class="t" x="140.0" y="40.0" text-anchor="middle">3</text><rect class="g" x="184" y="24" width="34" height="24"/><text class="t" x="201.0" y="40.0" text-anchor="middle">4</text><rect class="g" x="221" y="24" width="34" height="24"/><text class="t" x="238.0" y="40.0" text-anchor="middle">5</text><rect class="g" x="258" y="24" width="34" height="24"/><text class="t" x="275.0" y="40.0" text-anchor="middle">6</text><rect class="g" x="295" y="24" width="34" height="24"/><text class="t" x="312.0" y="40.0" text-anchor="middle">7</text><rect class="g" x="12" y="62" width="145" height="20"/><text class="s" x="84.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><rect class="g" x="184" y="62" width="145" height="20"/><text class="s" x="256.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><rect class="g" x="84" y="100" width="172" height="20"/><text class="s" x="170.0" y="114.0" text-anchor="middle">network: 50 GB/s</text><line class="gl" x1="84" y1="82" x2="110" y2="100"/><line class="gl" x1="256" y1="82" x2="230" y2="100"/><g class="vs vs5" style="--T:8s;--d:0.0s"><text class="ta" x="170" y="142" text-anchor="middle">1. Start torchrun once on each computer</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="12" y="62" width="145" height="20"/><text class="ta" x="84.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><rect class="a" x="184" y="62" width="145" height="20"/><text class="ta" x="256.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><rect class="a" x="84" y="100" width="172" height="20"/><text class="ta" x="170.0" y="114.0" text-anchor="middle">network: 50 GB/s</text><line stroke="#f0a020" stroke-width="2.5" x1="84" y1="82" x2="110" y2="100"/><line stroke="#f0a020" stroke-width="2.5" x1="256" y1="82" x2="230" y2="100"/><text class="ta" x="170" y="142" text-anchor="middle">2. They meet at one master address</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="12" y="24" width="34" height="24"/><text class="ta" x="29.0" y="40.0" text-anchor="middle">0</text><rect class="a" x="49" y="24" width="34" height="24"/><text class="ta" x="66.0" y="40.0" text-anchor="middle">1</text><rect class="a" x="86" y="24" width="34" height="24"/><text class="ta" x="103.0" y="40.0" text-anchor="middle">2</text><rect class="a" x="123" y="24" width="34" height="24"/><text class="ta" x="140.0" y="40.0" text-anchor="middle">3</text><rect class="a" x="184" y="24" width="34" height="24"/><text class="ta" x="201.0" y="40.0" text-anchor="middle">4</text><rect class="a" x="221" y="24" width="34" height="24"/><text class="ta" x="238.0" y="40.0" text-anchor="middle">5</text><rect class="a" x="258" y="24" width="34" height="24"/><text class="ta" x="275.0" y="40.0" text-anchor="middle">6</text><rect class="a" x="295" y="24" width="34" height="24"/><text class="ta" x="312.0" y="40.0" text-anchor="middle">7</text><text class="ta" x="170" y="142" text-anchor="middle">3. 8 copies get the ranks 0 to 7</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="12" y="62" width="145" height="20"/><text class="ta" x="84.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><rect class="a" x="184" y="62" width="145" height="20"/><text class="ta" x="256.5" y="76.0" text-anchor="middle">NVLink: 300 GB/s</text><text class="ta" x="170" y="142" text-anchor="middle">4. Inside a computer, sharing is fast</text></g><g class="vs vs5 k" style="--T:8s;--d:6.4s"><rect class="a" x="84" y="100" width="172" height="20"/><text class="ta" x="170.0" y="114.0" text-anchor="middle">network: 50 GB/s</text><line stroke="#f0a020" stroke-width="2.5" x1="84" y1="82" x2="110" y2="100"/><line stroke="#f0a020" stroke-width="2.5" x1="256" y1="82" x2="230" y2="100"/><text class="ta" x="170" y="142" text-anchor="middle">5. Between computers, it is 6 times slower</text></g></svg>
<figcaption>Two computers with 4 GPUs each: one team of 8.</figcaption>
</figure>

- **What it is:** one DDP job that runs on several computers at once.
- **Why it matters:** it is the only way past 8 or so GPUs.
- **How it came about:** clusters of computers did this for science long before AI. `torchrun` brought it to PyTorch in one command.
- **What it can't do:** hide a slow network. If the computers are badly connected, a second one can even make you slower.

**The core idea, step by step** (follow the figure)

1. You run the same `torchrun` command on both computers.
2. Both connect to the same address: the **master address**. It is simply the meeting point.
3. Every copy gets a rank. Computer A has 0 to 3, computer B has 4 to 7.
4. Inside one computer, the GPUs share over NVLink. That is fast.
5. Between computers, they use the network. That is slower, so it decides your speed.

**Two numbers that people mix up**

| Number | Computer A | Computer B | Use it for |
|---|---|---|---|
| **Rank** | 0, 1, 2, 3 | 4, 5, 6, 7 | "only one copy prints" |
| **Local rank** | 0, 1, 2, 3 | 0, 1, 2, 3 | "which GPU is mine?" |

On computer B, rank 5 must use GPU 1, not GPU 5. That is why the program above reads `LOCAL_RANK` to choose its GPU.

**Worked example: what does the network cost?**

A model with 1 billion weights, on 2 computers with 8 GPUs each. We use a 400 Gb/s network: 400 / 8 = 50 GB per second.

1. Each GPU sends 2 x 15/16 x 4 GB = 7.5 GB per sync.
2. If everything were NVLink: 7.5 / 300 = 25 ms.
3. Over the network: 7.5 / 50 = **150 ms**.
4. If one step of real work takes 500 ms, that is 30% extra.
5. Four small batches with `no_sync()`: 150 ms for every 2,000 ms of work. Now it is only **7.5%**.

(These are simple upper limits. DDP hides part of the wait, and good servers have several network cards.)

### Start It

Run this on both computers. Only `--node_rank` is different:

```bash
# computer A is the meeting point (10.0.0.1)
torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=0 \
    --master_addr=10.0.0.1 \
    --master_port=29500 train.py

# computer B
torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=1 \
    --master_addr=10.0.0.1 \
    --master_port=29500 train.py
```

| Part | Meaning |
|---|---|
| `--nnodes=2` | how many computers |
| `--nproc_per_node=4` | copies on *each* computer |
| `--node_rank` | the number of this computer |
| `--master_addr`, `--master_port` | where everyone meets |

In a real cluster you don't type this by hand. A scheduler such as Slurm or Kubernetes starts it on every computer for you.

**What is different with several computers**

| Topic | What to do |
|---|---|
| Files | save checkpoints on a disk that **all** computers can see. Otherwise only computer A has the file |
| Software | use the same container image everywhere |
| Data | every computer needs the data, or a fast shared disk |
| It hangs at the start | the port is closed, the address is wrong, or one computer never started |
| Wrong network card | tell NCCL which one to use: `export NCCL_SOCKET_IFNAME=eth0` |

**Why this matters to you**

- Fill one computer first. 8 GPUs in one box beat 2 x 4 GPUs over a network.
- Test the start command with 2 computers and a tiny model before the big run.
- More computers means more failures. The next part shows how to survive them.

## Metrics and Checkpoints

Two jobs need special care with many copies: reporting **one** number for the whole team, and saving **one** file.

<figure class="viz">
<svg viewBox="0 0 340 106" role="img" aria-hidden="true"><text class="s" x="4" y="29">rank 0</text><text class="s" x="4" y="61">rank 1</text><line class="gl" x1="58" y1="78" x2="330" y2="78"/><rect class="g" x="58" y="12" width="53" height="26"/><text class="t" x="84.5" y="29" text-anchor="middle">epoch 1</text><rect class="g" x="113" y="12" width="53" height="26"/><text class="t" x="139.5" y="29" text-anchor="middle">save</text><rect class="g" x="168" y="12" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="194.5" y="29" text-anchor="middle">crash</text><rect class="g" x="223" y="12" width="53" height="26"/><text class="t" x="249.5" y="29" text-anchor="middle">load</text><rect class="g" x="278" y="12" width="53" height="26"/><text class="t" x="304.5" y="29" text-anchor="middle">epoch 2</text><rect class="g" x="58" y="44" width="53" height="26"/><text class="t" x="84.5" y="61" text-anchor="middle">epoch 1</text><rect class="g" x="113" y="44" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="139.5" y="61" text-anchor="middle">wait</text><rect class="g" x="168" y="44" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="194.5" y="61" text-anchor="middle">crash</text><rect class="g" x="223" y="44" width="53" height="26"/><text class="t" x="249.5" y="61" text-anchor="middle">load</text><rect class="g" x="278" y="44" width="53" height="26"/><text class="t" x="304.5" y="61" text-anchor="middle">epoch 2</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="12" width="53" height="26"/><text class="ta" x="84.5" y="29" text-anchor="middle">epoch 1</text><rect class="a" x="58" y="44" width="53" height="26"/><text class="ta" x="84.5" y="61" text-anchor="middle">epoch 1</text><text class="ta" x="170" y="98" text-anchor="middle">1. Both train epoch 1</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="113" y="12" width="53" height="26"/><text class="ta" x="139.5" y="29" text-anchor="middle">save</text><rect class="a" x="113" y="44" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="139.5" y="61" text-anchor="middle">wait</text><text class="ta" x="170" y="98" text-anchor="middle">2. Only rank 0 writes the file</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="168" y="12" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="194.5" y="29" text-anchor="middle">crash</text><rect class="a" x="168" y="44" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="194.5" y="61" text-anchor="middle">crash</text><text class="ta" x="170" y="98" text-anchor="middle">3. The job crashes in epoch 2</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="223" y="12" width="53" height="26"/><text class="ta" x="249.5" y="29" text-anchor="middle">load</text><rect class="a" x="223" y="44" width="53" height="26"/><text class="ta" x="249.5" y="61" text-anchor="middle">load</text><text class="ta" x="170" y="98" text-anchor="middle">4. Every rank loads the same file</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="278" y="12" width="53" height="26"/><text class="ta" x="304.5" y="29" text-anchor="middle">epoch 2</text><rect class="a" x="278" y="44" width="53" height="26"/><text class="ta" x="304.5" y="61" text-anchor="middle">epoch 2</text><text class="ta" x="170" y="98" text-anchor="middle">5. Go on from epoch 2, not from zero</text></g></svg>
<figcaption>One rank saves, and every rank loads.</figcaption>
</figure>

### One Number for the Whole Team

Each GPU knows only its own loss. If rank 0 prints its own, you see a part of the truth. Combine first, then print:

```python
def average(value):
    t = torch.tensor([value], device=device)
    dist.all_reduce(t)  # adds up all ranks
    return t.item() / dist.get_world_size()

if step % 50 == 0:
    avg = average(loss.item())  # every rank
    if rank == 0:               # one prints
        print(f"step {step}: loss {avg:.3f}")
```

**Worked example: be careful with averages**

Rank 0 has 100 test examples and gets 90 right. Rank 1 has 50 and gets 30 right.

1. Average of the two scores: (90% + 60%) / 2 = 75%. **Wrong**, because the groups have different sizes.
2. Add up first: 90 + 30 = 120 right, out of 100 + 50 = 150.
3. 120 / 150 = **80%**. This is correct.

So add up the counts first, and divide at the end.

### Checkpoints

A **checkpoint** is a saved copy of your training: the weights, the optimizer and where you stopped. Long jobs do crash. With a checkpoint you go on from there; without one you start again from zero.

- **What it is:** a file with everything you need to continue.
- **Why it matters:** if one GPU fails, the whole job stops, so more GPUs means more risk.
- **How it came about:** training used to take hours. Now it can take weeks, so saving is part of the job.
- **What it can't do:** save the work since the last checkpoint. That part is lost.

**The core idea, step by step** (follow the figure)

1. All ranks train epoch 1.
2. Only rank 0 writes the file. All copies of the model are the same, so one file is enough. The others wait.
3. During epoch 2, something breaks.
4. You start again. **Every** rank loads the same file.
5. Training goes on from epoch 2.

**What goes into the file?**

| Save | Why |
|---|---|
| model weights | what the model has learned |
| optimizer state | Adam remembers past gradients; without them the loss can jump |
| epoch number | so you know where to go on |

**Worked example: how often should you save?**

A crash can come at any time. On average you lose half of the time between two saves. With 8 GPUs:

1. Save every 60 minutes: you lose about 30 minutes x 8 GPUs = **4 GPU-hours** per crash.
2. Save every 10 minutes: you lose about 5 minutes x 8 GPUs = **40 GPU-minutes**.
3. But saving takes time too. If one save takes 1 minute, saving every 10 minutes slows you down by about 10%.

So don't save too rarely, and don't save all the time.

**What to do**

1. Save on rank 0 only, using `model.module`.
2. Write to a temporary file first, then rename it. A crash while saving can't ruin your last good file.
3. Load on every rank.
4. Test it: stop your job on purpose, and start it again.

**Why this matters to you**

- If all ranks write to the same file at once, the file can break.
- A checkpoint that you have never loaded is only a hope.

### Save and Load

DDP wraps your model like a box. `model.module` is the real model inside the box, so the file also works later without DDP.

```python
import os

def save(model, optimizer, epoch, path):
    if dist.get_rank() == 0:
        tmp = path + '.tmp'
        torch.save({
            'epoch': epoch,
            'model': model.module.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, tmp)
        os.replace(tmp, path)  # safe rename
    dist.barrier()  # outside the if!

def load(model, optimizer, path):
    # read into CPU memory, not all onto GPU 0
    ckpt = torch.load(path, map_location='cpu')
    model.module.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt['epoch'] + 1  # the next epoch
```

## Distributed Training Efficiency

You added GPUs. Did it help enough? **Speedup** tells you how much faster you are. **Efficiency** tells you how much of the GPU time you pay for is really used.

<figure class="viz">
<svg viewBox="0 0 340 162" role="img" aria-hidden="true"><text class="s" x="10" y="25">1 GPU</text><rect class="g" x="64" y="12" width="190" height="18"/><text class="s" x="260" y="25">100 s, 100%</text><text class="s" x="10" y="50">2 GPUs</text><rect class="g" x="64" y="37" width="95" height="18"/><rect x="159" y="37" width="3.8" height="18" fill="#9a9a9a"/><text class="s" x="168.8" y="50">52 s, 96%</text><text class="s" x="10" y="75">4 GPUs</text><rect class="g" x="64" y="62" width="47.5" height="18"/><rect x="111.5" y="62" width="5.7" height="18" fill="#9a9a9a"/><text class="s" x="123.2" y="75">28 s, 89%</text><text class="s" x="10" y="100">8 GPUs</text><rect class="g" x="64" y="87" width="23.75" height="18"/><rect x="87.75" y="87" width="6.65" height="18" fill="#9a9a9a"/><text class="s" x="100.4" y="100">16 s, 78%</text><text class="s" x="10" y="125">16 GPUs</text><rect class="g" x="64" y="112" width="11.875" height="18"/><rect x="75.875" y="112" width="7.125" height="18" fill="#9a9a9a"/><text class="s" x="89" y="125">10 s, 63%</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="64" y="12" width="190" height="18"/><text class="ta" x="170" y="154" text-anchor="middle">1. One GPU: 100 s, nothing to send</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="64" y="37" width="95" height="18"/><rect x="159" y="37" width="3.8" height="18" fill="#f0a020"/><text class="ta" x="170" y="154" text-anchor="middle">2. 2 GPUs: 50 + 2 = 52 s, 96%</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="64" y="62" width="47.5" height="18"/><rect x="111.5" y="62" width="5.7" height="18" fill="#f0a020"/><text class="ta" x="170" y="154" text-anchor="middle">3. 4 GPUs: 25 + 3 = 28 s, 89%</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="64" y="87" width="23.75" height="18"/><rect x="87.75" y="87" width="6.65" height="18" fill="#f0a020"/><text class="ta" x="170" y="154" text-anchor="middle">4. 8 GPUs: 12.5 + 3.5 = 16 s, 78%</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="64" y="112" width="11.875" height="18"/><rect x="75.875" y="112" width="7.125" height="18" fill="#f0a020"/><text class="ta" x="170" y="154" text-anchor="middle">5. 16 GPUs: 6.25 + 3.75 = 10 s, 63%</text></g></svg>
<figcaption>Strong scaling: compute (light) is divided by N, communication (solid) is not. The percentage is efficiency.</figcaption>
</figure>

- **What it is:** a score for your team of GPUs. 100% means no time was wasted.
- **Why it matters:** at 50%, you pay for two GPUs and get the work of one.
- **How it came about:** in 1967 Gene Amdahl pointed out that the part you can't share limits your speed.
- **What it can't do:** tell you if the model learns well. It only measures speed.

**The core idea, step by step** (follow the figure)

There are 100 seconds of work. The light part is work, and the solid part is sharing.

1. 1 GPU: 100 s of work, nothing to share.
2. 2 GPUs: 50 s of work + 2 s of sharing = 52 s.
3. 4 GPUs: 25 + 3 = 28 s.
4. 8 GPUs: 12.5 + 3.5 = 16 s.
5. 16 GPUs: 6.25 + 3.75 = 10 s.

The work gets smaller each time, but the sharing doesn't. So each new GPU helps less than the one before. (The sharing times are made up, to show the pattern.)

**The two numbers**

| Number | How to get it | With 4 GPUs |
|---|---|---|
| **Speedup** | old time / new time | 100 / 28 = 3.57 |
| **Efficiency** | speedup / number of GPUs | 3.57 / 4 = **89%** |

**Worked example: is it worth going from 8 to 16 GPUs?**

1. Time drops from 16 s to 10 s. You save 6 seconds.
2. 8 GPUs x 16 s = 128 seconds of GPU time to pay for.
3. 16 GPUs x 10 s = 160 seconds to pay for.
4. So it is faster, but costs **25% more**. Efficiency falls from 78% to 63%.

**How to measure yours**

1. Time 100 steps on 1 GPU.
2. Time 100 steps on 2, 4 and 8 GPUs, with the same batch size per GPU.
3. For each, count the examples per second.
4. Efficiency = examples per second with N GPUs / (N x examples per second with 1).
5. Below about 80%? Look for what the GPUs are waiting for.

**Why this matters to you**

- "6 times faster" is good with 8 GPUs, and bad with 64. Always ask how many GPUs.
- Real results: about 90% going from 8 to 256 GPUs (an image model, 2017), and 76% with 512 GPUs (Megatron-LM).

### Linear Scaling

```python
def scaling(t1, tn, n):
    speedup = t1 / tn
    return speedup, speedup / n

s, e = scaling(100, 28, 4)
print(f"{s:.2f}x, {e:.0%}")  # 3.57x, 89%
```

### Scaling Efficiency Factors

What makes a team of GPUs slow?

| Reason | What happens | What to do |
|---|---|---|
| **Slow connection** | sharing takes too long | use NVLink, or a faster network |
| **Batch too small** | GPUs share more than they work | use a bigger batch |
| **Unequal work** | everyone waits for the slowest | give all GPUs the same amount |
| **Slow data loading** | all GPUs wait for the CPU | see [lesson 05](05-gpu-performance-profiling.md#optimizing-data-loading) |

### Communication to Computation Ratio

This asks one question: how long do we share, compared to how long we work? Lower is better, and under about 0.10 (10%) is comfortable.

```python
def comm_compute(params, tokens, n_gpus,
                 link=300e9, flops=125e12):
    # tokens: per GPU, per step
    grad_bytes = params * 4  # FP32
    share = 2 * (n_gpus - 1) / n_gpus
    comm = share * grad_bytes / link
    # forward + backward: 6 FLOPs per
    # parameter per token
    compute = 6 * params * tokens / flops
    print(f"comm {comm * 1000:.0f} ms, "
          f"compute {compute * 1000:.0f} ms, "
          f"ratio {comm / compute:.2f}")
    return comm / compute

tokens = 8 * 2048  # batch 8, 2K tokens each
comm_compute(1e9, tokens, 8)  # NVLink
comm_compute(1e9, tokens, 8, link=32e9)  # PCIe
comm_compute(7e9, tokens, 8)  # 7B model
```

This prints 0.03, 0.28 and 0.03:

1. **Fast link (NVLink):** sharing is only 3% of the work time. Great.
2. **Slow link (PCIe):** 28%. The same job now loses a lot of time.
3. **A model 7 times bigger, fast link:** still 3%.

The numbers are for an A100 GPU, and assume it reaches 40% of its top speed.

Why does the bigger model not change it? It has more to share, but also more to work on, by the same amount. What matters is **how much text each GPU gets** (tokens) and **how fast the link is**.

**Try it: sync calculator.** Change the link, the batch and the number of GPUs to see when syncing starts to hurt.

<div data-commcalc></div>

### Weak Scaling vs Strong Scaling

- **Strong scaling:** the same work, shared by more GPUs. You want to finish **sooner**.
- **Weak scaling:** each new GPU brings its own work. You want to do **more** in the same time.

If one GPU does 1,000 examples in 100 s, then in a perfect world:

| GPUs | Strong: each GPU does | Weak: all GPUs together do |
|---|---|---|
| 1 | 1,000 examples, 100 s | 1,000 examples, 100 s |
| 2 | 500 examples, 50 s | 2,000 examples, 100 s |
| 4 | 250 examples, 25 s | 4,000 examples, 100 s |

Training usually uses weak scaling, so the total batch gets bigger. A bigger batch gives a more reliable direction, so you can take bigger steps:

1. The batch grew 32 times (from 256 to 8,192)? Make the learning rate 32 times bigger too (0.1 becomes 3.2).
2. Don't jump there at once. Start low, and raise it slowly over the first few epochs. This is called **warm-up**.

## Debugging Distributed Training

When multi-GPU training breaks, often you see no error. It just stops. Usually one GPU is waiting for another one that will never come.

<figure class="viz">
<svg viewBox="0 0 340 128" role="img" aria-hidden="true"><text class="s" x="10" y="32">rank 0</text><text class="s" x="10" y="66">rank 1</text><rect class="g" x="58" y="16" width="64" height="24"/><text class="t" x="90" y="32" text-anchor="middle">batch 10</text><rect class="g" x="58" y="50" width="64" height="24"/><text class="t" x="90" y="66" text-anchor="middle">batch 10</text><rect class="g" x="122" y="16" width="34" height="24"/><text class="t" x="139" y="32" text-anchor="middle">sync</text><rect class="g" x="122" y="50" width="34" height="24"/><text class="t" x="139" y="66" text-anchor="middle">sync</text><rect class="g" x="156" y="16" width="64" height="24"/><text class="t" x="188" y="32" text-anchor="middle">batch 11</text><rect class="g" x="156" y="50" width="174" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="243" y="66" text-anchor="middle">no batch 11: loop ends</text><rect class="g" x="220" y="16" width="110" height="24" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="275" y="32" text-anchor="middle">waits in sync</text><line class="gl" x1="58" y1="86" x2="330" y2="86"/><text class="s" x="330" y="100" text-anchor="end">timeout</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="16" width="64" height="24"/><text class="ta" x="90" y="32" text-anchor="middle">batch 10</text><rect class="a" x="58" y="50" width="64" height="24"/><text class="ta" x="90" y="66" text-anchor="middle">batch 10</text><text class="ta" x="170" y="120" text-anchor="middle">1. Batch 10: both ranks compute</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="122" y="16" width="34" height="24"/><text class="ta" x="139" y="32" text-anchor="middle">sync</text><rect class="a" x="122" y="50" width="34" height="24"/><text class="ta" x="139" y="66" text-anchor="middle">sync</text><text class="ta" x="170" y="120" text-anchor="middle">2. Both call AllReduce, so it completes</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="156" y="16" width="64" height="24"/><text class="ta" x="188" y="32" text-anchor="middle">batch 11</text><rect class="a" x="156" y="50" width="174" height="24" stroke-dasharray="4 3"/><text class="ta" x="243" y="66" text-anchor="middle">no batch 11: loop ends</text><text class="ta" x="170" y="120" text-anchor="middle">3. Rank 0 has one more batch than rank 1</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="220" y="16" width="110" height="24" stroke-dasharray="4 3"/><text class="ta" x="275" y="32" text-anchor="middle">waits in sync</text><text class="ta" x="170" y="120" text-anchor="middle">4. Rank 0 calls AllReduce and waits</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><line stroke="#f0a020" stroke-width="2.5" x1="330" y1="10" x2="330" y2="88"/><text class="ta" x="170" y="120" text-anchor="middle">5. Nobody answers: timeout, then an error</text></g></svg>
<figcaption>The classic hang: one rank makes a collective call that the others never make.</figcaption>
</figure>

- **What it is:** finding which GPU is stuck, and why.
- **Why it matters:** a stuck job costs as much money as a working one.
- **How it came about:** GPUs match their group actions by order: first with first, second with second. One extra call breaks the order.
- **What it can't do:** show you the problem from one GPU's messages. You need messages from all of them.

**The core idea, step by step** (follow the figure)

It is like a meeting where one person never arrives.

1. Both GPUs work on batch 10.
2. Both share their gradients. All good.
3. Rank 0 has a batch 11, but rank 1 has no more data.
4. Rank 0 wants to share, and waits for rank 1.
5. Rank 1 never comes. After a long wait you get a timeout error.

**Worked example: why did one GPU have more data?**

Someone split 1,001 examples by hand, with a batch size of 50.

1. Rank 0 got 501 examples: 501 / 50 = 10.02, so **11** batches.
2. Rank 1 got 500 examples: 500 / 50 = **10** batches.
3. One extra example, and the whole job is stuck.
4. The fix: `DistributedSampler`. It repeats one example, so both get 501, and both do 11 batches.

The wait before the error is 10 minutes with `nccl`, and 30 minutes with `gloo`.

**What you see, and what to do**

| What you see | Probably | Try first |
|---|---|---|
| Stuck at the start | wrong address, or a copy didn't start | check the address, count the copies |
| Stuck in the middle | GPUs have different numbers of batches | use `DistributedSampler` |
| Stuck when printing or saving | a group action inside `if rank == 0` | call it on every rank |
| Timeout error | one GPU is slow or dead | find that GPU |
| Learns worse than with 1 GPU | the batch is bigger now | raise the learning rate slowly |

**How to find the problem**

1. Run it with 2 copies on your CPU. Still stuck? Then the bug is in your code, not the network.
2. Print the rank and the step number before each sync.
3. Look for the rank that is behind. That is where the problem is.
4. Turn on the extra messages shown below.

**Why this matters to you**

- Test with 2 CPU copies before you pay for GPUs.
- Big jobs do break. Llama 3 405B had 419 surprise stops in 54 days, about one every 3 hours. So save your work often.

### Common Issues

```python
from datetime import timedelta

# 1. A step that is slow on purpose:
#    raise the timeout when the group starts
dist.init_process_group(
    backend, rank=rank, world_size=world_size,
    timeout=timedelta(minutes=30))

# 2. Different random augmentation per rank
torch.manual_seed(seed + rank)

# 3. More GPUs, same batch per GPU:
#    scale the learning rate too
lr = base_lr * world_size

# 4. Repeatable runs (slower)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

One warning: `DistributedSampler` needs the *same* seed on every rank (it does this by default). With different seeds, two GPUs could pick the same examples.

### Debugging Tools

Turn on extra messages before you start the job:

```bash
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
```

Then check that the GPUs can talk to each other at all:

```python
rank = dist.get_rank()
n = dist.get_world_size()
gpu = torch.cuda.is_available()
device = 'cuda' if gpu else 'cpu'

dist.barrier()  # everyone must get here
print(f"rank {rank} of {n} passed the barrier")

t = torch.tensor([rank], device=device)
dist.all_reduce(t)  # 0 + 1 + ... + (n - 1)
assert t.item() == n * (n - 1) // 2
```

### Find the Slow GPU

One GPU that is slower than the rest slows down everyone. In `nvidia-smi` it can be hard to see, because a GPU that waits can still look busy. So time your own work *before* the sharing starts, and compare the ranks:

```python
def compare_ranks(ms):
    # ms: this rank's time for load + forward
    t = torch.tensor([ms], device=device)
    n = dist.get_world_size()
    times = [torch.zeros_like(t)
             for _ in range(n)]
    dist.all_gather(times, t)  # on every rank
    if dist.get_rank() == 0:
        for r, x in enumerate(times):
            print(f"rank {r}: {x.item():.0f}ms")
```

GPUs work in the background, so call `torch.cuda.synchronize()` before you read the clock.

If one rank is always slower, look at that GPU first: heat, another program, or a slow disk.

### Group Actions Go Outside the if

This is the hang that almost everyone builds once:

```python
# wrong: only rank 0 comes here, and waits
if rank == 0:
    save_model()
    dist.barrier()

# right: every rank calls the barrier
if rank == 0:
    save_model()
dist.barrier()
```

One simple rule: group actions **outside** `if rank == 0`; printing and saving **inside**.

## Practical Exercises

You can do all of these on a laptop, with 2 copies on the CPU.

### Exercise 1: Convert Single-GPU to Multi-GPU

This code uses one GPU. Change it to DDP. Hints: join the group, wrap the model, add a sampler, call `set_epoch`.

```python
def train_single_gpu(model, dataset, criterion,
                     device, epochs=10):
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters())
    loader = DataLoader(
        dataset, batch_size=32, shuffle=True)
    for epoch in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
```

### Exercise 2: Implement Gradient Accumulation

```python
# TODO:
# - use no_sync() for all but the last batch
# - share and update on the last one
# - print the batch size you really train with
def train_with_accumulation(model, loader,
                            accum=4):
    pass
```

### Exercise 3: Benchmark Multi-GPU Scaling

```python
# TODO: measure 1, 2 and 4 copies, and fill in
# your own numbers (examples per second)
results = {1: 1000, 2: 1900, 4: 3500}

for n, speed in results.items():
    speedup = speed / results[1]
    print(f"{n}: {speedup:.1f}x faster, "
          f"{speedup / n:.0%} efficient")
```

## Summary

In this lesson, you learned:

1. **Data parallelism**: a full copy on every GPU, different data for each
2. **AllReduce**: all GPUs end up with the same average, and nobody is the boss
3. **A complete program**: one file, started by `torchrun` once per GPU
4. **Sharing less often**: accumulation with `no_sync()`
5. **Several computers**: same program, but the network sets the speed
6. **Checkpoints**: rank 0 saves, every rank loads
7. **Efficiency and debugging**: compare the ranks, and look for the odd one out

## Key Takeaways

- **Use DDP, not DataParallel**, even with 2 GPUs
- **`DistributedSampler`** gives each GPU its own data, and the same number of batches
- **Group actions on every rank**, printing and saving on rank 0 only
- **The slowest GPU and the slowest connection** set the speed
- **Test with 2 copies on your CPU** before you pay for GPUs

## Further Reading

- [PyTorch DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [torchrun](https://pytorch.org/docs/stable/elastic/run.html) - All the start options
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/)
- [PyTorch DDP Paper](https://arxiv.org/abs/2006.15704) - Buckets, overlap and `no_sync`
- [ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) - Large batches and learning-rate scaling
- [Horovod Paper](https://arxiv.org/abs/1802.05799) - Ring AllReduce in deep learning
- [Llama 3 Paper](https://arxiv.org/abs/2407.21783) - Training on up to 16K GPUs

## Next Steps

Next, **Model Parallelism: FSDP, Tensor and Pipeline**: what to do when the model doesn't fit on one GPU.
