# Lesson 04: Distributed Training Fundamentals

## Learning Objectives

By the end of this lesson, you will be able to:

1. Understand the need for distributed training and when to use it
2. Explain data parallelism vs model parallelism strategies
3. Understand collective communication operations (AllReduce, Broadcast, etc.)
4. Set up PyTorch distributed training basics
5. Compare synchronous and asynchronous training
6. Calculate distributed training efficiency and identify bottlenecks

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

This whole lesson is about sharing those steps between several GPUs.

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
| **Too slow** | it runs, but takes days or weeks | share the data between GPUs |
| **Too big** | "out of memory", even with 1 example | cut the model into pieces |
| **Both** | too big and too slow | do both |

**Worked example: Llama 3 405B**

This model has 405 billion weights. From lesson 03: training needs about 16 bytes of memory for each weight.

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

**Try it yourself:** open the [GPU memory calculator](03-pytorch-gpu-acceleration.md#memory-calculator) in lesson 03.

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

## Parallelism Strategies

"Parallelism" just means working at the same time. There are two things you can share between GPUs: the **data** or the **model**. Every strategy below is one of these two, or a mix.

<figure class="viz">
<svg viewBox="0 0 340 144" role="img" aria-hidden="true"><text class="s" x="89" y="15" text-anchor="middle">step 1</text><text class="s" x="142" y="15" text-anchor="middle">step 2</text><text class="s" x="195" y="15" text-anchor="middle">step 3</text><text class="s" x="248" y="15" text-anchor="middle">step 4</text><text class="s" x="301" y="15" text-anchor="middle">step 5</text><text class="s" x="10" y="41">GPU 0</text><text class="s" x="10" y="73">GPU 1</text><text class="s" x="10" y="105">GPU 2</text><rect class="g" x="64" y="24" width="50" height="26"/><text class="t" x="89" y="41" text-anchor="middle">mb 1</text><rect class="g" x="117" y="24" width="50" height="26"/><text class="t" x="142" y="41" text-anchor="middle">mb 2</text><rect class="g" x="170" y="24" width="50" height="26"/><text class="t" x="195" y="41" text-anchor="middle">mb 3</text><rect class="g" x="223" y="24" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="248" y="41" text-anchor="middle">idle</text><rect class="g" x="276" y="24" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="301" y="41" text-anchor="middle">idle</text><rect class="g" x="64" y="56" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="89" y="73" text-anchor="middle">idle</text><rect class="g" x="117" y="56" width="50" height="26"/><text class="t" x="142" y="73" text-anchor="middle">mb 1</text><rect class="g" x="170" y="56" width="50" height="26"/><text class="t" x="195" y="73" text-anchor="middle">mb 2</text><rect class="g" x="223" y="56" width="50" height="26"/><text class="t" x="248" y="73" text-anchor="middle">mb 3</text><rect class="g" x="276" y="56" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="301" y="73" text-anchor="middle">idle</text><rect class="g" x="64" y="88" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="89" y="105" text-anchor="middle">idle</text><rect class="g" x="117" y="88" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="142" y="105" text-anchor="middle">idle</text><rect class="g" x="170" y="88" width="50" height="26"/><text class="t" x="195" y="105" text-anchor="middle">mb 1</text><rect class="g" x="223" y="88" width="50" height="26"/><text class="t" x="248" y="105" text-anchor="middle">mb 2</text><rect class="g" x="276" y="88" width="50" height="26"/><text class="t" x="301" y="105" text-anchor="middle">mb 3</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="64" y="24" width="50" height="26"/><text class="ta" x="89" y="41" text-anchor="middle">mb 1</text><rect class="a" x="64" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="73" text-anchor="middle">idle</text><rect class="a" x="64" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="105" text-anchor="middle">idle</text><text class="ta" x="170" y="136" text-anchor="middle">1. GPU 0 works; GPUs 1 and 2 wait</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="117" y="24" width="50" height="26"/><text class="ta" x="142" y="41" text-anchor="middle">mb 2</text><rect class="a" x="117" y="56" width="50" height="26"/><text class="ta" x="142" y="73" text-anchor="middle">mb 1</text><rect class="a" x="117" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="142" y="105" text-anchor="middle">idle</text><text class="ta" x="170" y="136" text-anchor="middle">2. Micro-batch 1 moves on, 2 enters</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="170" y="24" width="50" height="26"/><text class="ta" x="195" y="41" text-anchor="middle">mb 3</text><rect class="a" x="170" y="56" width="50" height="26"/><text class="ta" x="195" y="73" text-anchor="middle">mb 2</text><rect class="a" x="170" y="88" width="50" height="26"/><text class="ta" x="195" y="105" text-anchor="middle">mb 1</text><text class="ta" x="170" y="136" text-anchor="middle">3. Pipeline full: all 3 GPUs busy</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="223" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="248" y="41" text-anchor="middle">idle</text><rect class="a" x="223" y="56" width="50" height="26"/><text class="ta" x="248" y="73" text-anchor="middle">mb 3</text><rect class="a" x="223" y="88" width="50" height="26"/><text class="ta" x="248" y="105" text-anchor="middle">mb 2</text><text class="ta" x="170" y="136" text-anchor="middle">4. GPU 0 has run out of work</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="223" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="248" y="41" text-anchor="middle">idle</text><rect class="a" x="276" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="301" y="41" text-anchor="middle">idle</text><rect class="a" x="64" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="73" text-anchor="middle">idle</text><rect class="a" x="276" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="301" y="73" text-anchor="middle">idle</text><rect class="a" x="64" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="105" text-anchor="middle">idle</text><rect class="a" x="117" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="142" y="105" text-anchor="middle">idle</text><rect class="a" x="276" y="88" width="50" height="26"/><text class="ta" x="301" y="105" text-anchor="middle">mb 3</text><text class="ta" x="170" y="136" text-anchor="middle">5. 6 of 15 slots idle: a 40% bubble</text></g></svg>
<figcaption>Three stages, three micro-batches (mb), forward pass only. The dashed slots at the start and end are the bubble.</figcaption>
</figure>

- **What it is:** the plan for who does what.
- **Why it matters:** the right plan makes the model fit and keeps every GPU busy.
- **How it came about:** sharing the data came first. Later, models got too big for one GPU, so people also cut up the model (GPipe 2018, Megatron-LM 2019).
- **What it can't do:** remove the talking. In every plan, GPUs must send something to each other.

**Think of a team marking exam papers**

The model is the marking guide. The data is the pile of papers.

| Plan | The marking team | Use it when |
|---|---|---|
| **Data** | everyone has the full guide, each marks different papers | the model fits on one GPU |
| **Model** | the guide is too thick, so each person holds some chapters | the model doesn't fit |
| **Pipeline** | same, but papers move along like a factory line | it doesn't fit, and you want less waiting |
| **Hybrid** | several such teams, each with its own papers | too big and too slow |

**The core idea of a pipeline, step by step** (follow the figure)

The model is cut into 3 parts, one per GPU. The batch is cut into 3 small pieces, called **micro-batches** ("mb").

1. GPU 0 works on piece 1. GPUs 1 and 2 have nothing to do yet.
2. GPU 0 passes piece 1 to GPU 1, and starts piece 2.
3. Now all three GPUs are busy. This is what we want.
4. GPU 0 has no pieces left, so it waits.
5. GPU 2 finishes the last piece.

The waiting at the start and the end is called the **bubble**.

**Worked example: how much time is wasted?**

In the figure there are 3 GPUs x 5 steps = 15 boxes. 6 of them are idle, so 6 / 15 = **40%** is wasted.

More pieces means less waste. With 4 GPUs:

| Pieces | Time wasted |
|---|---|
| 4 | 43% |
| 16 | 16% |
| 32 | 9% |

The formula, if you want it: (GPUs - 1) / (pieces + GPUs - 1).

**How to choose**

1. Does the model fit on one GPU? Use **data** parallelism. You are done.
2. It doesn't fit? Cut the **model**.
3. Still too slow? Do both: that is **hybrid**.

**Why this matters to you**

- Start with data parallelism. It is the easiest, and it is what most people need.
- If you use a pipeline, use many small pieces, so the GPUs wait less.

### Data Parallelism

Every GPU has the full model, but gets different data.

1. Each GPU gets its own part of the batch.
2. Each GPU works out its own gradients.
3. The GPUs average their gradients.
4. Every GPU makes the same change to its weights, so all copies stay the same.

- **Good:** simple, and works for almost any model.
- **Bad:** the whole model must fit on every GPU.

### Model Parallelism

The model is too big, so each GPU holds only a piece. There are two ways to cut it:

- **Between layers:** GPU 0 has layers 1-5, GPU 1 has layers 6-10. Easy, but only one GPU works at a time while the others wait.
- **Inside each layer:** every GPU holds a slice of every layer. All GPUs work together, but they must talk in every layer, so they need a very fast connection. This is also called **tensor parallelism**.

### Pipeline Parallelism

This is "between layers", with less waiting. Instead of one big batch, you send many small pieces, one after another, like cars on a factory line.

- **Good:** GPUs are busy most of the time, and they send little data.
- **Bad:** some waiting at the start and end. Also, the slowest GPU sets the speed for all.

### Hybrid Parallelism

Big models mix these plans. Real examples:

| Model | What was mixed | GPUs |
|---|---|---|
| Megatron-LM 8.3B (2019) | inside layers + data | 512 |
| GPT-3 175B (2020) | inside layers + between layers | many V100s |
| Llama 3 405B (2024) | inside layers + pipeline + data, and long texts split too | up to 16,000 |

For Megatron-LM, 8 GPUs together held one copy of the model. 512 / 8 = 64 copies, each learning from different data.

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

### Process Groups

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    gpu = torch.cuda.is_available()
    dist.init_process_group(
        'nccl' if gpu else 'gloo',
        rank=rank, world_size=world_size)
    if gpu:
        torch.cuda.set_device(rank)

def main(rank, world_size):
    setup(rank, world_size)
    print(f"process {rank} of {world_size}")
    dist.destroy_process_group()

if __name__ == '__main__':
    n = torch.cuda.device_count() or 2
    mp.spawn(main, args=(n,), nprocs=n)
```

`mp.spawn` is handy on one machine. For real jobs use `torchrun`, which sets the rank and address variables for you:

```bash
torchrun --nproc_per_node=4 train.py
```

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

## Synchronous vs Asynchronous Training

Some GPUs finish before others. Should the fast ones wait? **Synchronous** (sync) means yes, everyone waits. **Asynchronous** (async) means no, everyone goes on alone.

<figure class="viz">
<svg viewBox="0 0 340 216" role="img" aria-hidden="true"><text class="s" x="10" y="12">Sync</text><text class="s" x="10" y="96">Async</text><text class="s" x="10" y="33">worker 0</text><text class="s" x="10" y="54">worker 1</text><text class="s" x="10" y="75">worker 2</text><text class="s" x="10" y="117">worker 0</text><text class="s" x="10" y="138">worker 1</text><text class="s" x="10" y="159">worker 2</text><rect class="g" x="64" y="20" width="90" height="18"/><text class="t" x="109" y="33" text-anchor="middle">on v0</text><rect class="g" x="224" y="20" width="106" height="18"/><text class="t" x="277" y="33" text-anchor="middle">on v1</text><rect class="g" x="64" y="104" width="90" height="18"/><text class="t" x="109" y="117" text-anchor="middle">on v0</text><rect class="g" x="64" y="41" width="110" height="18"/><text class="t" x="119" y="54" text-anchor="middle">on v0</text><rect class="g" x="224" y="41" width="106" height="18"/><text class="t" x="277" y="54" text-anchor="middle">on v1</text><rect class="g" x="64" y="125" width="110" height="18"/><text class="t" x="119" y="138" text-anchor="middle">on v0</text><rect class="g" x="64" y="62" width="150" height="18"/><text class="t" x="139" y="75" text-anchor="middle">on v0</text><rect class="g" x="224" y="62" width="106" height="18"/><text class="t" x="277" y="75" text-anchor="middle">on v1</text><rect class="g" x="64" y="146" width="150" height="18"/><text class="t" x="139" y="159" text-anchor="middle">on v0</text><rect class="g" x="154" y="20" width="60" height="18" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="184" y="33" text-anchor="middle">wait</text><rect class="g" x="174" y="41" width="40" height="18" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="194" y="54" text-anchor="middle">wait</text><line class="gl" x1="219" y1="16" x2="219" y2="84"/><rect class="g" x="154" y="104" width="90" height="18"/><text class="t" x="199" y="117" text-anchor="middle">on v1</text><rect class="g" x="244" y="104" width="86" height="18"/><text class="t" x="287" y="117" text-anchor="middle">on v4</text><rect class="g" x="174" y="125" width="110" height="18"/><text class="t" x="229" y="138" text-anchor="middle">on v2</text><rect class="g" x="284" y="125" width="46" height="18"/><text class="t" x="307" y="138" text-anchor="middle">on v5</text><rect class="g" x="214" y="146" width="116" height="18"/><text class="t" x="272" y="159" text-anchor="middle">on v3</text><text class="s" x="10" y="184">server</text><rect class="g" x="64" y="171" width="90" height="18"/><text class="t" x="109" y="184" text-anchor="middle">v0</text><rect class="g" x="154" y="171" width="20" height="18"/><text class="t" x="164" y="184" text-anchor="middle">v1</text><rect class="g" x="174" y="171" width="40" height="18"/><text class="t" x="194" y="184" text-anchor="middle">v2</text><rect class="g" x="214" y="171" width="30" height="18"/><text class="t" x="229" y="184" text-anchor="middle">v3</text><rect class="g" x="244" y="171" width="40" height="18"/><text class="t" x="264" y="184" text-anchor="middle">v4</text><rect class="g" x="284" y="171" width="46" height="18"/><text class="t" x="307" y="184" text-anchor="middle">v5</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="64" y="20" width="90" height="18"/><text class="ta" x="109" y="33" text-anchor="middle">on v0</text><rect class="a" x="64" y="41" width="110" height="18"/><text class="ta" x="119" y="54" text-anchor="middle">on v0</text><rect class="a" x="64" y="62" width="150" height="18"/><text class="ta" x="139" y="75" text-anchor="middle">on v0</text><text class="ta" x="170" y="208" text-anchor="middle">1. Sync: all three compute on weights v0</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="154" y="20" width="60" height="18" stroke-dasharray="4 3"/><text class="ta" x="184" y="33" text-anchor="middle">wait</text><rect class="a" x="174" y="41" width="40" height="18" stroke-dasharray="4 3"/><text class="ta" x="194" y="54" text-anchor="middle">wait</text><text class="ta" x="170" y="208" text-anchor="middle">2. Workers 0 and 1 wait for worker 2</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><line stroke="#f0a020" stroke-width="2.5" x1="219" y1="16" x2="219" y2="84"/><rect class="a" x="224" y="20" width="106" height="18"/><text class="ta" x="277" y="33" text-anchor="middle">on v1</text><rect class="a" x="224" y="41" width="106" height="18"/><text class="ta" x="277" y="54" text-anchor="middle">on v1</text><rect class="a" x="224" y="62" width="106" height="18"/><text class="ta" x="277" y="75" text-anchor="middle">on v1</text><text class="ta" x="170" y="208" text-anchor="middle">3. Average, then everyone moves to v1</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="64" y="104" width="90" height="18"/><text class="ta" x="109" y="117" text-anchor="middle">on v0</text><rect class="a" x="64" y="125" width="110" height="18"/><text class="ta" x="119" y="138" text-anchor="middle">on v0</text><rect class="a" x="154" y="171" width="20" height="18"/><text class="ta" x="164" y="184" text-anchor="middle">v1</text><rect class="a" x="174" y="171" width="40" height="18"/><text class="ta" x="194" y="184" text-anchor="middle">v2</text><text class="ta" x="170" y="208" text-anchor="middle">4. Async: each pushes when it finishes</text></g><g class="vs vs5 k" style="--T:8s;--d:6.4s"><rect class="a" x="64" y="146" width="150" height="18"/><text class="ta" x="139" y="159" text-anchor="middle">on v0</text><rect class="a" x="214" y="171" width="30" height="18"/><text class="ta" x="229" y="184" text-anchor="middle">v3</text><text class="ta" x="170" y="208" text-anchor="middle">5. Worker 2 pushes: its v0 is 2 behind</text></g></svg>
<figcaption>The same three workers, worker 2 slower. Sync wastes time waiting; async wastes accuracy on stale gradients.</figcaption>
</figure>

- **What it is:** the choice between waiting for everyone and not waiting.
- **Why it matters:** waiting costs time, but not waiting can make the model learn worse.
- **How it came about:** Google used async in 2012. In 2016 researchers showed that sync, with a few spare workers, was faster and gave better results.
- **What it can't do:** sync can't hide a slow GPU. Async can't promise the same result as one GPU.

**The core idea, step by step** (follow the figure)

"v0" is the first version of the weights, "v1" is the next one, and so on.

1. **Sync:** all three workers start with v0.
2. Workers 0 and 1 finish early, and wait for worker 2.
3. They average their gradients. Everyone moves to v1 together.
4. **Async:** each worker sends its gradient as soon as it is ready. The weights move on to v1, then v2.
5. Worker 2 finishes at last. But its answer is for v0, and the weights are already at v2. Its advice is old.

Old advice is called a **stale gradient**. It is like getting directions for a street you have already passed.

| | Sync | Async |
|---|---|---|
| Fast GPUs | wait | keep going |
| Gradients | always fresh | can be old |
| Used today | almost always | rarely |

**Worked example: 8 GPUs, and one is slow**

Seven GPUs need 100 ms per step. One needs 150 ms. Each step uses 32 examples per GPU.

1. **Sync:** everyone waits for the slow one: 8 x 32 / 0.150 s = 1,707 examples per second.
2. **Async:** nobody waits: 7 x 32 / 0.100 s + 32 / 0.150 s = 2,453 per second. More, but with old gradients.
3. **Sync, after replacing the slow GPU:** 8 x 32 / 0.100 s = **2,560** per second, with fresh gradients.

So fix the slow GPU. Don't switch to async.

**Why this matters to you**

- Use sync. PyTorch's normal tool (DDP) already does.
- Measure the time of each GPU. If one is always slow, check that machine: heat, a busy CPU or a bad connection.

### Synchronous Training (More Common)

```python
def train_step(model, x, y):
    # model is wrapped in DDP
    loss = criterion(model(x), y)
    loss.backward()   # waits for every rank
    optimizer.step()  # same step on all ranks
    optimizer.zero_grad()
    return loss.detach()
```

If every GPU gets the same number of examples, the result is the same as one GPU with the whole batch (except for tiny rounding). One exception: BatchNorm layers look only at their own GPU's data, unless you use `SyncBatchNorm`.

### Asynchronous Training (Less Common)

This is rare today. The small test below shows why. We want to bring a number, `w`, down to 0, but we use directions that are `delay` steps old.

```python
def final_error(delay, lr=0.4, steps=30):
    w = [1.0] * (delay + 1)
    for _ in range(steps):
        stale_grad = w[-1 - delay]
        w.append(w[-1] - lr * stale_grad)
    return abs(w[-1])

for delay in [0, 1, 4]:
    print(delay, f"{final_error(delay):.1e}")
```

It prints `2.2e-07`, `8.7e-07` and `1.1e+00`. With fresh directions, `w` gets almost to 0. With directions 4 steps old, it ends at 1.1, which is no better than where it started (1.0).

## Gradient Synchronization Strategies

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

One sync sends 7 GB per GPU (from the last example).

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
| **Slow data loading** | all GPUs wait for the CPU | see lesson 03 |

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

## Practical Example: Simple Distributed Training

Now we put it all together in one small program that really runs. It works on GPUs, and also on a normal laptop. The figure shows one training step with small numbers, so you can check it by hand.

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

**Run it**

1. Save the code below as `train.py`, then run `python train.py`.
2. The loss (how wrong the model is) should go down.
3. At the end, every rank must print the same number, close to 10.
4. Now remove `DDP(...)` and run it again. The numbers are different: the copies no longer agree.

**Why this matters to you**

- "Do all ranks have the same weights?" is a quick test for any multi-GPU job.
- Print and save from rank 0 only. If not, you get one copy per GPU.

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import (
    DistributedDataParallel as DDP)
from torch.utils.data import (
    DataLoader, TensorDataset)
from torch.utils.data.distributed import (
    DistributedSampler)

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    gpu = torch.cuda.is_available()
    dist.init_process_group(
        'nccl' if gpu else 'gloo',
        rank=rank, world_size=world_size)
    return f'cuda:{rank}' if gpu else 'cpu'

def make_data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1000, 10, generator=g)
    y = x.sum(dim=1, keepdim=True)  # to learn
    return TensorDataset(x, y)

def train(rank, world_size):
    device = setup(rank, world_size)
    torch.manual_seed(rank)  # DDP fixes weights
    model = DDP(nn.Linear(10, 1).to(device))
    opt = torch.optim.SGD(
        model.parameters(), lr=0.05)

    data = make_data()
    sampler = DistributedSampler(data)
    loader = DataLoader(
        data, batch_size=32, sampler=sampler)

    for epoch in range(5):
        sampler.set_epoch(epoch)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.mse_loss(
                model(x), y)
            opt.zero_grad()
            loss.backward()  # averages grads
            opt.step()
        if rank == 0:
            print(epoch, f"{loss.item():.4f}")

    total = sum(p.sum().item()
                for p in model.parameters())
    print(f"rank {rank}: weights {total:.6f}")
    dist.destroy_process_group()

if __name__ == '__main__':
    n = torch.cuda.device_count() or 2
    mp.spawn(train, args=(n,), nprocs=n)
```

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

## Further Reading

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/)
- [Distributed Training Best Practices](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [Megatron-LM Paper](https://arxiv.org/abs/1909.08053) - Model parallelism at scale
- [PyTorch DDP Paper](https://arxiv.org/abs/2006.15704) - Buckets, overlap and `no_sync`
- [GPipe Paper](https://arxiv.org/abs/1811.06965) - Pipeline parallelism and the bubble
- [ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) - Large batches and learning-rate scaling
- [Horovod Paper](https://arxiv.org/abs/1802.05799) - Ring AllReduce in deep learning
- [Revisiting Synchronous SGD](https://arxiv.org/abs/1604.00981) - Sync vs async, measured
- [Llama 3 Paper](https://arxiv.org/abs/2407.21783) - Training on up to 16K GPUs

## Next Steps

In the next lesson, **Multi-GPU Training Strategies**, we'll implement DistributedDataParallel, optimize multi-GPU training on a single node, and explore advanced optimization techniques.
