# Lesson 01: Introduction to GPU Computing for AI

## Learning Objectives

By the end of this lesson, you will be able to:

1. Explain how a GPU differs from a CPU, and why that matters for AI
2. Describe the main parts of a GPU: SMs, CUDA cores, Tensor Cores, and memory
3. Decide when a workload belongs on a GPU and when it doesn't
4. Pick a GPU by the specs that actually matter: VRAM, bandwidth, and compute
5. Check that your GPU is visible and diagnose the three most common problems

## Why This Matters

Almost every modern AI system runs on GPUs. Training a large model or serving millions of requests is only practical because GPUs can do an enormous amount of simple arithmetic at once. As an infrastructure engineer, you will size GPU clusters, debug out-of-memory errors, and explain why a bill is so high. All of that starts with a simple mental model of what a GPU is.

## CPU vs GPU: Two Different Bets

A CPU is built to finish **one task as fast as possible**. A GPU is built to finish **a huge number of small tasks at the same time**.

Think of a CPU as a few expert chefs who can cook anything, and a GPU as a thousand line cooks who each chop one vegetable. For a complicated recipe, you want the experts. For chopping a million carrots, you want the crowd.

<figure class="viz">
<svg viewBox="0 0 340 180" role="img" aria-hidden="true"><text class="t" x="80" y="20" text-anchor="middle">CPU</text><text class="ta" x="260" y="20" text-anchor="middle">GPU</text><rect class="g" x="30" y="34" width="40" height="40" rx="5"/><rect class="g" x="76" y="34" width="40" height="40" rx="5"/><rect class="g" x="30" y="80" width="40" height="40" rx="5"/><rect class="g" x="76" y="80" width="40" height="40" rx="5"/><text class="s" x="80" y="140" text-anchor="middle">~16 strong cores</text><rect class="a" x="200" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="34" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="46" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="58" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="70" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="82" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="94" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="106" width="9" height="9" rx="1.5"/><rect class="a" x="200" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="212" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="224" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="236" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="248" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="260" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="272" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="284" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="296" y="118" width="9" height="9" rx="1.5"/><rect class="a" x="308" y="118" width="9" height="9" rx="1.5"/><text class="s" x="260" y="140" text-anchor="middle">10,000+ small cores</text><line class="gl" x1="170" y1="30" x2="170" y2="150"/><text class="t" x="80" y="168" text-anchor="middle">One task, fast</text><text class="ta" x="260" y="168" text-anchor="middle">The whole pile, fast</text></svg>
<figcaption>A CPU is a few strong workers. A GPU is a huge crowd of simple ones.</figcaption>
</figure>

| | CPU | GPU |
|---|---|---|
| Cores | 4 to 64 powerful | Thousands of simpler |
| Optimized for | Latency (one task, fast) | Throughput (many tasks, together) |
| Memory | System RAM, 32-512 GB, about 100 GB/s | VRAM, 24-141 GB, 1-4 TB/s |
| Best at | Complex logic, branching | Repeating the same math on big data |

## Why Neural Networks Love GPUs

Training and inference boil down to **matrix multiplication**: the same multiply-and-add, repeated across millions of numbers, with no dependence between most of them. That is exactly what a GPU is built for.

<figure class="viz">
<svg viewBox="0 0 340 190" role="img" aria-hidden="true"><text class="t" x="85" y="18" text-anchor="middle">CPU</text><text class="ta" x="255" y="18" text-anchor="middle">GPU</text><rect class="g" x="37" y="30" width="13" height="13" rx="2"/><rect class="a" x="207" y="30" width="13" height="13" rx="2"/><rect class="g" x="53" y="30" width="13" height="13" rx="2"/><rect class="a" x="223" y="30" width="13" height="13" rx="2"/><rect class="g" x="69" y="30" width="13" height="13" rx="2"/><rect class="a" x="239" y="30" width="13" height="13" rx="2"/><rect class="g" x="85" y="30" width="13" height="13" rx="2"/><rect class="a" x="255" y="30" width="13" height="13" rx="2"/><rect class="g" x="101" y="30" width="13" height="13" rx="2"/><rect class="a" x="271" y="30" width="13" height="13" rx="2"/><rect class="g" x="117" y="30" width="13" height="13" rx="2"/><rect class="a" x="287" y="30" width="13" height="13" rx="2"/><rect class="g" x="133" y="30" width="13" height="13" rx="2"/><rect class="a" x="303" y="30" width="13" height="13" rx="2"/><rect class="g" x="149" y="30" width="13" height="13" rx="2"/><rect class="a" x="319" y="30" width="13" height="13" rx="2"/><rect class="g" x="37" y="46" width="13" height="13" rx="2"/><rect class="a" x="207" y="46" width="13" height="13" rx="2"/><rect class="g" x="53" y="46" width="13" height="13" rx="2"/><rect class="a" x="223" y="46" width="13" height="13" rx="2"/><rect class="g" x="69" y="46" width="13" height="13" rx="2"/><rect class="a" x="239" y="46" width="13" height="13" rx="2"/><rect class="g" x="85" y="46" width="13" height="13" rx="2"/><rect class="a" x="255" y="46" width="13" height="13" rx="2"/><rect class="g" x="101" y="46" width="13" height="13" rx="2"/><rect class="a" x="271" y="46" width="13" height="13" rx="2"/><rect class="g" x="117" y="46" width="13" height="13" rx="2"/><rect class="a" x="287" y="46" width="13" height="13" rx="2"/><rect class="g" x="133" y="46" width="13" height="13" rx="2"/><rect class="a" x="303" y="46" width="13" height="13" rx="2"/><rect class="g" x="149" y="46" width="13" height="13" rx="2"/><rect class="a" x="319" y="46" width="13" height="13" rx="2"/><rect class="g" x="37" y="62" width="13" height="13" rx="2"/><rect class="a" x="207" y="62" width="13" height="13" rx="2"/><rect class="g" x="53" y="62" width="13" height="13" rx="2"/><rect class="a" x="223" y="62" width="13" height="13" rx="2"/><rect class="g" x="69" y="62" width="13" height="13" rx="2"/><rect class="a" x="239" y="62" width="13" height="13" rx="2"/><rect class="a" x="85" y="62" width="13" height="13" rx="2"/><rect class="a" x="255" y="62" width="13" height="13" rx="2"/><rect class="g" x="101" y="62" width="13" height="13" rx="2"/><rect class="a" x="271" y="62" width="13" height="13" rx="2"/><rect class="g" x="117" y="62" width="13" height="13" rx="2"/><rect class="a" x="287" y="62" width="13" height="13" rx="2"/><rect class="g" x="133" y="62" width="13" height="13" rx="2"/><rect class="a" x="303" y="62" width="13" height="13" rx="2"/><rect class="g" x="149" y="62" width="13" height="13" rx="2"/><rect class="a" x="319" y="62" width="13" height="13" rx="2"/><rect class="g" x="37" y="78" width="13" height="13" rx="2"/><rect class="a" x="207" y="78" width="13" height="13" rx="2"/><rect class="g" x="53" y="78" width="13" height="13" rx="2"/><rect class="a" x="223" y="78" width="13" height="13" rx="2"/><rect class="g" x="69" y="78" width="13" height="13" rx="2"/><rect class="a" x="239" y="78" width="13" height="13" rx="2"/><rect class="g" x="85" y="78" width="13" height="13" rx="2"/><rect class="a" x="255" y="78" width="13" height="13" rx="2"/><rect class="g" x="101" y="78" width="13" height="13" rx="2"/><rect class="a" x="271" y="78" width="13" height="13" rx="2"/><rect class="g" x="117" y="78" width="13" height="13" rx="2"/><rect class="a" x="287" y="78" width="13" height="13" rx="2"/><rect class="g" x="133" y="78" width="13" height="13" rx="2"/><rect class="a" x="303" y="78" width="13" height="13" rx="2"/><rect class="g" x="149" y="78" width="13" height="13" rx="2"/><rect class="a" x="319" y="78" width="13" height="13" rx="2"/><rect class="g" x="37" y="94" width="13" height="13" rx="2"/><rect class="a" x="207" y="94" width="13" height="13" rx="2"/><rect class="g" x="53" y="94" width="13" height="13" rx="2"/><rect class="a" x="223" y="94" width="13" height="13" rx="2"/><rect class="g" x="69" y="94" width="13" height="13" rx="2"/><rect class="a" x="239" y="94" width="13" height="13" rx="2"/><rect class="g" x="85" y="94" width="13" height="13" rx="2"/><rect class="a" x="255" y="94" width="13" height="13" rx="2"/><rect class="g" x="101" y="94" width="13" height="13" rx="2"/><rect class="a" x="271" y="94" width="13" height="13" rx="2"/><rect class="g" x="117" y="94" width="13" height="13" rx="2"/><rect class="a" x="287" y="94" width="13" height="13" rx="2"/><rect class="g" x="133" y="94" width="13" height="13" rx="2"/><rect class="a" x="303" y="94" width="13" height="13" rx="2"/><rect class="g" x="149" y="94" width="13" height="13" rx="2"/><rect class="a" x="319" y="94" width="13" height="13" rx="2"/><rect class="g" x="37" y="110" width="13" height="13" rx="2"/><rect class="a" x="207" y="110" width="13" height="13" rx="2"/><rect class="g" x="53" y="110" width="13" height="13" rx="2"/><rect class="a" x="223" y="110" width="13" height="13" rx="2"/><rect class="g" x="69" y="110" width="13" height="13" rx="2"/><rect class="a" x="239" y="110" width="13" height="13" rx="2"/><rect class="g" x="85" y="110" width="13" height="13" rx="2"/><rect class="a" x="255" y="110" width="13" height="13" rx="2"/><rect class="g" x="101" y="110" width="13" height="13" rx="2"/><rect class="a" x="271" y="110" width="13" height="13" rx="2"/><rect class="g" x="117" y="110" width="13" height="13" rx="2"/><rect class="a" x="287" y="110" width="13" height="13" rx="2"/><rect class="g" x="133" y="110" width="13" height="13" rx="2"/><rect class="a" x="303" y="110" width="13" height="13" rx="2"/><rect class="g" x="149" y="110" width="13" height="13" rx="2"/><rect class="a" x="319" y="110" width="13" height="13" rx="2"/><rect class="g" x="37" y="126" width="13" height="13" rx="2"/><rect class="a" x="207" y="126" width="13" height="13" rx="2"/><rect class="g" x="53" y="126" width="13" height="13" rx="2"/><rect class="a" x="223" y="126" width="13" height="13" rx="2"/><rect class="g" x="69" y="126" width="13" height="13" rx="2"/><rect class="a" x="239" y="126" width="13" height="13" rx="2"/><rect class="g" x="85" y="126" width="13" height="13" rx="2"/><rect class="a" x="255" y="126" width="13" height="13" rx="2"/><rect class="g" x="101" y="126" width="13" height="13" rx="2"/><rect class="a" x="271" y="126" width="13" height="13" rx="2"/><rect class="g" x="117" y="126" width="13" height="13" rx="2"/><rect class="a" x="287" y="126" width="13" height="13" rx="2"/><rect class="g" x="133" y="126" width="13" height="13" rx="2"/><rect class="a" x="303" y="126" width="13" height="13" rx="2"/><rect class="g" x="149" y="126" width="13" height="13" rx="2"/><rect class="a" x="319" y="126" width="13" height="13" rx="2"/><rect class="g" x="37" y="142" width="13" height="13" rx="2"/><rect class="a" x="207" y="142" width="13" height="13" rx="2"/><rect class="g" x="53" y="142" width="13" height="13" rx="2"/><rect class="a" x="223" y="142" width="13" height="13" rx="2"/><rect class="g" x="69" y="142" width="13" height="13" rx="2"/><rect class="a" x="239" y="142" width="13" height="13" rx="2"/><rect class="g" x="85" y="142" width="13" height="13" rx="2"/><rect class="a" x="255" y="142" width="13" height="13" rx="2"/><rect class="g" x="101" y="142" width="13" height="13" rx="2"/><rect class="a" x="271" y="142" width="13" height="13" rx="2"/><rect class="g" x="117" y="142" width="13" height="13" rx="2"/><rect class="a" x="287" y="142" width="13" height="13" rx="2"/><rect class="g" x="133" y="142" width="13" height="13" rx="2"/><rect class="a" x="303" y="142" width="13" height="13" rx="2"/><rect class="g" x="149" y="142" width="13" height="13" rx="2"/><rect class="a" x="319" y="142" width="13" height="13" rx="2"/><text class="s" x="85" y="175" text-anchor="middle">a few cells at a time</text><text class="ta" x="255" y="175" text-anchor="middle">every cell at once</text></svg>
<figcaption>Each cell of a matrix product is independent, so a GPU computes them all in parallel.</figcaption>
</figure>

GPUs run this with **SIMT** (Single Instruction, Multiple Threads): one instruction, thousands of threads, each working on a different piece of data.

```python
# Same operation on every element: perfect for a GPU
c = a + b          # one thread per element, all running together
```

## Inside a GPU

A GPU is organized as a hierarchy. You do not need to memorize it, just know the roles.

<figure class="viz">
<svg viewBox="0 0 340 208" role="img" aria-hidden="true"><text class="t" x="170" y="16" text-anchor="middle">One GPU</text><rect class="g" x="20" y="26" width="300" height="26" rx="5"/><text class="s" x="170" y="43" text-anchor="middle">VRAM (HBM): the model lives here</text><rect class="g" x="20" y="58" width="300" height="22" rx="5"/><text class="s" x="170" y="73" text-anchor="middle">L2 cache</text><rect class="g" x="20" y="88" width="70" height="92" rx="6"/><rect class="a" x="96" y="88" width="70" height="92" rx="6"/><rect class="g" x="172" y="88" width="70" height="92" rx="6"/><rect class="g" x="248" y="88" width="70" height="92" rx="6"/><text class="t" x="55" y="102" text-anchor="middle">SM</text><text class="ta" x="131" y="102" text-anchor="middle">SM</text><text class="t" x="207" y="102" text-anchor="middle">SM</text><text class="t" x="283" y="102" text-anchor="middle">SM</text><rect class="g" x="30" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="40" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="50" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="30" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="40" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="50" y="120" width="7" height="7" rx="1.5"/><rect class="a" x="106" y="110" width="7" height="7" rx="1.5"/><rect class="a" x="116" y="110" width="7" height="7" rx="1.5"/><rect class="a" x="126" y="110" width="7" height="7" rx="1.5"/><rect class="a" x="106" y="120" width="7" height="7" rx="1.5"/><rect class="a" x="116" y="120" width="7" height="7" rx="1.5"/><rect class="a" x="126" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="182" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="192" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="202" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="182" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="192" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="202" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="258" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="268" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="278" y="110" width="7" height="7" rx="1.5"/><rect class="g" x="258" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="268" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="278" y="120" width="7" height="7" rx="1.5"/><rect class="g" x="30" y="136" width="50" height="18" rx="3"/><rect class="a" x="106" y="136" width="50" height="18" rx="3"/><rect class="g" x="182" y="136" width="50" height="18" rx="3"/><rect class="g" x="258" y="136" width="50" height="18" rx="3"/><text class="ta" x="131" y="148" text-anchor="middle">Tensor</text><text class="s" x="55" y="148" text-anchor="middle">Tensor</text><text class="s" x="207" y="148" text-anchor="middle">Tensor</text><text class="s" x="283" y="148" text-anchor="middle">Tensor</text><text class="s" x="55" y="168" text-anchor="middle">shared mem</text><text class="s" x="131" y="168" text-anchor="middle">shared mem</text><text class="s" x="207" y="168" text-anchor="middle">shared mem</text><text class="s" x="283" y="168" text-anchor="middle">shared mem</text><text class="s" x="170" y="198" text-anchor="middle">Small dots = CUDA cores</text></svg>
<figcaption>Many SMs, each with CUDA cores, Tensor Cores and fast local memory, all fed from VRAM.</figcaption>
</figure>

- **SM (Streaming Multiprocessor):** the GPU's unit of work. A modern data-center GPU has over a hundred.
- **CUDA cores:** flexible cores for general floating-point and integer math.
- **Tensor Cores:** specialized units that multiply small matrices in a single step, in FP16, BF16, FP8, or INT8. This is where most AI speed comes from: often 5-10x faster than CUDA cores for matrix math.
- **VRAM:** the GPU's own memory. Your model, activations, and (when training) gradients and optimizer state all have to fit here.

### Memory: closer is faster, but smaller

<figure class="viz">
<svg viewBox="0 0 340 186" role="img" aria-hidden="true"><text class="s" x="20" y="14" text-anchor="start">Bar length = how much it holds</text><text class="ta" x="20" y="41" text-anchor="start">Registers</text><rect class="a" x="116" y="26" width="20" height="22" rx="4"/><text class="ta" x="144" y="41" text-anchor="start">tiny, fastest</text><text class="t" x="20" y="75" text-anchor="start">Shared mem</text><rect class="g" x="116" y="60" width="44" height="22" rx="4"/><text class="s" x="168" y="75" text-anchor="start">KBs</text><text class="t" x="20" y="109" text-anchor="start">L2 cache</text><rect class="g" x="116" y="94" width="70" height="22" rx="4"/><text class="s" x="194" y="109" text-anchor="start">tens of MB</text><text class="t" x="20" y="143" text-anchor="start">VRAM</text><rect class="g" x="116" y="128" width="100" height="22" rx="4"/><text class="s" x="224" y="143" text-anchor="start">24-180 GB, slowest</text><text class="s" x="170" y="176" text-anchor="middle">Closer to the cores = faster, but smaller</text></svg>
<figcaption>Registers are tiny and instant. VRAM is huge but slowest. Keeping data close is the whole game.</figcaption>
</figure>

Many AI workloads are limited by **how fast data moves**, not by how fast the math runs. That is why memory bandwidth is as important as raw compute.

## Choosing GPU or CPU

<figure class="viz">
<svg viewBox="0 0 340 180" role="img" aria-hidden="true"><text class="ta" x="88" y="18" text-anchor="middle">Use a GPU</text><text class="t" x="252" y="18" text-anchor="middle">Use a CPU</text><rect class="a" x="14" y="32" width="148" height="28" rx="14"/><text class="t" x="88" y="50" text-anchor="middle">Training models</text><rect class="a" x="14" y="68" width="148" height="28" rx="14"/><text class="t" x="88" y="86" text-anchor="middle">LLM inference</text><rect class="a" x="14" y="104" width="148" height="28" rx="14"/><text class="t" x="88" y="122" text-anchor="middle">Big batches</text><rect class="a" x="14" y="140" width="148" height="28" rx="14"/><text class="t" x="88" y="158" text-anchor="middle">Matrix-heavy work</text><rect class="g" x="178" y="32" width="148" height="28" rx="14"/><text class="s" x="252" y="50" text-anchor="middle">Data prep and I/O</text><rect class="g" x="178" y="68" width="148" height="28" rx="14"/><text class="s" x="252" y="86" text-anchor="middle">Tiny models</text><rect class="g" x="178" y="104" width="148" height="28" rx="14"/><text class="s" x="252" y="122" text-anchor="middle">Branchy logic</text><rect class="g" x="178" y="140" width="148" height="28" rx="14"/><text class="s" x="252" y="158" text-anchor="middle">Orchestration</text><line class="gl" x1="170" y1="30" x2="170" y2="170"/></svg>
<figcaption>Rule of thumb: GPUs for the heavy math, CPUs for everything around it.</figcaption>
</figure>

Rule of thumb: **GPUs for training and heavy inference, CPUs for data prep, glue code, and light workloads.** A GPU sitting idle is the most expensive mistake in AI infrastructure.

## Specs That Actually Matter

| Spec | Why it matters | Quick guide |
|---|---|---|
| **VRAM** | Decides what model fits | Rough size in GB = parameters (billions) x bytes per parameter. A 7B model in FP16 is about 14 GB, plus working memory |
| **Memory bandwidth** | Limits how fast weights stream in, which caps inference speed | HBM (A100, H100) is several times faster than GDDR |
| **Compute (TFLOPS)** | Peak math speed, mainly for training | Compare at the precision you will actually use |
| **Interconnect** | Multi-GPU training speed | NVLink is far faster than PCIe |
| **Cost** | Cloud price per hour, or purchase price | Compare cost per useful result, not per hour |

A few GPUs you will meet:

| GPU | VRAM | Typical use |
|---|---|---|
| RTX 4090 | 24 GB | Local dev, small fine-tunes |
| L4 | 24 GB | Cost-efficient inference |
| A100 | 40 / 80 GB | Training and inference workhorse |
| H100 | 80 GB | Large-scale training and serving |
| H200 / B200 | 141 / 180 GB | Largest models, highest bandwidth |

## Checking Your GPU

```bash
nvidia-smi          # driver, GPU model, memory used, utilization, temperature
```

```python
import torch

print(torch.cuda.is_available())             # True if PyTorch can see a GPU
print(torch.cuda.get_device_name(0))         # e.g. "NVIDIA A100-SXM4-80GB"
free, total = torch.cuda.mem_get_info()
print(f"{free/1e9:.1f} GB free of {total/1e9:.1f} GB")

x = torch.randn(4096, 4096, device="cuda")   # create a tensor directly on the GPU
y = x @ x                                    # runs on the GPU
```

## Three Problems You Will Hit

Most GPU headaches are one of these three. Spot them by the symptom.

### 1. Out of memory

<figure class="viz">
<svg viewBox="0 0 340 108" role="img" aria-hidden="true"><rect class="g" x="20" y="34" width="55" height="36"/><text class="s" x="47.5" y="56" text-anchor="middle">Weights</text><rect class="g" x="75" y="34" width="64" height="36"/><text class="s" x="107.0" y="56" text-anchor="middle">Activ.</text><rect class="g" x="139" y="34" width="55" height="36"/><text class="s" x="166.5" y="56" text-anchor="middle">Gradients</text><rect class="g" x="194" y="34" width="56" height="36"/><text class="s" x="222.0" y="56" text-anchor="middle">Optimizer</text><rect class="a" x="250" y="34" width="60" height="36"/><text class="ta" x="280.0" y="56" text-anchor="middle">Overflow</text><line x1="250" y1="26" x2="250" y2="78" stroke="#f0a020" stroke-width="2" stroke-dasharray="4 3"/><text class="ta" x="250" y="22" text-anchor="middle">VRAM limit</text><text class="t" x="135" y="98" text-anchor="middle">Fits: training runs</text><text class="ta" x="280" y="98" text-anchor="middle">Crash</text></svg>
<figcaption>Weights, activations, gradients and optimizer state all share one VRAM budget. Add up to more than the limit and you get CUDA out of memory.</figcaption>
</figure>

- **Symptom:** the job crashes with `CUDA out of memory`.
- **Cause:** weights, activations, gradients and optimizer state share one VRAM budget, and the total is too big.
- **Fix:** smaller batch, then mixed precision (FP16/BF16), then gradient checkpointing.

### 2. GPU sits idle

- **Symptom:** `nvidia-smi` shows low utilization and training feels slow.
- **Cause:** the GPU finishes fast and waits for the next batch, like a chef waiting for ingredients.
- **Fix:** more loader workers and pinned memory.

```python
loader = DataLoader(ds, batch_size=64, num_workers=8, pin_memory=True)
```

### 3. Slow transfers

- **Symptom:** lots of time in `.to("cuda")` and `.cpu()`.
- **Cause:** data travels over **PCIe**, the slot that links CPU and GPU. It is about 50x slower than the GPU's own memory.
- **Fix:** copy data to the GPU once and keep it there.

<figure class="viz">
<svg viewBox="0 0 340 220" role="img" aria-hidden="true"><rect class="g" x="90" y="8" width="160" height="30" rx="6"/><text class="t" x="170" y="28" text-anchor="middle">CPU RAM</text><rect class="a" x="168" y="38" width="4" height="56" rx="2"/><text class="ta" x="190" y="62" text-anchor="start">PCIe: ~64 GB/s</text><text class="s" x="190" y="76" text-anchor="start">narrow pipe, the slow hop</text><rect class="a" x="90" y="94" width="160" height="30" rx="6"/><text class="ta" x="170" y="114" text-anchor="middle">GPU VRAM</text><rect class="g" x="150" y="124" width="40" height="56" rx="3"/><text class="t" x="202" y="148" text-anchor="start">~3,350 GB/s</text><text class="s" x="202" y="162" text-anchor="start">wide pipe, ~50x faster</text><rect class="g" x="90" y="180" width="160" height="30" rx="6"/><text class="t" x="170" y="200" text-anchor="middle">GPU cores</text></svg>
<figcaption>Data crosses a narrow pipe (PCIe) to reach the GPU. Once it is in VRAM, the cores read it about 50x faster. So copy data over once, then keep it there.</figcaption>
</figure>

## Summary

- GPUs trade single-thread speed for **massive parallelism**, which is what matrix-heavy AI needs.
- A GPU is many **SMs**, each with **CUDA cores**, **Tensor Cores**, and fast local memory, all backed by large **VRAM**.
- **VRAM size and bandwidth** usually decide what you can run and how fast, before raw compute does.
- Use GPUs for training and heavy inference; keep data prep and light work on CPUs.
- Keep the GPU busy: feed it data fast and avoid needless CPU-GPU copies.

## Further Reading

- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [PyTorch CUDA Semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA Deep Learning Performance Guide](https://docs.nvidia.com/deeplearning/performance/index.html)

## Next Steps

Next, **CUDA Programming Fundamentals**: how GPU code is written, and what PyTorch is doing under the hood.
