# Lesson 07: Model Parallelism: FSDP, Tensor and Pipeline

## Learning Objectives

By the end of this lesson, you will be able to:

1. Tell when a model really needs to be split
2. Explain how FSDP and ZeRO share the training memory
3. Split one matrix over two GPUs, by columns and by rows
4. Explain a pipeline, and work out how much time it wastes
5. Choose the right way to split for a given model and cluster

## Introduction

In lesson 06 every GPU had a full copy of the model. That stops working when one copy doesn't fit. Now the GPUs have to **share the model itself**. This is called **model parallelism**.

Remember the team that marks exam papers. The marking guide is now so thick that nobody can carry all of it. So the team has to split the guide.

- **What it is:** several GPUs that together hold one model.
- **Why it matters:** without it, nobody could train the large language models you know.
- **How it came about:** Google's GPipe (2018) cut models between layers. NVIDIA's Megatron-LM (2019) cut inside the layers. Microsoft's ZeRO (2019) shared the training memory. PyTorch's version of ZeRO is called **FSDP**.
- **What it can't do:** come for free. Split models have to talk much more, so they need fast connections.

**Three ways to share the guide**

| Way | In the marking team | What each GPU holds |
|---|---|---|
| **FSDP / ZeRO** | everyone keeps a few pages, and borrows the rest page by page | a slice of everything, and the full layer only while it works on it |
| **Tensor parallelism** | everyone holds a part of *every* page | a slice of every layer |
| **Pipeline parallelism** | everyone holds some chapters, and papers move from person to person | some whole layers |

**The big picture** (what we do in this lesson):

1. Check that you really need it.
2. Learn FSDP first, because it is the easiest.
3. Learn the two other ways: tensor and pipeline.
4. Combine them, and learn how to choose.

## Do You Need to Split the Model?

Splitting makes everything harder: the code, the checkpoints and the debugging. So first do the sum from [lesson 04](04-gpu-memory-management.md#what-fills-gpu-memory): **16 bytes per parameter** to train with Adam, plus the activations.

**Worked example: three models on 80 GB GPUs**

| Model | Fixed training memory | Fits on one? | What to do |
|---|---|---|---|
| 1 billion | 1 x 16 = 16 GB | yes | DDP, if you want more speed |
| 8 billion | 8 x 16 = **128 GB** | no | at least 2 GPUs, just to hold it |
| 70 billion | 70 x 16 = **1,120 GB** | no | at least 14 GPUs, so 2 computers |

**Before you split, ask**

1. Do you have to train *all* the weights? With LoRA you train under 1% of them, and an 8B model fits on one GPU.
2. Are the *activations* too big, not the weights? Then use checkpointing and a smaller batch.
3. Is there a bigger GPU? One big GPU is simpler than two small ones.
4. Three times no? Then split. Start with FSDP.

**Why this matters to you**

- "Out of memory" doesn't always mean "split the model". Find out *what* is too big first.
- "At least 14 GPUs" means that it just fits, with no room for activations. Plan for more.

## FSDP and ZeRO: Share the Training Memory

With DDP, eight GPUs hold eight copies of the same weights, the same gradients and the same Adam notes. That is a lot of repetition. **FSDP** (Fully Sharded Data Parallel) removes it: each GPU owns only one slice of everything. A slice is called a **shard**.

<figure class="viz">
<svg viewBox="0 0 340 160" role="img" aria-hidden="true"><text class="s" x="120" y="14" text-anchor="middle">layer 1</text><text class="s" x="260" y="14" text-anchor="middle">layer 2</text><text class="s" x="4" y="37">GPU 0</text><rect class="g" x="60" y="22" width="28" height="22"/><text class="t" x="74.0" y="37.0" text-anchor="middle">a</text><rect class="g" x="90" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="120" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="150" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="200" y="22" width="28" height="22"/><text class="t" x="214.0" y="37.0" text-anchor="middle">a</text><rect class="g" x="230" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="260" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="290" y="22" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="4" y="63">GPU 1</text><rect class="g" x="60" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="90" y="48" width="28" height="22"/><text class="t" x="104.0" y="63.0" text-anchor="middle">b</text><rect class="g" x="120" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="150" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="200" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="48" width="28" height="22"/><text class="t" x="244.0" y="63.0" text-anchor="middle">b</text><rect class="g" x="260" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="290" y="48" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="4" y="89">GPU 2</text><rect class="g" x="60" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="90" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="120" y="74" width="28" height="22"/><text class="t" x="134.0" y="89.0" text-anchor="middle">c</text><rect class="g" x="150" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="200" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="260" y="74" width="28" height="22"/><text class="t" x="274.0" y="89.0" text-anchor="middle">c</text><rect class="g" x="290" y="74" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="4" y="115">GPU 3</text><rect class="g" x="60" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="90" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="120" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="150" y="100" width="28" height="22"/><text class="t" x="164.0" y="115.0" text-anchor="middle">d</text><rect class="g" x="200" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="260" y="100" width="28" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="290" y="100" width="28" height="22"/><text class="t" x="304.0" y="115.0" text-anchor="middle">d</text><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="60" y="22" width="28" height="22"/><text class="ta" x="74.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="200" y="22" width="28" height="22"/><text class="ta" x="214.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="90" y="48" width="28" height="22"/><text class="ta" x="104.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="230" y="48" width="28" height="22"/><text class="ta" x="244.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="120" y="74" width="28" height="22"/><text class="ta" x="134.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="260" y="74" width="28" height="22"/><text class="ta" x="274.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="150" y="100" width="28" height="22"/><text class="ta" x="164.0" y="115.0" text-anchor="middle">d</text><rect class="a" x="290" y="100" width="28" height="22"/><text class="ta" x="304.0" y="115.0" text-anchor="middle">d</text><text class="ta" x="170" y="152" text-anchor="middle">1. Each GPU owns a quarter of each layer</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="60" y="22" width="28" height="22"/><text class="ta" x="74.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="90" y="22" width="28" height="22"/><text class="ta" x="104.0" y="37.0" text-anchor="middle">b</text><rect class="a" x="120" y="22" width="28" height="22"/><text class="ta" x="134.0" y="37.0" text-anchor="middle">c</text><rect class="a" x="150" y="22" width="28" height="22"/><text class="ta" x="164.0" y="37.0" text-anchor="middle">d</text><rect class="a" x="60" y="48" width="28" height="22"/><text class="ta" x="74.0" y="63.0" text-anchor="middle">a</text><rect class="a" x="90" y="48" width="28" height="22"/><text class="ta" x="104.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="120" y="48" width="28" height="22"/><text class="ta" x="134.0" y="63.0" text-anchor="middle">c</text><rect class="a" x="150" y="48" width="28" height="22"/><text class="ta" x="164.0" y="63.0" text-anchor="middle">d</text><rect class="a" x="60" y="74" width="28" height="22"/><text class="ta" x="74.0" y="89.0" text-anchor="middle">a</text><rect class="a" x="90" y="74" width="28" height="22"/><text class="ta" x="104.0" y="89.0" text-anchor="middle">b</text><rect class="a" x="120" y="74" width="28" height="22"/><text class="ta" x="134.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="150" y="74" width="28" height="22"/><text class="ta" x="164.0" y="89.0" text-anchor="middle">d</text><rect class="a" x="60" y="100" width="28" height="22"/><text class="ta" x="74.0" y="115.0" text-anchor="middle">a</text><rect class="a" x="90" y="100" width="28" height="22"/><text class="ta" x="104.0" y="115.0" text-anchor="middle">b</text><rect class="a" x="120" y="100" width="28" height="22"/><text class="ta" x="134.0" y="115.0" text-anchor="middle">c</text><rect class="a" x="150" y="100" width="28" height="22"/><text class="ta" x="164.0" y="115.0" text-anchor="middle">d</text><text class="ta" x="170" y="152" text-anchor="middle">2. Collect: everyone gets all of layer 1</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="60" y="22" width="28" height="22"/><text class="ta" x="74.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="90" y="22" width="28" height="22"/><text class="ta" x="104.0" y="37.0" text-anchor="middle">b</text><rect class="a" x="120" y="22" width="28" height="22"/><text class="ta" x="134.0" y="37.0" text-anchor="middle">c</text><rect class="a" x="150" y="22" width="28" height="22"/><text class="ta" x="164.0" y="37.0" text-anchor="middle">d</text><rect class="a" x="60" y="48" width="28" height="22"/><text class="ta" x="74.0" y="63.0" text-anchor="middle">a</text><rect class="a" x="90" y="48" width="28" height="22"/><text class="ta" x="104.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="120" y="48" width="28" height="22"/><text class="ta" x="134.0" y="63.0" text-anchor="middle">c</text><rect class="a" x="150" y="48" width="28" height="22"/><text class="ta" x="164.0" y="63.0" text-anchor="middle">d</text><rect class="a" x="60" y="74" width="28" height="22"/><text class="ta" x="74.0" y="89.0" text-anchor="middle">a</text><rect class="a" x="90" y="74" width="28" height="22"/><text class="ta" x="104.0" y="89.0" text-anchor="middle">b</text><rect class="a" x="120" y="74" width="28" height="22"/><text class="ta" x="134.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="150" y="74" width="28" height="22"/><text class="ta" x="164.0" y="89.0" text-anchor="middle">d</text><rect class="a" x="60" y="100" width="28" height="22"/><text class="ta" x="74.0" y="115.0" text-anchor="middle">a</text><rect class="a" x="90" y="100" width="28" height="22"/><text class="ta" x="104.0" y="115.0" text-anchor="middle">b</text><rect class="a" x="120" y="100" width="28" height="22"/><text class="ta" x="134.0" y="115.0" text-anchor="middle">c</text><rect class="a" x="150" y="100" width="28" height="22"/><text class="ta" x="164.0" y="115.0" text-anchor="middle">d</text><text class="ta" x="170" y="152" text-anchor="middle">3. Compute layer 1 on every GPU</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="60" y="22" width="28" height="22"/><text class="ta" x="74.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="90" y="48" width="28" height="22"/><text class="ta" x="104.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="120" y="74" width="28" height="22"/><text class="ta" x="134.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="150" y="100" width="28" height="22"/><text class="ta" x="164.0" y="115.0" text-anchor="middle">d</text><text class="ta" x="170" y="152" text-anchor="middle">4. Drop the borrowed pieces again</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="200" y="22" width="28" height="22"/><text class="ta" x="214.0" y="37.0" text-anchor="middle">a</text><rect class="a" x="230" y="22" width="28" height="22"/><text class="ta" x="244.0" y="37.0" text-anchor="middle">b</text><rect class="a" x="260" y="22" width="28" height="22"/><text class="ta" x="274.0" y="37.0" text-anchor="middle">c</text><rect class="a" x="290" y="22" width="28" height="22"/><text class="ta" x="304.0" y="37.0" text-anchor="middle">d</text><rect class="a" x="200" y="48" width="28" height="22"/><text class="ta" x="214.0" y="63.0" text-anchor="middle">a</text><rect class="a" x="230" y="48" width="28" height="22"/><text class="ta" x="244.0" y="63.0" text-anchor="middle">b</text><rect class="a" x="260" y="48" width="28" height="22"/><text class="ta" x="274.0" y="63.0" text-anchor="middle">c</text><rect class="a" x="290" y="48" width="28" height="22"/><text class="ta" x="304.0" y="63.0" text-anchor="middle">d</text><rect class="a" x="200" y="74" width="28" height="22"/><text class="ta" x="214.0" y="89.0" text-anchor="middle">a</text><rect class="a" x="230" y="74" width="28" height="22"/><text class="ta" x="244.0" y="89.0" text-anchor="middle">b</text><rect class="a" x="260" y="74" width="28" height="22"/><text class="ta" x="274.0" y="89.0" text-anchor="middle">c</text><rect class="a" x="290" y="74" width="28" height="22"/><text class="ta" x="304.0" y="89.0" text-anchor="middle">d</text><rect class="a" x="200" y="100" width="28" height="22"/><text class="ta" x="214.0" y="115.0" text-anchor="middle">a</text><rect class="a" x="230" y="100" width="28" height="22"/><text class="ta" x="244.0" y="115.0" text-anchor="middle">b</text><rect class="a" x="260" y="100" width="28" height="22"/><text class="ta" x="274.0" y="115.0" text-anchor="middle">c</text><rect class="a" x="290" y="100" width="28" height="22"/><text class="ta" x="304.0" y="115.0" text-anchor="middle">d</text><text class="ta" x="170" y="152" text-anchor="middle">5. The same for layer 2, and so on</text></g></svg>
<figcaption>FSDP on 4 GPUs. A dashed box is a piece that another GPU owns.</figcaption>
</figure>

- **What it is:** data parallelism, but with the memory shared out. Each GPU still trains on its own data.
- **Why it matters:** it is the easiest step after DDP. Your model code stays the same.
- **How it came about:** Microsoft called the idea ZeRO, "zero redundancy", and built it into DeepSpeed. PyTorch then added its own version, FSDP.
- **What it can't do:** make the activations smaller. Each GPU still keeps the activations for its own batch.

**The core idea, step by step** (follow the figure)

1. Every layer is cut into 4 slices. Each GPU owns one slice of each layer.
2. Time for layer 1? All GPUs send their slices round, so everyone has the whole layer for a moment.
3. Every GPU computes layer 1, with its own data.
4. Then it drops the slices it borrowed, and keeps only its own.
5. The same for layer 2, and so on. At any time, only one or two layers are complete.

**Worked example: an 8 billion model on 8 GPUs**

One copy in FP32 needs 32 GB of weights, 32 GB of gradients and 64 GB of Adam notes. ZeRO has three stages, and each one shares a bit more:

| | Weights | Gradients | Adam | Each GPU holds |
|---|---|---|---|---|
| DDP | 32 | 32 | 64 | **128 GB** |
| ZeRO stage 1: share Adam | 32 | 32 | 64 / 8 = 8 | **72 GB** |
| ZeRO stage 2: also gradients | 32 | 32 / 8 = 4 | 8 | **44 GB** |
| ZeRO stage 3 = FSDP: everything | 32 / 8 = 4 | 4 | 8 | **16 GB** |

So 128 GB becomes 128 / 8 = 16 GB, and the activations come on top.

**What does it cost?** The GPUs have to send the *weights* round too, not only the gradients. Per step, each GPU receives about three times the model: once for the forward pass, once for the backward pass, and once for the gradients. In BF16 that is 3 x 16 GB x 7/8 = 42 GB. Over NVLink (300 GB/s) it takes 0.14 seconds. Over a 50 GB/s network it takes 0.84 seconds.

**Why this matters to you**

- FSDP is great inside one computer. Across many computers it depends on the network.
- Some fixes from lesson 04 still help: use FSDP *together with* BF16 and checkpointing.

### Use It

```python
from torch.distributed.fsdp import fully_shard

# after init_process_group, as with DDP
model = Model().to(device)
for block in model.blocks:  # each block...
    fully_shard(block)
fully_shard(model)          # ...then the rest

# create the optimizer after sharding!
optimizer = torch.optim.AdamW(
    model.parameters())
```

The training loop is the same as with DDP: sampler, forward, backward, step. Two things to remember:

1. Shard the **blocks** first, then the whole model. Each block is collected and dropped as one unit. If you shard only the whole model, everything is collected at once, and you save much less.
2. Create the optimizer **after** sharding. Otherwise it points to the old, full weights.

For a very large model, even one full copy at the start doesn't fit. Then create it without memory (`with torch.device("meta")`), shard it, and load the weights after that.

In older code you will see `FullyShardedDataParallel(model)`. That is the first version of FSDP. `fully_shard` is the newer one.

### Save It

No GPU has the full model, so "rank 0 saves" from lesson 06 doesn't work here. **Every** rank saves its own slices, and the tool keeps track of them:

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict \
    import get_state_dict, set_state_dict

def save(model, optimizer, path):
    m, o = get_state_dict(model, optimizer)
    dcp.save({"model": m, "optim": o},
             checkpoint_id=path)  # all ranks!

def load(model, optimizer, path):
    m, o = get_state_dict(model, optimizer)
    dcp.load({"model": m, "optim": o},
             checkpoint_id=path)  # fills m and o
    set_state_dict(model, optimizer,
                   model_state_dict=m,
                   optim_state_dict=o)
```

`path` is a folder, not a file, and all computers must be able to see it. You can even load it later with a different number of GPUs.

### The Same with DeepSpeed

Many projects use DeepSpeed instead. There you choose the stage in a settings file:

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 8,
  "bf16": { "enabled": true },
  "zero_optimization": { "stage": 3 }
}
```

FSDP and ZeRO stage 3 follow the same idea. Use the one that your project already uses. For something new in plain PyTorch, take FSDP.

## Tensor Parallelism: Cut Inside the Layer

A layer is mostly one big matrix multiplication. **Tensor parallelism** cuts that matrix, so each GPU does a part of the same multiplication at the same time.

<figure class="viz">
<svg viewBox="0 0 340 204" role="img" aria-hidden="true"><text class="s" x="40" y="28" text-anchor="middle">x</text><text class="s" x="170" y="28" text-anchor="middle">W, cut by columns</text><text class="s" x="170" y="136" text-anchor="middle">x times W</text><rect class="g" x="12" y="38" width="28" height="24"/><text class="t" x="26.0" y="54.0" text-anchor="middle">1</text><rect class="g" x="42" y="38" width="28" height="24"/><text class="t" x="56.0" y="54.0" text-anchor="middle">2</text><rect class="g" x="98" y="38" width="34" height="24"/><text class="t" x="115.0" y="54.0" text-anchor="middle">1</text><rect class="g" x="134" y="38" width="34" height="24"/><text class="t" x="151.0" y="54.0" text-anchor="middle">2</text><rect class="g" x="178" y="38" width="34" height="24"/><text class="t" x="195.0" y="54.0" text-anchor="middle">3</text><rect class="g" x="214" y="38" width="34" height="24"/><text class="t" x="231.0" y="54.0" text-anchor="middle">4</text><rect class="g" x="98" y="66" width="34" height="24"/><text class="t" x="115.0" y="82.0" text-anchor="middle">5</text><rect class="g" x="134" y="66" width="34" height="24"/><text class="t" x="151.0" y="82.0" text-anchor="middle">6</text><rect class="g" x="178" y="66" width="34" height="24"/><text class="t" x="195.0" y="82.0" text-anchor="middle">7</text><rect class="g" x="214" y="66" width="34" height="24"/><text class="t" x="231.0" y="82.0" text-anchor="middle">8</text><rect class="g" x="98" y="144" width="34" height="24"/><text class="t" x="115.0" y="160.0" text-anchor="middle">11</text><rect class="g" x="134" y="144" width="34" height="24"/><text class="t" x="151.0" y="160.0" text-anchor="middle">14</text><rect class="g" x="178" y="144" width="34" height="24"/><text class="t" x="195.0" y="160.0" text-anchor="middle">17</text><rect class="g" x="214" y="144" width="34" height="24"/><text class="t" x="231.0" y="160.0" text-anchor="middle">20</text><text class="s" x="134" y="110" text-anchor="middle">GPU 0</text><text class="s" x="214" y="110" text-anchor="middle">GPU 1</text><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="12" y="38" width="28" height="24"/><text class="ta" x="26.0" y="54.0" text-anchor="middle">1</text><rect class="a" x="42" y="38" width="28" height="24"/><text class="ta" x="56.0" y="54.0" text-anchor="middle">2</text><text class="ta" x="170" y="196" text-anchor="middle">1. Both GPUs get the same input x</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="98" y="38" width="34" height="24"/><text class="ta" x="115.0" y="54.0" text-anchor="middle">1</text><rect class="a" x="98" y="66" width="34" height="24"/><text class="ta" x="115.0" y="82.0" text-anchor="middle">5</text><rect class="a" x="134" y="38" width="34" height="24"/><text class="ta" x="151.0" y="54.0" text-anchor="middle">2</text><rect class="a" x="134" y="66" width="34" height="24"/><text class="ta" x="151.0" y="82.0" text-anchor="middle">6</text><text class="ta" x="170" y="196" text-anchor="middle">2. GPU 0 holds columns 1 and 2</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="178" y="38" width="34" height="24"/><text class="ta" x="195.0" y="54.0" text-anchor="middle">3</text><rect class="a" x="178" y="66" width="34" height="24"/><text class="ta" x="195.0" y="82.0" text-anchor="middle">7</text><rect class="a" x="214" y="38" width="34" height="24"/><text class="ta" x="231.0" y="54.0" text-anchor="middle">4</text><rect class="a" x="214" y="66" width="34" height="24"/><text class="ta" x="231.0" y="82.0" text-anchor="middle">8</text><text class="ta" x="170" y="196" text-anchor="middle">3. GPU 1 holds columns 3 and 4</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="98" y="144" width="34" height="24"/><text class="ta" x="115.0" y="160.0" text-anchor="middle">11</text><rect class="a" x="134" y="144" width="34" height="24"/><text class="ta" x="151.0" y="160.0" text-anchor="middle">14</text><rect class="a" x="178" y="144" width="34" height="24"/><text class="ta" x="195.0" y="160.0" text-anchor="middle">17</text><rect class="a" x="214" y="144" width="34" height="24"/><text class="ta" x="231.0" y="160.0" text-anchor="middle">20</text><text class="ta" x="170" y="196" text-anchor="middle">4. Each works out its own half</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="98" y="144" width="34" height="24"/><text class="ta" x="115.0" y="160.0" text-anchor="middle">11</text><rect class="a" x="134" y="144" width="34" height="24"/><text class="ta" x="151.0" y="160.0" text-anchor="middle">14</text><rect class="a" x="178" y="144" width="34" height="24"/><text class="ta" x="195.0" y="160.0" text-anchor="middle">17</text><rect class="a" x="214" y="144" width="34" height="24"/><text class="ta" x="231.0" y="160.0" text-anchor="middle">20</text><text class="ta" x="170" y="196" text-anchor="middle">5. Put the halves side by side: done</text></g></svg>
<figcaption>One small matrix, cut in two. Each GPU stores half of the numbers.</figcaption>
</figure>

- **What it is:** every GPU holds a slice of every layer, and all GPUs work on the same data.
- **Why it matters:** nobody waits for anybody else's layer. All GPUs work all the time.
- **How it came about:** Megatron-LM (2019) trained a model with 8.3 billion weights this way.
- **What it can't do:** live with a slow connection. The GPUs have to share results inside *every* layer.

**The core idea, step by step** (follow the figure)

We multiply x = [1, 2] by a matrix W with 2 rows and 4 columns.

1. Both GPUs get the same x.
2. GPU 0 holds columns 1 and 2. For column 1 it computes 1 x 1 + 2 x 5 = 11.
3. GPU 1 holds columns 3 and 4. For column 3 it computes 1 x 3 + 2 x 7 = 17.
4. GPU 0 has [11, 14]. GPU 1 has [17, 20].
5. Side by side: [11, 14, 17, 20]. One GPU alone gets the same.

**The other way: cut by rows**

Now GPU 0 holds row 1, and GPU 1 holds row 2. The input is cut too: GPU 0 gets the 1, and GPU 1 gets the 2.

1. GPU 0: 1 x [1, 2, 3, 4] = [1, 2, 3, 4].
2. GPU 1: 2 x [5, 6, 7, 8] = [10, 12, 14, 16].
3. **Add** them: [11, 14, 17, 20]. Again the same answer.

| Cut by | Each GPU gets | At the end |
|---|---|---|
| **Columns** | the whole input | put the pieces **side by side** (AllGather) |
| **Rows** | a part of the input | **add** the pieces (AllReduce) |

**The clever trick:** use both, one after the other. After a column cut, each GPU already has its own part of the result, and that is exactly the input that a row cut needs. So the first step needs no sharing at all, and you share only once, at the end of the pair. Transformer layers are built in such pairs.

### Try It

You can check it on your laptop, without a GPU:

```python
import torch

x = torch.tensor([[1., 2.]])
W = torch.tensor([[1., 2., 3., 4.],
                  [5., 6., 7., 8.]])
full = x @ W

# cut by columns: join the results
left, right = W.chunk(2, dim=1)
cols = torch.cat([x @ left, x @ right], dim=1)

# cut by rows: add the results
top, bottom = W.chunk(2, dim=0)
x0, x1 = x.chunk(2, dim=1)
rows = x0 @ top + x1 @ bottom

print(full)
assert torch.equal(full, cols)
assert torch.equal(full, rows)
```

**Worked example: how much do the GPUs talk?**

Llama 3 8B, one text of 2,048 tokens, hidden size 4,096, in BF16.

1. The result of one layer: 2,048 x 4,096 x 2 bytes = 16.8 MB.
2. A transformer layer has two such pairs (attention and the feed-forward part), so 2 shares per layer.
3. 32 layers x 2 x 16.8 MB = **1.07 GB**, only for the forward pass of one text.
4. That is 64 separate stops. With a slow connection, the waiting adds up quickly.

**Why this matters to you**

- Keep tensor parallelism inside one computer, on NVLink.
- You rarely write it yourself. Megatron-LM does it for training. For running a model, vLLM does it with one setting: `--tensor-parallel-size 4`. You will use that in Phase 3.

## Pipeline Parallelism: Cut Between the Layers

The other way to cut is *between* the layers. GPU 0 gets the first layers, GPU 1 the next ones, and so on. The data moves from GPU to GPU like a car in a factory. Each GPU's part is called a **stage**.

<figure class="viz">
<svg viewBox="0 0 340 144" role="img" aria-hidden="true"><text class="s" x="89" y="15" text-anchor="middle">step 1</text><text class="s" x="142" y="15" text-anchor="middle">step 2</text><text class="s" x="195" y="15" text-anchor="middle">step 3</text><text class="s" x="248" y="15" text-anchor="middle">step 4</text><text class="s" x="301" y="15" text-anchor="middle">step 5</text><text class="s" x="10" y="41">GPU 0</text><text class="s" x="10" y="73">GPU 1</text><text class="s" x="10" y="105">GPU 2</text><rect class="g" x="64" y="24" width="50" height="26"/><text class="t" x="89" y="41" text-anchor="middle">mb 1</text><rect class="g" x="117" y="24" width="50" height="26"/><text class="t" x="142" y="41" text-anchor="middle">mb 2</text><rect class="g" x="170" y="24" width="50" height="26"/><text class="t" x="195" y="41" text-anchor="middle">mb 3</text><rect class="g" x="223" y="24" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="248" y="41" text-anchor="middle">idle</text><rect class="g" x="276" y="24" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="301" y="41" text-anchor="middle">idle</text><rect class="g" x="64" y="56" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="89" y="73" text-anchor="middle">idle</text><rect class="g" x="117" y="56" width="50" height="26"/><text class="t" x="142" y="73" text-anchor="middle">mb 1</text><rect class="g" x="170" y="56" width="50" height="26"/><text class="t" x="195" y="73" text-anchor="middle">mb 2</text><rect class="g" x="223" y="56" width="50" height="26"/><text class="t" x="248" y="73" text-anchor="middle">mb 3</text><rect class="g" x="276" y="56" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="301" y="73" text-anchor="middle">idle</text><rect class="g" x="64" y="88" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="89" y="105" text-anchor="middle">idle</text><rect class="g" x="117" y="88" width="50" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="142" y="105" text-anchor="middle">idle</text><rect class="g" x="170" y="88" width="50" height="26"/><text class="t" x="195" y="105" text-anchor="middle">mb 1</text><rect class="g" x="223" y="88" width="50" height="26"/><text class="t" x="248" y="105" text-anchor="middle">mb 2</text><rect class="g" x="276" y="88" width="50" height="26"/><text class="t" x="301" y="105" text-anchor="middle">mb 3</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="64" y="24" width="50" height="26"/><text class="ta" x="89" y="41" text-anchor="middle">mb 1</text><rect class="a" x="64" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="73" text-anchor="middle">idle</text><rect class="a" x="64" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="105" text-anchor="middle">idle</text><text class="ta" x="170" y="136" text-anchor="middle">1. GPU 0 works; GPUs 1 and 2 wait</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="117" y="24" width="50" height="26"/><text class="ta" x="142" y="41" text-anchor="middle">mb 2</text><rect class="a" x="117" y="56" width="50" height="26"/><text class="ta" x="142" y="73" text-anchor="middle">mb 1</text><rect class="a" x="117" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="142" y="105" text-anchor="middle">idle</text><text class="ta" x="170" y="136" text-anchor="middle">2. Micro-batch 1 moves on, 2 enters</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="170" y="24" width="50" height="26"/><text class="ta" x="195" y="41" text-anchor="middle">mb 3</text><rect class="a" x="170" y="56" width="50" height="26"/><text class="ta" x="195" y="73" text-anchor="middle">mb 2</text><rect class="a" x="170" y="88" width="50" height="26"/><text class="ta" x="195" y="105" text-anchor="middle">mb 1</text><text class="ta" x="170" y="136" text-anchor="middle">3. Pipeline full: all 3 GPUs busy</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="223" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="248" y="41" text-anchor="middle">idle</text><rect class="a" x="223" y="56" width="50" height="26"/><text class="ta" x="248" y="73" text-anchor="middle">mb 3</text><rect class="a" x="223" y="88" width="50" height="26"/><text class="ta" x="248" y="105" text-anchor="middle">mb 2</text><text class="ta" x="170" y="136" text-anchor="middle">4. GPU 0 has run out of work</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="223" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="248" y="41" text-anchor="middle">idle</text><rect class="a" x="276" y="24" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="301" y="41" text-anchor="middle">idle</text><rect class="a" x="64" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="73" text-anchor="middle">idle</text><rect class="a" x="276" y="56" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="301" y="73" text-anchor="middle">idle</text><rect class="a" x="64" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="89" y="105" text-anchor="middle">idle</text><rect class="a" x="117" y="88" width="50" height="26" stroke-dasharray="4 3"/><text class="ta" x="142" y="105" text-anchor="middle">idle</text><rect class="a" x="276" y="88" width="50" height="26"/><text class="ta" x="301" y="105" text-anchor="middle">mb 3</text><text class="ta" x="170" y="136" text-anchor="middle">5. 6 of 15 slots idle: a 40% bubble</text></g></svg>
<figcaption>Three stages, three micro-batches (mb), forward pass only. The dashed slots at the start and end are the bubble.</figcaption>
</figure>

- **What it is:** each GPU holds some whole layers, and passes its result on.
- **Why it matters:** the GPUs send very little, only one result per border. So it also works over a normal network.
- **How it came about:** GPipe (2018) had the idea of sending many small pieces instead of one big batch.
- **What it can't do:** avoid all waiting. At the start and at the end, some GPUs have nothing to do.

**The core idea, step by step** (follow the figure)

The model is cut into 3 stages, one per GPU. The batch is cut into 3 small pieces, called **micro-batches** ("mb").

1. GPU 0 works on piece 1. GPUs 1 and 2 have nothing to do yet.
2. GPU 0 passes piece 1 to GPU 1, and starts piece 2.
3. Now all three GPUs are busy. This is what we want.
4. GPU 0 has no pieces left, so it waits.
5. GPU 2 finishes the last piece.

The waiting at the start and at the end is called the **bubble**.

**Worked example: how much time is wasted?**

In the figure there are 3 GPUs x 5 steps = 15 boxes. 6 of them are idle, so 6 / 15 = **40%** is wasted.

What if you send the batch as **one** piece? Then only one GPU works at a time. With 3 GPUs, 67% is wasted. That is why the micro-batches matter so much.

### More Pieces, Less Waste

```python
def wasted(gpus, pieces):
    steps = pieces + gpus - 1
    return (gpus - 1) / steps

for pieces in [1, 4, 16, 32]:
    print(pieces, f"{wasted(4, pieces):.0%}")
```

| Pieces, with 4 GPUs | Time wasted |
|---|---|
| 1 | 75% |
| 4 | 43% |
| 16 | 16% |
| 32 | 9% |

But don't cut too small. Very small pieces don't keep a GPU's cores busy ([the knee in lesson 05](05-gpu-performance-profiling.md#finding-the-best-batch-size)).

**Two more rules**

1. All stages should take the same time. The slowest one sets the speed for all.
2. In training, the backward pass goes through the same line in the other direction. So each GPU must keep the activations of all its pieces until they come back.

**Which tool?** PyTorch has `torch.distributed.pipelining`, but it is still marked as alpha, so it can change. For real training, people use Megatron-LM or DeepSpeed. (Old tutorials use `torch.distributed.pipeline.sync.Pipe`. That one is deprecated.)

**Why this matters to you**

- A pipeline sends one 16.8 MB result per border and text. Tensor parallelism makes 64 such shares. That is why the pipeline is the one that goes between computers.

## Combining Them

The biggest models use all of these ideas at once. The rule is simple: **the split that talks the most gets the fastest connection.**

<figure class="viz">
<svg viewBox="0 0 340 118" role="img" aria-hidden="true"><text class="s" x="84" y="14" text-anchor="middle">computer A</text><text class="s" x="256" y="14" text-anchor="middle">computer B</text><rect class="g" x="12" y="24" width="34" height="24"/><text class="t" x="29.0" y="40.0" text-anchor="middle">G0</text><rect class="g" x="49" y="24" width="34" height="24"/><text class="t" x="66.0" y="40.0" text-anchor="middle">G1</text><rect class="g" x="86" y="24" width="34" height="24"/><text class="t" x="103.0" y="40.0" text-anchor="middle">G2</text><rect class="g" x="123" y="24" width="34" height="24"/><text class="t" x="140.0" y="40.0" text-anchor="middle">G3</text><rect class="g" x="184" y="24" width="34" height="24"/><text class="t" x="201.0" y="40.0" text-anchor="middle">G4</text><rect class="g" x="221" y="24" width="34" height="24"/><text class="t" x="238.0" y="40.0" text-anchor="middle">G5</text><rect class="g" x="258" y="24" width="34" height="24"/><text class="t" x="275.0" y="40.0" text-anchor="middle">G6</text><rect class="g" x="295" y="24" width="34" height="24"/><text class="t" x="312.0" y="40.0" text-anchor="middle">G7</text><rect class="g" x="12" y="58" width="145" height="22"/><text class="t" x="84.5" y="73.0" text-anchor="middle">layers 1 to 40</text><rect class="g" x="184" y="58" width="145" height="22"/><text class="t" x="256.5" y="73.0" text-anchor="middle">layers 41 to 80</text><rect class="g" x="157" y="64" width="27" height="10"/><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="12" y="58" width="145" height="22"/><text class="ta" x="84.5" y="73.0" text-anchor="middle">layers 1 to 40</text><text class="ta" x="170" y="110" text-anchor="middle">1. Computer A holds the first 40 layers</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="12" y="24" width="34" height="24"/><text class="ta" x="29.0" y="40.0" text-anchor="middle">G0</text><rect class="a" x="49" y="24" width="34" height="24"/><text class="ta" x="66.0" y="40.0" text-anchor="middle">G1</text><rect class="a" x="86" y="24" width="34" height="24"/><text class="ta" x="103.0" y="40.0" text-anchor="middle">G2</text><rect class="a" x="123" y="24" width="34" height="24"/><text class="ta" x="140.0" y="40.0" text-anchor="middle">G3</text><text class="ta" x="170" y="110" text-anchor="middle">2. Its 4 GPUs share each layer: tensor</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="157" y="64" width="27" height="10"/><text class="ta" x="170" y="110" text-anchor="middle">3. One small message goes over: pipeline</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="184" y="24" width="34" height="24"/><text class="ta" x="201.0" y="40.0" text-anchor="middle">G4</text><rect class="a" x="221" y="24" width="34" height="24"/><text class="ta" x="238.0" y="40.0" text-anchor="middle">G5</text><rect class="a" x="258" y="24" width="34" height="24"/><text class="ta" x="275.0" y="40.0" text-anchor="middle">G6</text><rect class="a" x="295" y="24" width="34" height="24"/><text class="ta" x="312.0" y="40.0" text-anchor="middle">G7</text><rect class="a" x="184" y="58" width="145" height="22"/><text class="ta" x="256.5" y="73.0" text-anchor="middle">layers 41 to 80</text><text class="ta" x="170" y="110" text-anchor="middle">4. Computer B does the other 40 layers</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="12" y="24" width="34" height="24"/><text class="ta" x="29.0" y="40.0" text-anchor="middle">G0</text><rect class="a" x="49" y="24" width="34" height="24"/><text class="ta" x="66.0" y="40.0" text-anchor="middle">G1</text><rect class="a" x="86" y="24" width="34" height="24"/><text class="ta" x="103.0" y="40.0" text-anchor="middle">G2</text><rect class="a" x="123" y="24" width="34" height="24"/><text class="ta" x="140.0" y="40.0" text-anchor="middle">G3</text><rect class="a" x="184" y="24" width="34" height="24"/><text class="ta" x="201.0" y="40.0" text-anchor="middle">G4</text><rect class="a" x="221" y="24" width="34" height="24"/><text class="ta" x="238.0" y="40.0" text-anchor="middle">G5</text><rect class="a" x="258" y="24" width="34" height="24"/><text class="ta" x="275.0" y="40.0" text-anchor="middle">G6</text><rect class="a" x="295" y="24" width="34" height="24"/><text class="ta" x="312.0" y="40.0" text-anchor="middle">G7</text><rect class="a" x="12" y="58" width="145" height="22"/><text class="ta" x="84.5" y="73.0" text-anchor="middle">layers 1 to 40</text><rect class="a" x="184" y="58" width="145" height="22"/><text class="ta" x="256.5" y="73.0" text-anchor="middle">layers 41 to 80</text><rect class="a" x="157" y="64" width="27" height="10"/><text class="ta" x="170" y="110" text-anchor="middle">5. Need more speed? Copy the whole team</text></g></svg>
<figcaption>The split that talks most stays inside one computer, where the connection is fastest.</figcaption>
</figure>

**The core idea, step by step** (follow the figure)

A model with 80 layers, on 2 computers with 4 GPUs each.

1. Pipeline: computer A gets layers 1 to 40, and computer B gets 41 to 80.
2. Tensor: inside computer A, the 4 GPUs share every layer over NVLink.
3. Only one small result goes from A to B over the network.
4. Computer B does the same with its layers.
5. All 8 GPUs together hold **one** copy. Want more speed? Add another 8 GPUs with a second copy, and average the gradients, as with DDP.

**Worked example: 70 billion parameters on 64 GPUs**

8 computers with 8 GPUs each, 80 GB per GPU.

1. One copy needs 70 x 16 = 1,120 GB.
2. Tensor parallelism over the 8 GPUs in a computer, and a pipeline over 4 computers: 8 x 4 = 32 GPUs per copy.
3. Each GPU holds 1,120 / 32 = **35 GB**. That leaves 45 GB for activations.
4. 64 / 32 = **2** copies, each with different data.
5. The pipeline has 4 stages. With 16 pieces, it wastes 16%.

People write this as **8 x 4 x 2**: tensor x pipeline x data.

**What real models used**

| Model | What was mixed | GPUs |
|---|---|---|
| Megatron-LM 8.3B (2019) | tensor + data | 512 |
| GPT-3 175B (2020) | tensor + pipeline | many V100s |
| Llama 3 405B (2024) | tensor + pipeline + data, and long texts split too | up to 16,000 |

**Why this matters to you**

- Even if you never train such a model, you will meet these words in every report about large models.

## How to Choose

Start at the top, and stop at the first "yes".

| Your situation | Use |
|---|---|
| It fits on one GPU, and it is fast enough | **one GPU** |
| It fits on one GPU, but it is too slow | **DDP** ([lesson 06](06-distributed-data-parallel.md)) |
| It doesn't fit, but you only fine-tune | **LoRA**, on one GPU |
| It doesn't fit, and you have one computer with several GPUs | **FSDP** |
| It fits on a few computers with a fast network | **FSDP** over all of them |
| FSDP spends too much time on the network | **tensor** inside a computer, **pipeline** between computers, data on top |

**The four ways side by side**

| | Each GPU holds | How much they talk | Needs | Difficulty |
|---|---|---|---|---|
| **DDP** | everything | gradients, once per step | any fast link | easy |
| **FSDP** | 1/N of everything | weights and gradients | NVLink, or a fast network | easy |
| **Tensor** | 1/N of each layer | in every layer | NVLink | hard |
| **Pipeline** | 1/N of the layers | one result per border | a normal network is enough | medium |

**Common mistakes**

| Mistake | What happens |
|---|---|
| Splitting a model that fits on one GPU | slower than DDP, for nothing |
| Tensor parallelism over a slow network | the GPUs wait most of the time |
| A pipeline without micro-batches | only one GPU works at a time |
| Saving an FSDP model on rank 0 only | the job hangs, or you save only one slice |
| Creating the optimizer before `fully_shard` | the weights never change |

**Why this matters to you**

- For most teams the path is: one GPU, then DDP, then FSDP. Go further only when you have measured that you must.

## Practical Exercises

### Exercise 1: Choose a Plan

You have one computer with 8 GPUs of 24 GB each. You want to train all the weights of a 7 billion model with Adam. What do you do?

<details>
<summary>Answer</summary>

The sum: 7 x 16 = 112 GB. With FSDP over 8 GPUs that is 14 GB each, which leaves about 10 GB for activations. So use FSDP, with BF16, checkpointing and a small batch with accumulation. DDP is impossible, because a full copy needs 112 GB on every GPU.
</details>

### Exercise 2: Cut a Matrix in Four

Change the "Try It" code so that it cuts W over 4 GPUs by columns. Is the answer still the same? Why can't you cut this W over 4 GPUs by rows?

<details>
<summary>Answer</summary>

`W.chunk(4, dim=1)` gives one column per GPU, and the joined result is the same. W has only 2 rows, so there is nothing to give to GPUs 3 and 4.
</details>

### Exercise 3: Size the Pipeline

You have 8 stages, and you don't want to waste more than 10% of the time. How many micro-batches do you need? Use `wasted()`.

<details>
<summary>Answer</summary>

7 / (pieces + 7) must be 0.10 or less, so you need 63 pieces. That is a lot. A pipeline with fewer stages, together with tensor parallelism, is often the better plan.
</details>

## Summary

In this lesson, you learned:

1. **When to split**: only if the fixed 16 bytes per parameter don't fit
2. **FSDP / ZeRO**: each GPU owns a slice of everything, and borrows one layer at a time
3. **Tensor parallelism**: cut inside the layer; needs the fastest connection
4. **Pipeline parallelism**: cut between the layers; needs micro-batches
5. **Combining**: tensor inside a computer, pipeline between computers, data on top

## Key Takeaways

- **DDP copies the model, model parallelism splits it**
- **Try FSDP first**: your model code stays the same
- **The split that talks most gets the fastest connection**
- **With FSDP, every rank saves**, not only rank 0

## Further Reading

- [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [PyTorch Distributed Checkpoint](https://pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)
- [ZeRO Paper](https://arxiv.org/abs/1910.02054) - The three stages
- [Megatron-LM Paper](https://arxiv.org/abs/1909.08053) - Tensor parallelism for transformers
- [GPipe Paper](https://arxiv.org/abs/1811.06965) - Pipelines and the bubble
- [Llama 3 Paper](https://arxiv.org/abs/2407.21783) - All of them together

## Next Steps

You finished the lessons of this module. Now use them: play the [GPU Build Lab](build-lab/p2-gpu-build-lab.md), then take the [quiz](quizzes/module-quiz.md).

Where these topics continue:

- **Sharing one GPU between teams** (MIG, time-slicing) and monitoring: [GPU scheduling in Kubernetes](../mod-04-kubernetes/02-gpu-scheduling.md)
- **Fine-tuning with LoRA**: [LLM fine-tuning infrastructure](../mod-10-llm-infrastructure/05-llm-fine-tuning-infrastructure.md)
- **Running a split model for users**: [distributed inference in Phase 3](../../../Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/lessons/mod-006-distributed-inference/lecture-notes/01-tensor-pipeline-parallel.md)
