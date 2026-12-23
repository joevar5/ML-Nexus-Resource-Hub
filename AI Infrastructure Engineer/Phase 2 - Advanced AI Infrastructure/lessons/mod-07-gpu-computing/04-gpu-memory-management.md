# Lesson 04: GPU Memory Management

## Learning Objectives

By the end of this lesson, you will be able to:

1. Name the things that fill GPU memory, and estimate each one
2. Work out whether a model fits before you rent a GPU
3. Read PyTorch's memory numbers and find which step ran out
4. Fix out-of-memory errors, starting with the cheapest fix
5. Explain gradient checkpointing and memory-efficient attention

## Introduction

Think of a GPU as a very fast kitchen with a small worktop. Everything the cook uses has to fit on the worktop. When it is full, the cook can't work slower: the cook stops. That stop is the **OOM** error, "CUDA out of memory".

- **What it is:** knowing what fills GPU memory (also called **VRAM**), and what to shrink, move or split when it doesn't fit.
- **Why it matters:** speed decides how *fast* you train. Memory decides *whether* you can train at all.
- **How it came about:** models grew from 110 million parameters (BERT, 2018) to many billions. GPU memory grew much more slowly: 32 GB on a V100, 80 GB on an H100.
- **What it can't do:** no trick adds memory. Every fix costs something: time, a little accuracy, or more GPUs.

**Words you need first**

| Word | In plain English |
|---|---|
| **Parameters** (or weights) | the numbers the model learns |
| **Gradient** | for each parameter, which way to change it, and by how much |
| **Optimizer state** | extra notes that Adam keeps for each parameter |
| **Activations** | the results each layer keeps until the backward pass needs them |
| **Peak** | the highest point memory reaches during a step |

**The big picture** (what we do in this lesson):

1. See what fills the memory.
2. Do the sum before you rent a GPU.
3. Find which step ran out.
4. Fix it, cheapest fix first.
5. Look closely at the two best tricks: checkpointing and efficient attention.

## What Fills GPU Memory

Four main things fill the GPU while you train: the weights, their gradients, the optimizer's notes, and the activations. The first three have a fixed size. The last one grows with your batch and with the length of your text.

<figure class="viz">
<svg viewBox="0 0 340 134" role="img" aria-hidden="true"><text class="s" x="125" y="26" text-anchor="middle">fixed: 16 bytes x 8B parameters = 128 GB</text><rect class="g" x="10" y="40" width="57.6" height="40"/><text class="t" x="38.8" y="64" text-anchor="middle">Weights</text><text class="s" x="38.8" y="96" text-anchor="middle">32 GB</text><rect class="g" x="67.6" y="40" width="57.6" height="40"/><text class="t" x="96.4" y="64" text-anchor="middle">Grads</text><text class="s" x="96.4" y="96" text-anchor="middle">32 GB</text><rect class="g" x="125.2" y="40" width="115.2" height="40"/><text class="t" x="182.8" y="64" text-anchor="middle">Optimizer (Adam)</text><text class="s" x="182.8" y="96" text-anchor="middle">64 GB</text><rect class="g" x="240.4" y="40" width="84" height="40" stroke-dasharray="4 3"/><text class="t" x="282.4" y="64" text-anchor="middle">Activations</text><text class="s" x="282.4" y="96" text-anchor="middle">varies</text><line class="gl" x1="154" y1="32" x2="154" y2="92" stroke-dasharray="3 3"/><text class="s" x="154" y="108" text-anchor="middle">one 80 GB GPU ends here</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="40" width="57.6" height="40"/><text class="ta" x="38.8" y="64" text-anchor="middle">Weights</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="67.6" y="40" width="57.6" height="40"/><text class="ta" x="96.4" y="64" text-anchor="middle">Grads</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="125.2" y="40" width="115.2" height="40"/><text class="ta" x="182.8" y="64" text-anchor="middle">Optimizer (Adam)</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="240.4" y="40" width="84" height="40" stroke-dasharray="4 3"/><text class="ta" x="282.4" y="64" text-anchor="middle">Activations</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><line x1="154" y1="32" x2="154" y2="92" stroke="#f0a020" stroke-width="2.5"/><text class="ta" x="154" y="126" text-anchor="middle" style="font-size:11px">128 GB does not fit in 80 GB</text></g></svg>
<figcaption>Training an 8B-parameter model with Adam: weights, gradients and optimizer state alone are 128 GB, before activations.</figcaption>
</figure>

**The core idea, step by step** (follow the figure)

The model has 8 billion parameters, stored in FP32, so each number takes 4 bytes.

1. The weights: 8 billion x 4 bytes = 32 GB.
2. The gradients: one per weight, so another 32 GB.
3. Adam keeps two notes per weight: 2 x 32 = 64 GB.
4. The activations come on top. Their size depends on your batch.
5. Together that is already 128 GB. One 80 GB GPU can't hold it.

**Everything that uses memory** (N = number of parameters)

| # | Piece | Bytes | Used in |
|---|---|---|---|
| 1 | **Weights** | N x 4 (FP32), 2 (BF16), 1 (INT8), 0.5 (INT4) | training, inference |
| 2 | **Gradients** | N x 4 (FP32) or 2 (BF16) | training |
| 3 | **Optimizer state** | Adam: N x 8 (two FP32 moments), plus N x 4 FP32 master weights in mixed precision | training |
| 4 | **Activations** | about 34 x tokens x hidden size x layers (BF16) | training |
| 5 | **KV cache** | 2 (K and V) x layers x KV heads x head dim x tokens x 2 bytes | inference |
| 6 | **Allocator cache + CUDA context** | +10-20% | always |

Rows 1-3 are fixed by model size. Rows 4-5 grow with batch x sequence length, so they are the ones you tune. Row 6 is PyTorch's caching allocator, not the KV cache.

**Two rules of thumb**

1. **Train with Adam: 16 bytes per parameter**, before activations. FP32: 4 + 4 + 8. Mixed precision: 2 + 2 + 4 + 8.
2. **Serve in BF16: 2 bytes per parameter**, plus the KV cache.

**Worked example: Llama 3 8B** (32 layers, hidden 4,096, 8 KV heads of dim 128)

| Piece | Math | Memory |
|---|---|---|
| Train: weights + gradients + Adam | 8B x 16 bytes | **128 GB** |
| Train: activations (batch 1, 2K tokens) | 34 x 2,048 x 4,096 x 32 | ~9 GB |
| Serve: weights (BF16) | 8B x 2 bytes | **16 GB** |
| Serve: KV cache per token | 2 x 32 x 8 x 128 x 2 bytes | 128 KB |
| Serve: KV cache, 32 users x 8K tokens | 128 KB x 262,144 tokens | ~34 GB |

Training does not fit on one 80 GB GPU. Mixed precision does not lower the 128 GB (it swaps FP32 weights for an FP32 master copy); it shrinks activations and runs faster. In serving, the KV cache, not the weights, often limits how many users fit.

**Why this matters to you**

- For *training*, the weights are only a quarter of the fixed cost. A model that is "16 GB to run" needs 128 GB to train.
- If the fixed part doesn't fit, a smaller batch won't help. You need lesson 07.

## Will It Fit? Do the Sum First

It takes one minute to work out whether a model fits. It takes much longer to find out from a crash on a rented GPU.

**Plan it in five steps**

1. Count the parameters (N).
2. Fixed cost: 16 x N bytes to train with Adam, 2 x N to serve in BF16.
3. Add activations (training) or KV cache (serving): measure one batch with `max_memory_allocated()`, or use the calculator.
4. Add 10-20% headroom.
5. Over budget? Apply the fixes in the "Cheapest First" part, in order.

**Try it: memory calculator.** Pick a model, task and GPU to see where the memory goes and whether it fits.

<div id="memory-calculator" data-memcalc></div>

**Try this in the calculator**

1. Choose **Full training** and **8B**. The fixed cost shows 128 GB.
2. Turn on **Gradient checkpointing**. Only the activations shrink.
3. Switch to **Inference**. The gradients and the optimizer disappear.

**Why this matters to you**

- 16 bytes per parameter to train, 2 bytes to serve. With those two numbers you can answer most "will it fit?" questions in your head.

## Which Step Ran Out?

Memory is not the same all the time. It goes up and down inside every training step. If you know *where* it ran out, you know *what* to fix.

<figure class="viz">
<svg viewBox="0 0 340 166" role="img" aria-hidden="true"><rect class="g" x="24" y="101.6" width="50" height="22.4"/><text class="t" x="49.0" y="116.8" text-anchor="middle">4 GB</text><rect class="g" x="86" y="68.0" width="50" height="56.0"/><text class="t" x="111.0" y="100.0" text-anchor="middle">10 GB</text><rect class="g" x="148" y="79.2" width="50" height="44.8"/><text class="t" x="173.0" y="105.6" text-anchor="middle">8 GB</text><rect class="g" x="210" y="34.4" width="50" height="89.6"/><text class="t" x="235.0" y="83.2" text-anchor="middle">16 GB</text><rect class="g" x="272" y="23.2" width="50" height="100.8"/><text class="t" x="297.0" y="77.6" text-anchor="middle">18 GB</text><text class="s" x="49" y="138" text-anchor="middle">load</text><text class="s" x="111" y="138" text-anchor="middle">forward</text><text class="s" x="173" y="138" text-anchor="middle">backward</text><text class="s" x="235" y="138" text-anchor="middle">update</text><text class="s" x="297" y="138" text-anchor="middle">step 2</text><line class="gl" x1="16" y1="28.8" x2="334" y2="28.8" stroke-dasharray="4 3"/><text class="s" x="16" y="23.8">a 17 GB limit</text><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="24" y="101.6" width="50" height="22.4"/><text class="ta" x="49.0" y="116.8" text-anchor="middle">4 GB</text><text class="ta" x="170" y="158" text-anchor="middle">1. The weights: 4 GB</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="86" y="68.0" width="50" height="56.0"/><text class="ta" x="111.0" y="100.0" text-anchor="middle">10 GB</text><text class="ta" x="170" y="158" text-anchor="middle">2. Forward keeps activations: +6 GB</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="148" y="79.2" width="50" height="44.8"/><text class="ta" x="173.0" y="105.6" text-anchor="middle">8 GB</text><text class="ta" x="170" y="158" text-anchor="middle">3. Activations go, gradients come</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="210" y="34.4" width="50" height="89.6"/><text class="ta" x="235.0" y="83.2" text-anchor="middle">16 GB</text><text class="ta" x="170" y="158" text-anchor="middle">4. First update: Adam adds 8 GB</text></g><g class="vs vs5 k" style="--T:8s;--d:6.4s"><rect class="a" x="272" y="23.2" width="50" height="100.8"/><text class="ta" x="297.0" y="77.6" text-anchor="middle">18 GB</text><line stroke="#f0a020" stroke-width="2.5" x1="16" y1="28.8" x2="334" y2="28.8" stroke-dasharray="4 3"/><text class="ta" x="170" y="158" text-anchor="middle">5. Next forward is the real peak: 18 GB</text></g></svg>
<figcaption>A model with 1 billion parameters in FP32, trained with Adam. Step 1 fits; step 2 does not.</figcaption>
</figure>

**The core idea, step by step** (follow the figure)

A model with 1 billion parameters in FP32. We say the activations need 6 GB.

1. You load the model: 4 GB.
2. The forward pass keeps its activations: 4 + 6 = 10 GB.
3. The backward pass frees activations and creates gradients. At the end: 4 + 4 = 8 GB.
4. The **first** `optimizer.step()` creates Adam's notes: 8 + 8 = 16 GB. They stay from now on.
5. Step 2 starts with weights + Adam = 12 GB, and the forward pass adds 6: **18 GB**.

So a GPU with 17 GB free survives step 1, and crashes in step 2. **"It ran for one step" doesn't mean that it fits.** Always test at least three steps.

**Where it stops, and what to do**

| It stops in | What was growing | Try first |
|---|---|---|
| `model.to(device)` | the weights | a smaller or quantized model, or [split it](07-model-parallelism.md) |
| the forward pass | activations | smaller batch, checkpointing, efficient attention |
| `loss.backward()` | gradients, while activations are still there | the same as for the forward pass |
| the first `optimizer.step()` | Adam's notes | an 8-bit optimizer, or share it over GPUs (FSDP) |
| after many steps | something you keep by mistake | see "memory that keeps growing" below |

### Measure Each Step

```python
def report(label):
    gb = 1024 ** 3
    now = torch.cuda.memory_allocated() / gb
    top = torch.cuda.max_memory_allocated() / gb
    print(f"{label:9} {now:5.1f} GB, "
          f"peak {top:5.1f} GB")
    # measure the next part on its own
    torch.cuda.reset_peak_memory_stats()

for x, y in batches[:3]:  # three steps!
    loss = criterion(model(x), y)
    report("forward")
    loss.backward()
    report("backward")
    optimizer.step()
    report("update")
    optimizer.zero_grad()
```

### Read PyTorch's Numbers

| Number | What it counts | Who sees it | Example |
|---|---|---|---|
| `memory_allocated()` | tensors alive right now | PyTorch | drops when you `del` a tensor |
| `memory_reserved()` | memory PyTorch took from the GPU and keeps for reuse | PyTorch | stays high after the `del` |
| `nvidia-smi` "used" | reserved memory plus CUDA's own overhead | the whole machine | always a bit above reserved |

"Reserved but not used" is normal. PyTorch keeps freed memory for the next request, because asking the GPU again is slow.

### Take a Memory Snapshot

A **snapshot** records every allocation, with the line of code that made it. Use it when the numbers above don't explain the problem.

```python
torch.cuda.memory._record_memory_history()
...  # run two or three training steps
torch.cuda.memory._dump_snapshot("mem.pickle")
```

Then drop the file on [pytorch.org/memory_viz](https://pytorch.org/memory_viz). You see a timeline, and a click on a block shows where it came from.

### Memory That Keeps Growing

If memory goes up a little on every step, you are keeping something. This is the usual cause:

```python
total = 0
total += loss           # wrong: keeps the graph
total += loss.detach()  # right: only the number
```

`loss` is connected to everything that made it. Keep the loss, and you keep all of that too.

**Why this matters to you**

- Watch the **peak**, not the current value. The peak causes the crash.
- Say "it fails in the forward pass of step 2", not "it runs out of memory". The first sentence already points to the fix.

## Fix It: Cheapest First

There are many fixes, and each one costs something. Start with those that cost little, and stop as soon as it fits.

**All the fixes, sorted by how much they save**

| # | Fix | Shrinks | 8B example | Cost |
|---|---|---|---|---|
| 1 | Shard over GPUs (FSDP, ZeRO-3) | weights, gradients, optimizer | 128 GB -> 16 GB per GPU on 8 GPUs | network traffic |
| 2 | LoRA / QLoRA | gradients, optimizer (train ~0.5% of weights) | weights 16 GB (BF16) or ~5 GB (4-bit) | slightly below full fine-tune |
| 3 | 8-bit optimizer | optimizer | 64 GB -> 16 GB | minor |
| 4 | Gradient checkpointing | activations | ~9 GB -> ~1 GB | ~33% more compute |
| 5 | Smaller batch + gradient accumulation | activations | scales with batch | more steps |
| 6 | Quantize weights (INT8, INT4) | serving weights | 16 -> 8 -> 4 GB | small accuracy loss |
| 7 | FP8 KV cache, PagedAttention (vLLM) | KV cache | 34 GB -> 17 GB with FP8 | small accuracy loss |

**In which order to try them** (for training)

1. **Mixed precision** (BF16). The activations take half the space, and it runs faster too.
2. **Efficient attention**. The result is the same and it is faster. See below.
3. **Smaller batch + accumulation**. Same training result, but it needs more small steps.
4. **Gradient checkpointing**. Costs about a third more computing.
5. **8-bit optimizer** or **LoRA**. A small change to how the model trains.
6. **More GPUs** (FSDP, [lesson 07](07-model-parallelism.md)). Costs money.

One thing people get wrong: **mixed precision does not halve everything**. Adam needs an FP32 master copy of the weights, so the fixed 16 bytes per parameter stay. Only the activations shrink.

### Gradient Accumulation

Do several small batches, add up their gradients, and change the weights once. The model learns as if it saw one big batch, but you only need memory for a small one.

**Worked example:** you want a batch of 64, but only 16 fit. Do 64 / 16 = 4 small batches, then one update.

```python
accum = 4  # small batches per update

for i, (x, y) in enumerate(loader):
    loss = criterion(model(x), y) / accum
    loss.backward()  # adds to the gradients
    if (i + 1) % accum == 0:
        optimizer.step()
        optimizer.zero_grad()
```

Dividing by `accum` makes the sum an average, like in one big batch. (BatchNorm layers are an exception: they still see small batches.) With several GPUs there is one more detail, `no_sync()`, in [lesson 06](06-distributed-data-parallel.md#no-sync-context).

### Validation Without Gradients

```python
@torch.no_grad()  # keeps no activations
def validate(model, loader, criterion):
    model.eval()
    losses = [criterion(model(x), y)
              for x, y in loader]
    return torch.stack(losses).mean().item()
```

If you forget `no_grad`, validation needs nearly as much memory as training, and gives you nothing for it.

### What About empty_cache()?

`torch.cuda.empty_cache()` gives *unused* memory back to the GPU, so that other programs can use it. It doesn't make your model smaller, and it doesn't fix an OOM on its own. In a training loop it only slows you down.

**Fragmentation** is different: there is enough free memory, but in small pieces, so one big block doesn't fit. The error message then says that a lot is "reserved but unallocated". Try this before you start the program:

```bash
export PYTORCH_CUDA_ALLOC_CONF=\
expandable_segments:True
```

## Gradient Checkpointing

Normally every layer keeps its activations, because the backward pass needs them later. **Gradient checkpointing** throws most of them away, and computes them again when they are needed. You pay with time, and you get memory.

(The name is confusing. It has nothing to do with saving your training to a file, which is also called a checkpoint.)

<figure class="viz">
<svg viewBox="0 0 340 122" role="img" aria-hidden="true"><text class="s" x="4" y="34">normal</text><text class="s" x="4" y="80">checkpoint</text><rect class="g" x="66" y="18" width="60" height="24"/><text class="t" x="96.0" y="34.0" text-anchor="middle">layer 1</text><rect class="g" x="132" y="18" width="60" height="24"/><text class="t" x="162.0" y="34.0" text-anchor="middle">layer 2</text><rect class="g" x="198" y="18" width="60" height="24"/><text class="t" x="228.0" y="34.0" text-anchor="middle">layer 3</text><rect class="g" x="264" y="18" width="60" height="24"/><text class="t" x="294.0" y="34.0" text-anchor="middle">layer 4</text><rect class="g" x="66" y="64" width="14" height="24"/><rect class="g" x="80" y="64" width="46" height="24" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="132" y="64" width="14" height="24"/><rect class="g" x="146" y="64" width="46" height="24" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="198" y="64" width="14" height="24"/><rect class="g" x="212" y="64" width="46" height="24" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="264" y="64" width="14" height="24"/><rect class="g" x="278" y="64" width="46" height="24" stroke-dasharray="4 3" style="fill:none"/><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="66" y="18" width="60" height="24"/><text class="ta" x="96.0" y="34.0" text-anchor="middle">layer 1</text><rect class="a" x="132" y="18" width="60" height="24"/><text class="ta" x="162.0" y="34.0" text-anchor="middle">layer 2</text><rect class="a" x="198" y="18" width="60" height="24"/><text class="ta" x="228.0" y="34.0" text-anchor="middle">layer 3</text><rect class="a" x="264" y="18" width="60" height="24"/><text class="ta" x="294.0" y="34.0" text-anchor="middle">layer 4</text><text class="ta" x="170" y="114" text-anchor="middle">1. Normal: every layer keeps everything</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="66" y="64" width="14" height="24"/><rect class="a" x="132" y="64" width="14" height="24"/><rect class="a" x="198" y="64" width="14" height="24"/><rect class="a" x="264" y="64" width="14" height="24"/><text class="ta" x="170" y="114" text-anchor="middle">2. Checkpoint: keep only each input</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="264" y="64" width="14" height="24"/><rect class="a" x="278" y="64" width="46" height="24"/><text class="ta" x="301.0" y="80.0" text-anchor="middle">redo</text><text class="ta" x="170" y="114" text-anchor="middle">3. Backward: redo layer 4 from its input</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="264" y="64" width="14" height="24"/><text class="ta" x="170" y="114" text-anchor="middle">4. Use it, then throw it away</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="198" y="64" width="14" height="24"/><rect class="a" x="212" y="64" width="46" height="24"/><text class="ta" x="235.0" y="80.0" text-anchor="middle">redo</text><text class="ta" x="170" y="114" text-anchor="middle">5. Same again for layer 3, and so on</text></g></svg>
<figcaption>Solid = kept in memory. With checkpointing, only one layer is held in full at any time.</figcaption>
</figure>

- **What it is:** keep only the input of each block, and redo the block during the backward pass.
- **Why it matters:** activations are the part you can't avoid with long texts or big images.
- **How it came about:** a 2016 paper showed that one extra forward pass can save most of the activation memory.
- **What it can't do:** shrink the weights, the gradients or the optimizer. It only helps with activations.

**The core idea, step by step** (follow the figure)

It is like a long sum on paper. You can keep every line, or keep only a few results and redo the rest when someone asks.

1. Normal training keeps everything from every layer.
2. With checkpointing, each layer keeps only its input.
3. The backward pass starts at the last layer. It needs that layer's activations, so it redoes the layer from its input.
4. It uses them for the gradients, then throws them away.
5. The same for layer 3, then 2, then 1. Only one layer is held in full at a time.

**Worked example: Llama 3 8B, one text of 2,048 tokens**

One layer keeps about 34 bytes for each token and each of the 4,096 hidden numbers. Its input alone is 2 bytes (BF16).

1. One layer in full: 34 x 2,048 x 4,096 = 285 MB.
2. Normal: 32 layers x 285 MB = **9.1 GB**.
3. Only the inputs: 32 x 2 x 2,048 x 4,096 = 537 MB.
4. Plus the one layer you are redoing: 537 + 285 = **822 MB**.
5. That is 11 times less.

**What does it cost?** The backward pass takes about twice as long as the forward pass. So a step is 1 + 2 = 3 parts, and you add one more forward pass: 4 parts. That is **a third more** computing.

### Use It

```python
from torch.utils.checkpoint import checkpoint

class Model(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for block in self.blocks:
            x = checkpoint(block, x,
                           use_reentrant=False)
        return x
```

- `use_reentrant=False` is the version that PyTorch recommends.
- Wrap whole transformer blocks. Wrapping single small layers saves little.
- With a Hugging Face model, one line is enough: `model.gradient_checkpointing_enable()`.

**Only as much as you need:** checkpoint every second block, and you save about half as much memory for half the extra time.

**Why this matters to you**

- If the OOM is in the forward pass, this is often the fix that saves the run.
- If the fixed 16 bytes per parameter already don't fit, checkpointing can't help. Do the sum first.

## Memory-Efficient Attention

In a transformer, every token looks at every other token. This is called **attention**. Written in the simple way, it builds a big table with one cell for each pair of tokens. If the text is twice as long, the table is **four** times as big.

<figure class="viz">
<svg viewBox="0 0 340 142" role="img" aria-hidden="true"><text class="s" x="86" y="14" text-anchor="middle">normal attention</text><text class="s" x="254" y="14" text-anchor="middle">fused attention</text><rect class="g" x="38" y="22" width="24" height="22"/><rect class="g" x="62" y="22" width="24" height="22"/><rect class="g" x="86" y="22" width="24" height="22"/><rect class="g" x="110" y="22" width="24" height="22"/><rect class="g" x="38" y="44" width="24" height="22"/><rect class="g" x="62" y="44" width="24" height="22"/><rect class="g" x="86" y="44" width="24" height="22"/><rect class="g" x="110" y="44" width="24" height="22"/><rect class="g" x="38" y="66" width="24" height="22"/><rect class="g" x="62" y="66" width="24" height="22"/><rect class="g" x="86" y="66" width="24" height="22"/><rect class="g" x="110" y="66" width="24" height="22"/><rect class="g" x="38" y="88" width="24" height="22"/><rect class="g" x="62" y="88" width="24" height="22"/><rect class="g" x="86" y="88" width="24" height="22"/><rect class="g" x="110" y="88" width="24" height="22"/><rect class="g" x="206" y="22" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="22" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="254" y="22" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="278" y="22" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="206" y="44" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="44" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="254" y="44" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="278" y="44" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="206" y="66" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="66" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="254" y="66" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="278" y="66" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="206" y="88" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="230" y="88" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="254" y="88" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><rect class="g" x="278" y="88" width="24" height="22" stroke-dasharray="4 3" style="fill:none"/><g class="vs vs5" style="--T:8s;--d:0.0s"><rect class="a" x="38" y="22" width="24" height="22"/><rect class="a" x="62" y="22" width="24" height="22"/><rect class="a" x="86" y="22" width="24" height="22"/><rect class="a" x="110" y="22" width="24" height="22"/><rect class="a" x="38" y="44" width="24" height="22"/><rect class="a" x="62" y="44" width="24" height="22"/><rect class="a" x="86" y="44" width="24" height="22"/><rect class="a" x="110" y="44" width="24" height="22"/><rect class="a" x="38" y="66" width="24" height="22"/><rect class="a" x="62" y="66" width="24" height="22"/><rect class="a" x="86" y="66" width="24" height="22"/><rect class="a" x="110" y="66" width="24" height="22"/><rect class="a" x="38" y="88" width="24" height="22"/><rect class="a" x="62" y="88" width="24" height="22"/><rect class="a" x="86" y="88" width="24" height="22"/><rect class="a" x="110" y="88" width="24" height="22"/><text class="ta" x="170" y="134" text-anchor="middle">1. Normal: the whole table is stored</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="206" y="22" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="230" y="22" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="206" y="44" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="230" y="44" width="24" height="22" stroke-dasharray="4 3"/><text class="ta" x="170" y="134" text-anchor="middle">2. Fused: compute one small tile</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="254" y="22" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="278" y="22" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="254" y="44" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="278" y="44" width="24" height="22" stroke-dasharray="4 3"/><text class="ta" x="170" y="134" text-anchor="middle">3. Use it, drop it, take the next</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="206" y="66" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="230" y="66" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="206" y="88" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="230" y="88" width="24" height="22" stroke-dasharray="4 3"/><text class="ta" x="170" y="134" text-anchor="middle">4. And the next</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="254" y="66" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="278" y="66" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="254" y="88" width="24" height="22" stroke-dasharray="4 3"/><rect class="a" x="278" y="88" width="24" height="22" stroke-dasharray="4 3"/><text class="ta" x="170" y="134" text-anchor="middle">5. Same answer, but no big table</text></g></svg>
<figcaption>Every word looks at every other word, so the table has tokens x tokens cells.</figcaption>
</figure>

- **What it is:** the same attention, computed in small tiles, so the big table is never stored.
- **Why it matters:** without it, long texts run out of memory very quickly.
- **How it came about:** FlashAttention (2022) showed how to do it, and it was faster too, because it moves less data.
- **What it can't do:** save computing. Every pair of tokens is still compared.

**The core idea, step by step** (follow the figure)

1. The simple way stores the whole table.
2. The better way computes one small tile.
3. It adds the tile to the result, drops it, and takes the next one.
4. And so on, until every tile is done.
5. The answer is the same, but the big table never existed.

**Worked example: how big is the table?**

A text of 4,096 tokens, a batch of 8, and 16 attention heads, in BF16 (2 bytes).

1. One table: 4,096 x 4,096 = 16.8 million cells.
2. For all heads and the batch: 16.8 million x 16 x 8 = 2.1 billion cells.
3. In memory: 2.1 billion x 2 bytes = **4.3 GB**, and that is for *one layer*.
4. With 8,192 tokens it would be 4 times more: **17 GB** per layer.

### Use It

PyTorch has this built in. You replace your own attention code with one call:

```python
import torch.nn.functional as F

# q, k, v: [batch, heads, tokens, head size]
out = F.scaled_dot_product_attention(
    q, k, v, is_causal=True)
```

PyTorch picks the fastest version your GPU supports. `is_causal=True` means that each token may only look at earlier ones, as in a chat model. If you build your own mask, or ask for the attention table itself, PyTorch may have to use the slow way.

**Why this matters to you**

- If you see `softmax(q @ k.transpose(...))` in a model, replace it. It is the easiest saving there is.
- How the fast versions work inside is a Phase 3 topic: [attention optimization](../../../Phase%203%20-%20LLM%20Inference%20%26%20GPU%20Performance/lessons/mod-004-transformer-optimization/lecture-notes/01-attention-optimization.md).

## When Nothing Else Fits: CPU Offloading

A computer usually has much more normal memory (RAM) than GPU memory. **Offloading** keeps some of the data there, and copies it to the GPU when it is needed.

**Worked example: why it is slow**

1. You move 9 GB of activations out, and later back in: 18 GB in total.
2. PCIe Gen4 copies about 32 GB per second at best.
3. 18 / 32 = **0.56 seconds** extra for every step. If your step took 0.5 seconds, it can now take twice as long.

```python
from torch.autograd.graph import save_on_cpu

# activations wait in CPU memory
with save_on_cpu(pin_memory=True):
    loss = criterion(model(x), y)
loss.backward()  # copied back when needed
```

**When to use it**

1. Try checkpointing first. Computing something again is usually faster than copying it.
2. Use offloading if you have one GPU, plenty of RAM, and time.
3. If you have several GPUs, [split the model](07-model-parallelism.md) instead.

## Practical Exercises

### Exercise 1: Will It Fit?

Without the calculator: can you train a model with 3 billion parameters on a 40 GB GPU, using Adam?

<details>
<summary>Answer</summary>

3 billion x 16 bytes = 48 GB, before activations. It doesn't fit. A smaller batch and checkpointing won't change that, because the fixed part alone is too big. LoRA, an 8-bit optimizer (3 billion x 10 bytes = 30 GB) or a second GPU would help.
</details>

### Exercise 2: Which Step?

Training runs one full step, then fails in the forward pass of step 2. Why not in step 1? What do you try first?

<details>
<summary>Answer</summary>

In step 1, Adam's notes don't exist yet. They are created by the first `optimizer.step()`, and then they stay. The forward pass of step 2 adds activations on top. Shrink the activations: BF16, efficient attention, a smaller batch with accumulation, or checkpointing.
</details>

### Exercise 3: Reduce the Memory

This loop runs out of memory. Fix it in three ways, and measure the peak after each one.

```python
for x, y in loader:  # batch size 128
    loss = F.cross_entropy(model(x), y)
    history.append(loss)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

Hints: one line keeps memory by mistake. Then use accumulation, `autocast` and `checkpoint`.

## Summary

In this lesson, you learned:

1. **What fills memory**: weights, gradients, optimizer state and activations
2. **Two rules**: 16 bytes per parameter to train with Adam, 2 bytes to serve in BF16
3. **Which step ran out**: the real peak comes in step 2, not step 1
4. **Fixes in order**: mixed precision, efficient attention, accumulation, checkpointing, then bigger changes
5. **Checkpointing**: about 11 times less activation memory, for a third more computing
6. **Efficient attention**: the same answer without the big table

## Key Takeaways

- **Do the sum before you rent a GPU**
- **Fixed part too big? Split the model.** Activations too big? Shrink them
- **Test three steps**, not one
- **`empty_cache()` is not a fix** for an OOM

## Further Reading

- [PyTorch: CUDA Memory Management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [Understanding CUDA Memory Usage](https://pytorch.org/docs/stable/torch_cuda_memory.html) - Memory snapshots
- [torch.utils.checkpoint](https://pytorch.org/docs/stable/checkpoint.html)
- [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) - The checkpointing paper
- [FlashAttention](https://arxiv.org/abs/2205.14135) - Attention without the big table

## Next Steps

Next, **GPU Performance Profiling and Optimization**: your model fits, so now make sure the GPU is never waiting.
