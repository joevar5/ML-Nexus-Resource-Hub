# Lesson 03: PyTorch GPU Acceleration

## Learning Objectives

By the end of this lesson, you will be able to:

1. Move PyTorch tensors and models efficiently between CPU and GPU
2. Implement mixed precision training with Automatic Mixed Precision (AMP)
3. Profile GPU memory usage and identify memory bottlenecks
4. Optimize GPU utilization in PyTorch training loops
5. Troubleshoot common GPU-related errors and performance issues
6. Use PyTorch profiler to identify performance bottlenecks

## Introduction

PyTorch provides a high-level, Pythonic interface to GPU computing. While it abstracts away most CUDA complexity, understanding how PyTorch uses GPUs is essential for building efficient ML infrastructure.

- **What it is:** you write `x.to('cuda')`, and PyTorch runs the CUDA code for you.
- **Why it matters:** one line can make training many times faster, but copies, memory and precision decide whether you really get that speed.
- **How it came about:** PyTorch (from Facebook AI Research, around 2016-17) wraps NVIDIA's own GPU libraries (cuBLAS, cuDNN), so you get tuned kernels without writing CUDA.
- **What it can't do:** it can't hide the cost of copying data, running out of GPU memory, or a slow data pipeline. Those are what this lesson teaches you to find and fix.

**The big picture** (what we do in this lesson):

1. Put your data and model on the GPU.
2. Use 16-bit numbers where safe, to go faster and use less memory.
3. Watch GPU memory so you don't run out.
4. Profile to find what is really slow.
5. Feed the GPU fast enough that it never waits.

## Moving Data to GPU

A **tensor** is PyTorch's array of numbers. It lives in either CPU memory or GPU memory, and the GPU can only work on tensors that are already in GPU memory.

<figure class="viz">
<svg viewBox="0 0 340 190" role="img" aria-hidden="true"><rect class="g" x="10" y="10" width="160" height="28" rx="14"/><text class="t" x="90" y="28" text-anchor="middle">x = randn(...)</text><text class="s" x="182" y="28">tensor sits in CPU memory</text><line class="gl" x1="90" y1="38" x2="90" y2="46"/><rect class="g" x="10" y="46" width="160" height="28" rx="14"/><text class="t" x="90" y="64" text-anchor="middle">x = x.to('cuda')</text><text class="s" x="182" y="64">copy over to the GPU</text><line class="gl" x1="90" y1="74" x2="90" y2="82"/><rect class="g" x="10" y="82" width="160" height="28" rx="14"/><text class="t" x="90" y="100" text-anchor="middle">z = x @ x</text><text class="s" x="182" y="100">runs on GPU, no copy</text><line class="gl" x1="90" y1="110" x2="90" y2="118"/><rect class="g" x="10" y="118" width="160" height="28" rx="14"/><text class="t" x="90" y="136" text-anchor="middle">z.cpu()</text><text class="s" x="182" y="136">copy result back</text><line class="gl" x1="90" y1="146" x2="90" y2="154"/><rect class="g" x="10" y="154" width="160" height="28" rx="14"/><text class="t" x="90" y="172" text-anchor="middle">print / save</text><text class="s" x="182" y="172">needs CPU memory</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="10" width="160" height="28" rx="14"/><text class="ta" x="90" y="28" text-anchor="middle">x = randn(...)</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="10" y="46" width="160" height="28" rx="14"/><text class="ta" x="90" y="64" text-anchor="middle">x = x.to('cuda')</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="10" y="82" width="160" height="28" rx="14"/><text class="ta" x="90" y="100" text-anchor="middle">z = x @ x</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="10" y="118" width="160" height="28" rx="14"/><text class="ta" x="90" y="136" text-anchor="middle">z.cpu()</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="10" y="154" width="160" height="28" rx="14"/><text class="ta" x="90" y="172" text-anchor="middle">print / save</text></g></svg>
<figcaption>Every .to() or .cpu() is a copy between CPU and GPU. Copy once, then keep working on the GPU.</figcaption>
</figure>

Three ways to put a tensor on the GPU:

| Way | Who decides the device | Copies data? | Use it when |
|---|---|---|---|
| `x.cuda()` | the word `cuda`, fixed in the code | yes, from CPU | quick scripts |
| `x.to(device)` | one `device` variable you pass in | yes (does nothing if already there) | real code, runs on CPU too |
| `torch.randn(..., device=device)` | the same `device` variable | no, built in place | creating new tensors |

Example: `torch.randn(1000, 1000, device=device)` builds on the GPU directly. `torch.randn(1000, 1000).cuda()` builds on the CPU first, then copies.

**Why this matters to you**

- Create tensors on the GPU directly. Every copy between CPU and GPU costs time.
- Set `device` once and pass it around, so the same code runs with or without a GPU.
- Keep results on the GPU until you really need them on the CPU (printing, saving).

### Basic Tensor Operations

```python
x = torch.randn(1000, 1000)                 # starts on the CPU
x = x.to('cuda')                            # copy to the GPU
y = torch.randn(1000, 1000, device='cuda')  # create on the GPU (no copy)
result = (x @ y).cpu()                      # back to the CPU only when needed
```

### Device-Agnostic Code

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = torch.randn(1000, 1000, device=device)  # same code runs with or without a GPU
```

### Multi-GPU Selection

```python
print(torch.cuda.device_count())            # how many GPUs
x = torch.randn(1000, device='cuda:1')      # put this tensor on GPU 1
```

## Moving Models to GPU

A **model** is a stack of layers that hold **parameters** (the weights it learns). Moving a model moves all of them at once. Training then repeats the same five steps for every batch.

<figure class="viz">
<svg viewBox="0 0 340 190" role="img" aria-hidden="true"><rect class="g" x="10" y="10" width="160" height="28" rx="14"/><text class="t" x="90" y="28" text-anchor="middle">data.to(device)</text><text class="s" x="182" y="28">batch copied to GPU</text><line class="gl" x1="90" y1="38" x2="90" y2="46"/><rect class="g" x="10" y="46" width="160" height="28" rx="14"/><text class="t" x="90" y="64" text-anchor="middle">model(data)</text><text class="s" x="182" y="64">forward pass on GPU</text><line class="gl" x1="90" y1="74" x2="90" y2="82"/><rect class="g" x="10" y="82" width="160" height="28" rx="14"/><text class="t" x="90" y="100" text-anchor="middle">criterion(out, y)</text><text class="s" x="182" y="100">how wrong the output is</text><line class="gl" x1="90" y1="110" x2="90" y2="118"/><rect class="g" x="10" y="118" width="160" height="28" rx="14"/><text class="t" x="90" y="136" text-anchor="middle">loss.backward()</text><text class="s" x="182" y="136">gradients, on GPU</text><line class="gl" x1="90" y1="146" x2="90" y2="154"/><rect class="g" x="10" y="154" width="160" height="28" rx="14"/><text class="t" x="90" y="172" text-anchor="middle">optimizer.step()</text><text class="s" x="182" y="172">weights get updated</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="10" width="160" height="28" rx="14"/><text class="ta" x="90" y="28" text-anchor="middle">data.to(device)</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="10" y="46" width="160" height="28" rx="14"/><text class="ta" x="90" y="64" text-anchor="middle">model(data)</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="10" y="82" width="160" height="28" rx="14"/><text class="ta" x="90" y="100" text-anchor="middle">criterion(out, y)</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="10" y="118" width="160" height="28" rx="14"/><text class="ta" x="90" y="136" text-anchor="middle">loss.backward()</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="10" y="154" width="160" height="28" rx="14"/><text class="ta" x="90" y="172" text-anchor="middle">optimizer.step()</text></g></svg>
<figcaption>One training step. Only the first line copies data; the rest stays on the GPU.</figcaption>
</figure>

A tensor and a model behave differently when you move them:

| | `tensor.to(device)` | `model.to(device)` |
|---|---|---|
| What it moves | one tensor | every parameter and buffer in the model |
| Changes the original? | no, returns a new tensor | yes, moves it in place |
| What you write | `x = x.to(device)` | `model.to(device)` is enough |

Example: forgetting `x = ` leaves `x` on the CPU, and the next line fails with a "same device" error.

**Why this matters to you**

- Move the model once, before training. Move each batch inside the loop.
- Model and data must be on the same device, or PyTorch raises a device-mismatch error.
- Build the optimizer after moving the model, as a safe habit.

### Basic Model Transfer

```python
model = nn.Sequential(nn.Linear(1000, 500), nn.ReLU(), nn.Linear(500, 10))
model = model.to(device)    # every weight is now on the GPU
```

### Training Loop with GPU

```python
for data, target in loader:
    data, target = data.to(device), target.to(device)  # 1. batch to the GPU
    optimizer.zero_grad()
    loss = criterion(model(data), target)              # 2. forward pass + loss
    loss.backward()                                    # 3. gradients
    optimizer.step()                                   # 4. update the weights
```

### Non-Blocking Transfers

```python
loader = DataLoader(dataset, batch_size=32, pin_memory=True, num_workers=4)
data = data.to(device, non_blocking=True)   # copy overlaps with CPU work
```

## Mixed Precision Training

**Precision** is how many bits store each number. Fewer bits means less memory and faster maths, but a smaller range and fewer digits. **Mixed precision** uses 16-bit numbers where that is safe and 32-bit where it is not. **Tensor Cores** are the special matrix-multiply units on NVIDIA GPUs that make 16-bit maths fast.

<figure class="viz">
<svg viewBox="0 0 340 314" role="img" aria-hidden="true"><text class="s" x="80" y="16" text-anchor="middle">FP32: exact, slower</text><text class="s" x="260" y="16" text-anchor="middle">FP16: fast, small range</text><rect class="g" x="190" y="36" width="140" height="28" rx="14"/><text class="t" x="260.0" y="54" text-anchor="middle">1  forward</text><text class="s" x="260.0" y="81" text-anchor="middle">matmuls on an FP16 copy</text><path class="gl" fill="none" d="M190,50 H170 V106 H150"/><rect class="g" x="10" y="92" width="140" height="28" rx="14"/><text class="t" x="80.0" y="110" text-anchor="middle">2  loss</text><text class="s" x="80.0" y="137" text-anchor="middle">back to FP32, accurate</text><path class="gl" fill="none" d="M150,106 H170 V162 H190"/><rect class="g" x="190" y="148" width="140" height="28" rx="14"/><text class="t" x="260.0" y="166" text-anchor="middle">3  backward</text><text class="s" x="260.0" y="193" text-anchor="middle">loss x 65536 first</text><path class="gl" fill="none" d="M190,162 H170 V218 H150"/><rect class="g" x="10" y="204" width="140" height="28" rx="14"/><text class="t" x="80.0" y="222" text-anchor="middle">4  unscale grads</text><text class="s" x="80.0" y="249" text-anchor="middle">grads / 65536, true size</text><path class="gl" fill="none" d="M150,218 H164 V274 H150"/><rect class="g" x="10" y="260" width="140" height="28" rx="14"/><text class="t" x="80.0" y="278" text-anchor="middle">5  update weights</text><text class="s" x="80.0" y="305" text-anchor="middle">FP32 master copy changes</text><g class="vs vs5" style="--T:10s;--d:0s"><rect class="a" x="190" y="36" width="140" height="28" rx="14"/><text class="ta" x="260.0" y="54" text-anchor="middle">1  forward</text></g><g class="vs vs5" style="--T:10s;--d:2s"><path fill="none" stroke="#f0a020" stroke-width="2" d="M190,50 H170 V106 H150"/><rect class="a" x="10" y="92" width="140" height="28" rx="14"/><text class="ta" x="80.0" y="110" text-anchor="middle">2  loss</text></g><g class="vs vs5 k" style="--T:10s;--d:4s"><path fill="none" stroke="#f0a020" stroke-width="2" d="M150,106 H170 V162 H190"/><rect class="a" x="190" y="148" width="140" height="28" rx="14"/><text class="ta" x="260.0" y="166" text-anchor="middle">3  backward</text></g><g class="vs vs5" style="--T:10s;--d:6s"><path fill="none" stroke="#f0a020" stroke-width="2" d="M190,162 H170 V218 H150"/><rect class="a" x="10" y="204" width="140" height="28" rx="14"/><text class="ta" x="80.0" y="222" text-anchor="middle">4  unscale grads</text></g><g class="vs vs5" style="--T:10s;--d:8s"><path fill="none" stroke="#f0a020" stroke-width="2" d="M150,218 H164 V274 H150"/><rect class="a" x="10" y="260" width="140" height="28" rx="14"/><text class="ta" x="80.0" y="278" text-anchor="middle">5  update weights</text></g></svg>
<figcaption>Fast FP16 does the heavy maths. FP32 keeps the loss and weights exact. Scaling stops tiny gradients rounding to zero.</figcaption>
</figure>

The three formats people confuse:

| Format | Bits | Largest value | Needs GradScaler? | Fast on |
|---|---|---|---|---|
| FP32 | 32 | about 3.4e38 | no | any GPU (baseline) |
| FP16 | 16 | 65,504 | yes | Volta and newer |
| BF16 | 16 | about 3.4e38 (same as FP32) | no | Ampere and newer |

Example: FP16 cannot store 70,000 (it overflows). BF16 can, but keeps fewer digits.

**Why this matters to you**

- On Ampere or newer, try BF16 autocast first. It needs no scaler.
- On older Tensor Core GPUs, use FP16 with `GradScaler`.
- The 2-3x speedup is a best case. Check it with a benchmark on your own model.

### What is Mixed Precision?

Mixed precision uses both FP16 (16-bit floating point) and FP32 (32-bit floating point):

```
FP16 (half precision): forward and backward maths. Half the memory, faster on Tensor Cores.
FP32 (full precision): master weights, loss scaling, optimizer updates.
```

### Automatic Mixed Precision (AMP)

**Automatic Mixed Precision (AMP) in plain words:** you do not pick FP16 or FP32 for each operation yourself. You wrap the forward pass in `autocast`, and PyTorch chooses for every operation from a built-in list.

- **Runs in FP16:** the heavy, safe work: matrix multiplies, linear layers, convolutions.
- **Stays in FP32:** the sensitive work: softmax, loss functions, normalization layers, big sums.
- **`GradScaler`:** only needed for FP16. It scales the loss up so tiny gradients do not round to zero, then scales them back down before the weight update.
- **What you add to a normal loop:** the `autocast` block and the three `scaler` lines. Nothing else changes.

Without AMP you would call `model.half()` and hope nothing overflows. AMP is the safe version of that.

PyTorch provides `torch.cuda.amp` for easy mixed precision training:

```python
scaler = GradScaler()
for data, target in loader:
    optimizer.zero_grad()
    with autocast():                                   # FP16 where it is safe
        loss = criterion(model(data.to(device)), target.to(device))
    scaler.scale(loss).backward()                      # scale loss, then gradients
    scaler.step(optimizer)                             # unscale, then update weights
    scaler.update()                                    # adjust the scale
```

### How AMP Works

```python
with autocast():
    z = torch.mm(x, y)                  # matrix multiply runs in FP16
    loss = F.cross_entropy(z, target)   # stays FP32 (needs the precision)
# GradScaler: loss * 65536 before backward, gradients / 65536 before the update
```

### BFloat16 (Brain Floating Point)

```python
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    loss = criterion(model(data), target)
loss.backward()      # no scaler needed: BF16 has FP32's range
optimizer.step()
```

### Comparing Precision Types

```python
def timeit(fn, n=100):
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return time.time() - t

with torch.no_grad():
    fp32 = timeit(lambda: model(data))
    with torch.autocast('cuda', dtype=torch.float16):  fp16 = timeit(lambda: model(data))
    with torch.autocast('cuda', dtype=torch.bfloat16): bf16 = timeit(lambda: model(data))
print(f"FP16 {fp32/fp16:.1f}x, BF16 {fp32/bf16:.1f}x faster than FP32")
```

### Which Precision Should I Use?

| Format | Use it for | Avoid it for |
|---|---|---|
| **FP32** | The safe default. Master weights, the loss and optimizer updates always stay FP32. Also debugging NaNs, small models, and GPUs without Tensor Cores. | Nothing is wrong with it, it is just slower and uses 2x the memory. |
| **FP16** | Training on Volta or Turing GPUs (V100, T4) with `autocast` + `GradScaler`. Also inference of a finished model, where `model.half()` is common. | Training without `GradScaler`. Values above 65,504 overflow. |
| **BF16** | Training on Ampere or newer (A100, H100, RTX 30 and 40 series), especially large models and LLMs where FP16 overflows. | Older GPUs (V100, T4 have no native BF16). Work that needs fine detail, since BF16 keeps only about 3 digits. |

Pick in this order:

1. Ampere or newer GPU? Use **BF16** autocast. No scaler.
2. Volta or Turing GPU? Use **FP16** autocast with `GradScaler`.
3. Older GPU, or running on CPU? Stay in **FP32**.
4. Loss turns into NaN with FP16? Try BF16 or FP32 to see if precision is the cause.

```python
if torch.cuda.is_bf16_supported():
    dtype = torch.bfloat16     # Ampere or newer: no scaler needed
else:
    dtype = torch.float16      # also create a GradScaler
with torch.autocast('cuda', dtype=dtype):
    loss = criterion(model(data), target)
```

## GPU Memory Management

Memory management is one of the core GPU skills, next to speed and data feeding. A speed problem makes training slow. A memory problem stops it. GPU memory is small and fixed, and training fills it in stages. When it runs out you get an **OOM** (out of memory) error. Training fills it with weights, gradients, optimizer state and activations; inference with weights and the KV cache. Plan by sizing each piece.

<figure class="viz">
<svg viewBox="0 0 340 134" role="img" aria-hidden="true"><text class="s" x="125" y="26" text-anchor="middle">fixed: 16 bytes x 8B parameters = 128 GB</text><rect class="g" x="10" y="40" width="57.6" height="40"/><text class="t" x="38.8" y="64" text-anchor="middle">Weights</text><text class="s" x="38.8" y="96" text-anchor="middle">32 GB</text><rect class="g" x="67.6" y="40" width="57.6" height="40"/><text class="t" x="96.4" y="64" text-anchor="middle">Grads</text><text class="s" x="96.4" y="96" text-anchor="middle">32 GB</text><rect class="g" x="125.2" y="40" width="115.2" height="40"/><text class="t" x="182.8" y="64" text-anchor="middle">Optimizer (Adam)</text><text class="s" x="182.8" y="96" text-anchor="middle">64 GB</text><rect class="g" x="240.4" y="40" width="84" height="40" stroke-dasharray="4 3"/><text class="t" x="282.4" y="64" text-anchor="middle">Activations</text><text class="s" x="282.4" y="96" text-anchor="middle">varies</text><line class="gl" x1="154" y1="32" x2="154" y2="92" stroke-dasharray="3 3"/><text class="s" x="154" y="108" text-anchor="middle">one 80 GB GPU ends here</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="40" width="57.6" height="40"/><text class="ta" x="38.8" y="64" text-anchor="middle">Weights</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="67.6" y="40" width="57.6" height="40"/><text class="ta" x="96.4" y="64" text-anchor="middle">Grads</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="125.2" y="40" width="115.2" height="40"/><text class="ta" x="182.8" y="64" text-anchor="middle">Optimizer (Adam)</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="240.4" y="40" width="84" height="40" stroke-dasharray="4 3"/><text class="ta" x="282.4" y="64" text-anchor="middle">Activations</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><line x1="154" y1="32" x2="154" y2="92" stroke="#f0a020" stroke-width="2.5"/><text class="ta" x="154" y="126" text-anchor="middle" style="font-size:11px">128 GB does not fit in 80 GB</text></g></svg>
<figcaption>Training an 8B-parameter model with Adam: weights, gradients and optimizer state alone are 128 GB, before activations.</figcaption>
</figure>

- **What it is:** knowing what fills GPU memory (VRAM) and what to shrink, move or split when it doesn't fit.
- **Why it matters:** compute sets how *fast* you train; memory sets *whether* you can, and caps model size, batch and sequence length.
- **How it came about:** models grew from 110M parameters (BERT, 2018) to billions, while GPUs went from 32 GB (V100) to only 80 GB (H100). Hence checkpointing (2016), mixed precision (2017), ZeRO (2019) and LoRA (2021).
- **What it can't do:** no trick adds memory. Each fix costs speed (checkpointing), some accuracy (quantization) or more GPUs (sharding).

**1. What fills GPU memory** (N = number of parameters)

| # | Piece | Bytes | Used in |
|---|---|---|---|
| 1 | **Weights** | N x 4 (FP32), 2 (BF16), 1 (INT8), 0.5 (INT4) | training, inference |
| 2 | **Gradients** | N x 4 (FP32) or 2 (BF16) | training |
| 3 | **Optimizer state** | Adam: N x 8 (two FP32 moments), plus N x 4 FP32 master weights in mixed precision | training |
| 4 | **Activations** | about 34 x tokens x hidden size x layers (BF16) | training |
| 5 | **KV cache** | 2 (K and V) x layers x KV heads x head dim x tokens x 2 bytes | inference |
| 6 | **Allocator cache + CUDA context** | +10-20% | always |

Rows 1-3 are fixed by model size. Rows 4-5 grow with batch x sequence length, so they are the ones you tune. Row 6 is PyTorch's caching allocator, not the KV cache.

**2. Two rules of thumb**

1. **Train with Adam: 16 bytes per parameter**, before activations. FP32: 4 + 4 + 8. Mixed precision: 2 + 2 + 4 + 8.
2. **Serve in BF16: 2 bytes per parameter**, plus the KV cache.

**3. Worked example: Llama 3 8B** (32 layers, hidden 4,096, 8 KV heads of dim 128)

| Piece | Math | Memory |
|---|---|---|
| Train: weights + gradients + Adam | 8B x 16 bytes | **128 GB** |
| Train: activations (batch 1, 2K tokens) | 34 x 2,048 x 4,096 x 32 | ~9 GB |
| Serve: weights (BF16) | 8B x 2 bytes | **16 GB** |
| Serve: KV cache per token | 2 x 32 x 8 x 128 x 2 bytes | 128 KB |
| Serve: KV cache, 32 users x 8K tokens | 128 KB x 262,144 tokens | ~34 GB |

Training does not fit on one 80 GB GPU. Mixed precision does not lower the 128 GB (it swaps FP32 weights for an FP32 master copy); it shrinks activations and runs faster. In serving, the KV cache, not the weights, often limits how many users fit.

**4. Ways to make it fit** (biggest savings first)

| # | Fix | Shrinks | 8B example | Cost |
|---|---|---|---|---|
| 1 | Shard over GPUs (FSDP, ZeRO-3) | weights, gradients, optimizer | 128 GB -> 16 GB per GPU on 8 GPUs | network traffic |
| 2 | LoRA / QLoRA | gradients, optimizer (train ~0.5% of weights) | weights 16 GB (BF16) or ~5 GB (4-bit) | slightly below full fine-tune |
| 3 | 8-bit optimizer | optimizer | 64 GB -> 16 GB | minor |
| 4 | Gradient checkpointing | activations | ~9 GB -> ~1 GB | ~33% more compute |
| 5 | Smaller batch + gradient accumulation | activations | scales with batch | more steps |
| 6 | Quantize weights (INT8, INT4) | serving weights | 16 -> 8 -> 4 GB | small accuracy loss |
| 7 | FP8 KV cache, PagedAttention (vLLM) | KV cache | 34 GB -> 17 GB with FP8 | small accuracy loss |

**Try it: memory calculator.** Pick a model, task and GPU to see where the memory goes and whether it fits.

<div id="memory-calculator" data-memcalc></div>

**5. Plan your memory**

1. Count the parameters (N).
2. Fixed cost: 16 x N bytes to train with Adam, 2 x N to serve in BF16.
3. Add activations (training) or KV cache (serving): measure one batch with `max_memory_allocated()`, or use the calculator.
4. Add 10-20% headroom.
5. Over budget? Apply the fixes above, in order.

**6. Read PyTorch's numbers**

| Number | What it counts | Who sees it | Example |
|---|---|---|---|
| `memory_allocated()` | tensors alive right now | PyTorch | drops when you `del` a tensor |
| `memory_reserved()` | memory PyTorch took from the GPU and keeps for reuse | PyTorch | stays high after the `del` |
| `nvidia-smi` "used" | reserved memory plus CUDA's own overhead | the whole machine | always a bit above reserved |

**Why this matters to you**

1. Do the arithmetic before you rent GPUs: 16 bytes per parameter tells you in seconds whether a model trains on one card.
2. Watch the **peak** (`max_memory_allocated`), not the current value. The peak causes OOM.
3. `empty_cache()` returns unused memory to the GPU. It does not make a model fit.
4. Run validation under `torch.no_grad()` so activations are not stored.

### Monitoring Memory Usage

```python
torch.cuda.memory_allocated() / 1024**3      # GB used by tensors right now
torch.cuda.max_memory_allocated() / 1024**3  # peak (this is what causes OOM)
torch.cuda.memory_reserved() / 1024**3       # GB PyTorch holds in its cache
torch.cuda.reset_peak_memory_stats()         # start measuring the peak again
```

### Memory Profiling During Training

```python
torch.cuda.reset_peak_memory_stats()
for step, (data, target) in enumerate(loader):
    ...  # normal training step
    if step % 10 == 0:
        print(f"peak so far: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
```

### Handling Out of Memory (OOM) Errors

Step by step, try these in order and stop when it fits:

1. Lower the batch size, or keep it with gradient accumulation (below).
2. Turn on mixed precision to shrink activations.
3. Use gradient checkpointing: recompute activations instead of storing them.
4. Drop references you no longer need, then clear the cache between phases.

```python
# Fix 1: gradient accumulation (small batches, big effective batch)
for i, (data, target) in enumerate(loader):
    loss = criterion(model(data.to(device)), target.to(device)) / 4
    loss.backward()
    if (i + 1) % 4 == 0:
        optimizer.step(); optimizer.zero_grad()

# Fix 2: gradient checkpointing (recompute activations instead of storing them)
from torch.utils.checkpoint import checkpoint
x = checkpoint(layer, x)

# Fix 3: free what you no longer use
del output
torch.cuda.empty_cache()
```

### Memory-Efficient Training Techniques

```python
@torch.no_grad()      # validation: do not store activations
def validate(model, loader, criterion, device):
    model.eval()
    return sum(criterion(model(x.to(device)), y.to(device)).item() for x, y in loader) / len(loader)

optimizer.zero_grad(set_to_none=True)   # faster and uses less memory
```

## Performance Profiling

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

1. Sort by `cuda_time_total` (or `self_cuda_time_total` to leave out time spent in child ops).
2. Look at the top 3-5 rows and their `# of Calls`.
3. Match the pattern:

| You see | Means | Try |
|---|---|---|
| `aten::copy_` | CPU-GPU copies | keep data on GPU, pinned memory |
| 1000s of tiny kernels | launch overhead | bigger batch, `torch.compile` |
| GPU gaps in trace | waiting for data | more workers (next section) |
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

### Memory Profiling

```python
with profile(
        activities=[ProfilerActivity.CUDA],
        profile_memory=True) as prof:
    ...  # a few training steps

print(prof.key_averages().table(
    sort_by="self_cuda_memory_usage",
    row_limit=5))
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

## Common Performance Issues

Most slow training comes from a short list of causes. A **synchronization** is a point where the CPU waits for the GPU to finish, such as `.item()` or `.cpu()`.

<figure class="viz">
<svg viewBox="0 0 340 190" role="img" aria-hidden="true"><rect class="g" x="10" y="10" width="160" height="28" rx="14"/><text class="t" x="90" y="28" text-anchor="middle">GPU use &lt; 80%?</text><text class="s" x="182" y="28">check nvidia-smi -l 1</text><line class="gl" x1="90" y1="38" x2="90" y2="46"/><rect class="g" x="10" y="46" width="160" height="28" rx="14"/><text class="t" x="90" y="64" text-anchor="middle">Slow data loading?</text><text class="s" x="182" y="64">more workers, pin_memory</text><line class="gl" x1="90" y1="74" x2="90" y2="82"/><rect class="g" x="10" y="82" width="160" height="28" rx="14"/><text class="t" x="90" y="100" text-anchor="middle">Batch too small?</text><text class="s" x="182" y="100">raise it if memory allows</text><line class="gl" x1="90" y1="110" x2="90" y2="118"/><rect class="g" x="10" y="118" width="160" height="28" rx="14"/><text class="t" x="90" y="136" text-anchor="middle">Slow CPU prep?</text><text class="s" x="182" y="136">move to GPU or simplify</text><line class="gl" x1="90" y1="146" x2="90" y2="154"/><rect class="g" x="10" y="154" width="160" height="28" rx="14"/><text class="t" x="90" y="172" text-anchor="middle">Hidden syncs?</text><text class="s" x="182" y="172">drop .item() and .cpu()</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="10" y="10" width="160" height="28" rx="14"/><text class="ta" x="90" y="28" text-anchor="middle">GPU use &lt; 80%?</text></g><g class="vs vs5 k" style="--T:8s;--d:1.6s"><rect class="a" x="10" y="46" width="160" height="28" rx="14"/><text class="ta" x="90" y="64" text-anchor="middle">Slow data loading?</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="10" y="82" width="160" height="28" rx="14"/><text class="ta" x="90" y="100" text-anchor="middle">Batch too small?</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="10" y="118" width="160" height="28" rx="14"/><text class="ta" x="90" y="136" text-anchor="middle">Slow CPU prep?</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="10" y="154" width="160" height="28" rx="14"/><text class="ta" x="90" y="172" text-anchor="middle">Hidden syncs?</text></g></svg>
<figcaption>Check in this order and fix the first thing that applies.</figcaption>
</figure>

| Symptom | Likely cause | First fix |
|---|---|---|
| GPU use under 80% | slow data loading, small batch, or syncs | more workers, bigger batch, no `.item()` in the loop |
| OOM with memory seemingly free | fragmentation (memory split into small gaps) | reuse buffers, empty the cache |
| FP16 is not faster | sizes not a multiple of 8, or no Tensor Cores | pad sizes, check the GPU |

**Why this matters to you**

- Run `nvidia-smi -l 1` first. It tells you whether the GPU is actually busy.
- Fix the first cause that applies, then measure again.

### Issue 1: Low GPU Utilization

```python
losses.append(loss.item())      # bad: waits for the GPU every step
losses.append(loss.detach())    # good: stays on the GPU
mean_loss = torch.stack(losses).mean().item()   # one wait at the end
```

### Issue 2: Memory Fragmentation

```python
torch.cuda.empty_cache()                                    # release cached blocks
buffer = torch.empty(shape, device=device)                  # allocate once, reuse it
torch.cuda.set_per_process_memory_fraction(0.8, device=0)   # cap memory use
```

### Issue 3: Slow Mixed Precision

```python
nn.Linear(1001, 503)   # odd sizes: poor Tensor Core use
nn.Linear(1024, 512)   # multiples of 8: fast
```

## Practical Exercises

### Exercise 1: GPU Training Loop

Implement a complete training loop with GPU support:

```python
def train_model(model, train_loader, val_loader, epochs=10):
    """GPU + mixed precision + memory tracking + validation."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Your code here
```

### Exercise 2: Memory Optimization

```python
# TODO: reduce the memory this loop uses
for data, target in data_loader:
    loss = F.cross_entropy(model(data), target)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
# Hints: gradient accumulation, mixed precision, memory tracking
```

### Exercise 3: Profile and Optimize

```python
# TODO: profile this loop, find the problem, fix it
for data, target in data_loader:
    loss = F.cross_entropy(model(data.to(device)), target.to(device))
    print(loss.item())      # problematic: forces a sync every step
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

## Summary

In this lesson, you learned:

1. **GPU Data Transfer**: Moving tensors and models to GPU, device-agnostic code
2. **Mixed Precision**: FP16/BF16 training with AMP for 2-3x speedup
3. **Memory Management**: Monitoring, profiling, and optimizing GPU memory
4. **Performance Profiling**: Using PyTorch Profiler to find bottlenecks
5. **Data Loading**: Optimizing DataLoader for GPU training
6. **Common Issues**: Identifying and fixing GPU performance problems

## Key Takeaways

- **Always use mixed precision** on modern GPUs (Volta+) for free speedup
- **Pin memory + num_workers** for efficient data loading
- **Avoid synchronization** (.item(), .cpu()) in training loops
- **Profile first, optimize second** - use profiler to find real bottlenecks
- **Memory is precious** - use gradient checkpointing for large models
- **Batch size matters** - larger batches improve GPU utilization

## Further Reading

- [PyTorch CUDA Semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

## Next Steps

In the next lesson, **Distributed Training Fundamentals**, we'll explore how to scale training across multiple GPUs and multiple machines using PyTorch's distributed training capabilities.
