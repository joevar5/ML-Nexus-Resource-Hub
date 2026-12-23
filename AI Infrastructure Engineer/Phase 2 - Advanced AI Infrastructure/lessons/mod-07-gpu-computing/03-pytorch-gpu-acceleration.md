# Lesson 03: PyTorch GPU Acceleration

## Learning Objectives

By the end of this lesson, you will be able to:

1. Move PyTorch tensors and models efficiently between CPU and GPU
2. Implement mixed precision training with Automatic Mixed Precision (AMP)
3. Choose between FP32, FP16 and BF16 for your GPU
4. Write a complete training loop that runs on one GPU

## Introduction

PyTorch provides a high-level, Pythonic interface to GPU computing. While it abstracts away most CUDA complexity, understanding how PyTorch uses GPUs is essential for building efficient ML infrastructure.

- **What it is:** you write `x.to('cuda')`, and PyTorch runs the CUDA code for you.
- **Why it matters:** one line can make training many times faster, but copies, memory and precision decide whether you really get that speed.
- **How it came about:** PyTorch (from Facebook AI Research, around 2016-17) wraps NVIDIA's own GPU libraries (cuBLAS, cuDNN), so you get tuned kernels without writing CUDA.
- **What it can't do:** it can't hide the cost of copying data, running out of GPU memory, or a slow data pipeline. Lessons 04 and 05 teach you to find and fix those.

**The big picture** (what we do in this lesson):

1. Put your data and model on the GPU.
2. Use 16-bit numbers where safe, to go faster and use less memory.
3. Put both together in one training loop.

Two big topics have their own lessons: **memory** ([lesson 04](04-gpu-memory-management.md)) and **speed** ([lesson 05](05-gpu-performance-profiling.md)).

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

This lives in `torch.amp`. (Old code uses `torch.cuda.amp`, which PyTorch now warns about.)

```python
scaler = torch.amp.GradScaler('cuda')
for data, target in loader:
    optimizer.zero_grad()
    with torch.autocast('cuda', dtype=torch.float16):  # FP16 where it is safe
        loss = criterion(model(data.to(device)), target.to(device))
    scaler.scale(loss).backward()                      # scale loss, then gradients
    scaler.step(optimizer)                             # unscale, then update weights
    scaler.update()                                    # adjust the scale
```

### How AMP Works

```python
with torch.autocast('cuda', dtype=torch.float16):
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
if torch.cuda.is_bf16_supported(including_emulation=False):
    dtype = torch.bfloat16     # Ampere or newer: no scaler needed
else:
    dtype = torch.float16      # also create a GradScaler
with torch.autocast('cuda', dtype=dtype):
    loss = criterion(model(data), target)
```

### Sizes That Tensor Cores Like

FP16 is on, but nothing got faster? Check your layer sizes. Tensor Cores work on blocks of 8, so sizes that are a multiple of 8 fill them completely.

```python
nn.Linear(1001, 503)   # odd sizes: poor fit
nn.Linear(1024, 512)   # multiples of 8: fast
```

## Putting It Together: One Training Loop

This is the whole lesson in one function: the model and the data go to the GPU, and the forward pass runs in 16-bit where the GPU supports it.

```python
import torch

def train(model, loader, criterion, epochs=3):
    gpu = torch.cuda.is_available()
    device = 'cuda' if gpu else 'cpu'
    bf16 = gpu and torch.cuda.is_bf16_supported(
        including_emulation=False)
    dtype = (torch.bfloat16 if bf16 or not gpu
             else torch.float16)
    model = model.to(device)  # before optimizer
    optimizer = torch.optim.AdamW(
        model.parameters())
    # does nothing unless we use FP16
    scaler = torch.amp.GradScaler(
        device, enabled=dtype == torch.float16)

    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast(device, dtype):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()  # no waiting
        avg = total.item() / len(loader)
        print(f"epoch {epoch}: {avg:.3f}")
```

**Read it step by step**

1. Pick the device, then the number format: BF16 if the GPU really has it, else FP16. (`including_emulation=False` matters: PyTorch can imitate BF16 on older GPUs, but slowly.)
2. Move the model **before** you create the optimizer.
3. Move each batch to the same device as the model.
4. Only the forward pass and the loss go inside `autocast`.
5. With BF16 the scaler is switched off, so the same loop works on every GPU.
6. Add up the loss on the GPU, and read it once per epoch. Reading it every step makes the CPU wait.

**What usually goes wrong**

| What you see | Cause | Fix |
|---|---|---|
| "Expected all tensors to be on the same device" | the model is on the GPU, the batch is not (or the other way round) | `.to(device)` on both |
| Loss becomes `nan` in FP16 | a number was too big or too small | use `GradScaler`, or BF16 |
| "CUDA out of memory" | something needs more memory than you have | [lesson 04](04-gpu-memory-management.md) |
| The GPU is often idle | it waits for data, or for the CPU | [lesson 05](05-gpu-performance-profiling.md) |

## Practical Exercises

### Exercise 1: GPU Training Loop

Take the loop above and add a validation pass after each epoch. Use `model.eval()` and `torch.no_grad()`, and print the validation loss.

### Exercise 2: Compare Precisions

Time 100 steps in FP32, then 100 steps in BF16 or FP16. Call `torch.cuda.synchronize()` before you read the clock. How much faster is it on your GPU?

## Summary

In this lesson, you learned:

1. **Moving data and models**: everything must be on the same device
2. **Mixed precision**: 16-bit for the heavy maths, 32-bit where it matters
3. **BF16 or FP16**: BF16 on Ampere and newer; FP16 with `GradScaler` on older GPUs
4. **One training loop** that works on any GPU, and on a CPU too

## Key Takeaways

- **Use mixed precision** on GPUs with Tensor Cores, and measure the speed-up
- **Move the model first**, then create the optimizer
- **Don't read the loss every step**: `.item()` makes the CPU wait

## Further Reading

- [PyTorch CUDA Semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) - The 2017 paper

## Next Steps

Next, **GPU Memory Management**: what fills the GPU, and what to do when it runs out.
