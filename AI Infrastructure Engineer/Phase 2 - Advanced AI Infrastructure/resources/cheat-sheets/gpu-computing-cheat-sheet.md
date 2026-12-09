---
deck: infra/p2-gpu-computing.deck.json
read: 7
---

# GPU Computing & Distributed Training Cheat Sheet

Quick reference for CUDA basics, PyTorch on GPUs, multi-GPU training, memory and profiling. Covers Module 07.

## Mental Model

- A GPU is **thousands of simple cores** plus **very fast memory**. Most ML ops are limited by memory bandwidth, not maths.
- **Keep it fed:** if GPU util is low, the input pipeline or the CPU is the bottleneck.
- **Use low precision:** bf16 / fp16 run on tensor cores and halve memory.
- **Scale out in this order:** DDP → FSDP → pipeline → tensor parallel. Each step adds communication.

## GPU Vocabulary

| Term | Meaning |
|---|---|
| SM | Streaming Multiprocessor, the core compute block |
| Warp | 32 threads executing the same instruction |
| Tensor Core | Matrix-multiply unit for fp16/bf16/tf32/fp8 |
| HBM | On-package GPU memory (A100: ~2 TB/s, H100: ~3.3 TB/s) |
| Shared memory | Fast per-SM scratchpad, shared by a block |
| NVLink | Fast GPU-to-GPU link inside a node |
| Occupancy | Active warps ÷ max warps per SM |

## CUDA in One Screen

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];                    // bounds check
}

cudaMalloc(&d_a, n * sizeof(float));
cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice);
int threads = 256, blocks = (n + threads - 1) / threads;
add<<<blocks, threads>>>(d_a, d_b, d_c, n);
cudaDeviceSynchronize();
```

| Qualifier | Runs on | Called from |
|---|---|---|
| `__global__` | Device | Host (a kernel) |
| `__device__` | Device | Device |
| `__host__` | Host | Host |

Rules: avoid **warp divergence** (branches inside a warp), make memory access **coalesced** (thread i reads element i), and reuse data through **shared memory**.

## PyTorch on GPU

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
loader = DataLoader(ds, batch_size=64, num_workers=8, pin_memory=True, persistent_workers=True)

torch.backends.cuda.matmul.allow_tf32 = True
model = torch.compile(model)

for x, y in loader:
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
```

fp16 instead of bf16? Add a `GradScaler`:

```python
scaler = torch.amp.GradScaler()
with torch.autocast("cuda", dtype=torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward()
scaler.step(optimizer); scaler.update()
```

| Precision | Bytes | Range | Needs scaler | GPUs |
|---|---|---|---|---|
| fp32 | 4 | Wide | No | All |
| tf32 | 4 (stored) | Wide | No | Ampere+ |
| fp16 | 2 | Narrow | Yes | Volta+ |
| bf16 | 2 | Wide | No | Ampere+ |
| fp8 | 1 | Narrow | Special recipes | Hopper+ |

## Distributed Data Parallel (DDP)

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

model = DDP(model.to(local_rank), device_ids=[local_rank])
sampler = DistributedSampler(ds)
loader = DataLoader(ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)

for epoch in range(epochs):
    sampler.set_epoch(epoch)                       # reshuffle per epoch
    for step, (x, y) in enumerate(loader):
        sync = (step + 1) % accum == 0
        ctx = contextlib.nullcontext() if sync else model.no_sync()
        with ctx:
            (loss_fn(model(x.cuda()), y.cuda()) / accum).backward()
        if sync:
            optimizer.step(); optimizer.zero_grad()
    if dist.get_rank() == 0:
        torch.save(model.module.state_dict(), f"ckpt-{epoch}.pt")

dist.destroy_process_group()
```

```bash
torchrun --nproc_per_node=4 train.py                                   # one node
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
  --rdzv_backend=c10d --rdzv_endpoint=10.0.0.1:29500 train.py          # two nodes
```

| Env var | Meaning |
|---|---|
| `RANK` | Global process id |
| `LOCAL_RANK` | GPU index on this node |
| `WORLD_SIZE` | Total processes |
| `NCCL_DEBUG=INFO` | Print NCCL setup (first thing when it hangs) |

**Effective batch = per-GPU batch × accumulation steps × GPUs.** Scale the learning rate with it.

## Which Parallelism?

| Situation | Use |
|---|---|
| Model fits on one GPU | DDP |
| Model fits, optimizer state doesn't | FSDP / DeepSpeed ZeRO |
| Layers don't fit on one GPU | Pipeline parallel (micro-batches) |
| One layer doesn't fit | Tensor parallel (NVLink, inside a node) |
| Hundreds of GPUs | 3D: tensor × pipeline × data |

## Memory

**Training memory per parameter with Adam + mixed precision ≈ 16 bytes** (weights 2 + grads 2 + fp32 master 4 + Adam m 4 + Adam v 4), plus activations.

| Model | Inference fp16 | Full fine-tune (Adam) |
|---|---|---|
| 1B | ~2 GB | ~16 GB |
| 7B | ~14 GB | ~112 GB |
| 70B | ~140 GB | ~1.1 TB |

```python
torch.cuda.reset_peak_memory_stats()
# ... one step ...
print(torch.cuda.max_memory_allocated() / 1e9, "GB")
print(torch.cuda.memory_summary())

model.gradient_checkpointing_enable()                 # Hugging Face models
out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)  # Flash/mem-efficient
```

| Lever | Saves | Costs |
|---|---|---|
| bf16/fp16 | ~50% weights + activations | Nothing on modern GPUs |
| Gradient checkpointing | Most activation memory | ~20–30% more compute |
| Flash Attention | Attention activations O(n²) → O(n) | Nothing |
| Gradient accumulation | Activations of a big batch | More steps |
| FSDP / ZeRO | Weights, grads, optimizer states | Communication |
| 8-bit optimizers | ~75% of optimizer state | Tiny accuracy risk |

## Profiling

```python
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=1, active=3),
             on_trace_ready=tensorboard_trace_handler("./prof"),
             profile_memory=True) as prof:
    for step, batch in enumerate(loader):
        train_step(batch); prof.step()
        if step >= 5: break
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

```bash
nsys profile -t cuda,nvtx,osrt -o report python train.py   # timeline
ncu --set full -k my_kernel python bench.py                # one kernel
nvidia-smi dmon -s u                                       # live util
```

| Symptom | Likely cause | Fix |
|---|---|---|
| GPU util < 70% | Data loading | More workers, pin_memory, faster storage |
| Many tiny kernels | Python overhead | `torch.compile`, bigger batch |
| OOM | Too much memory | Smaller batch, checkpointing, bf16, FSDP |
| DDP slower than one GPU | Communication | Bigger batch, `no_sync`, check NVLink |
| Hang at init | NCCL / network | `NCCL_DEBUG=INFO`, check ports and interfaces |

## Common Gotchas

- **Timing without `torch.cuda.synchronize()`** measures launch time, not run time.
- **Forgetting `sampler.set_epoch()`** gives every epoch the same order.
- **Saving from every rank** writes N copies or corrupt files.
- **`.item()` in the training loop** forces a sync every step.
- **Different batch sizes per rank** can hang DDP. Use `drop_last=True`.

## See Also

- Module 07 lessons: [GPU intro](../../lessons/mod-07-gpu-computing/01-introduction-gpu-computing.md) · [DDP](../../lessons/mod-07-gpu-computing/05-multi-gpu-training-strategies.md) · [Memory](../../lessons/mod-07-gpu-computing/07-gpu-memory-management.md) · [Optimization](../../lessons/mod-07-gpu-computing/08-advanced-gpu-optimization.md)
- PyTorch distributed: https://pytorch.org/tutorials/beginner/dist_overview.html
- CUDA C++ guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
