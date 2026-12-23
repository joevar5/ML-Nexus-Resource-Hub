# Lesson 05: Multi-GPU Training Strategies

## Learning Objectives

By the end of this lesson, you will be able to:

1. Implement DataParallel and DistributedDataParallel in PyTorch
2. Understand the differences and trade-offs between DP and DDP
3. Set up efficient multi-GPU training on a single node
4. Optimize data loading for multi-GPU setups
5. Handle gradient synchronization and accumulation
6. Monitor and optimize GPU utilization across multiple GPUs

## Introduction

In lesson 04 you learned the idea: a team of GPUs shares the work, then agrees on the average. In this lesson you do it for real, on one computer with several GPUs. We use the exam-marking team again: many markers, one marking guide.

- **What it is:** training one model on all the GPUs inside one computer.
- **Why it matters:** it is the first step for almost everyone, and the same code later works on many computers.
- **How it came about:** PyTorch first had a simple tool, DataParallel. Its replacement, DDP, is faster and is what PyTorch now recommends.
- **What it can't do:** train a model that is too big for one GPU. That is lesson 06.

**The big picture** (what we do in this lesson):

1. Pick the right tool: DDP.
2. Write one complete program and start it.
3. Feed all the GPUs fast enough.
4. Share gradients less often, and use smaller numbers.
5. Watch the GPUs, save your work, and fix the common problems.

**Three words from lesson 04**

| Word | In plain English |
|---|---|
| **Gradient** | for each weight, which way to change it, and by how much |
| **Rank** | the number of each program copy: 0, 1, 2, ... |
| **Sync** | the GPUs stop and share their results |

## DataParallel vs DistributedDataParallel

PyTorch has two tools for this job, and their names look almost the same. **DataParallel** (DP) has one boss GPU that does extra work. **DistributedDataParallel** (DDP) has no boss: all GPUs are equal partners.

<figure class="viz">
<svg viewBox="0 0 340 174" role="img" aria-hidden="true"><text class="s" x="4" y="34">GPU 0</text><text class="s" x="4" y="58">GPU 1</text><text class="s" x="4" y="106">GPU 0</text><text class="s" x="4" y="130">GPU 1</text><text class="s" x="52" y="13">DataParallel (one boss)</text><text class="s" x="52" y="85">DDP (equal partners)</text><rect class="g" x="52" y="20" width="44" height="20"/><text class="t" x="74" y="34" text-anchor="middle">split</text><rect class="g" x="96" y="20" width="56" height="20"/><text class="t" x="124" y="34" text-anchor="middle">forward</text><rect class="g" x="152" y="20" width="54" height="20"/><text class="t" x="179" y="34" text-anchor="middle">collect</text><rect class="g" x="206" y="20" width="68" height="20"/><text class="t" x="240" y="34" text-anchor="middle">backward</text><rect class="g" x="274" y="20" width="56" height="20"/><text class="t" x="302" y="34" text-anchor="middle">update</text><rect class="g" x="52" y="44" width="44" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="74" y="58" text-anchor="middle">wait</text><rect class="g" x="96" y="44" width="56" height="20"/><text class="t" x="124" y="58" text-anchor="middle">forward</text><rect class="g" x="152" y="44" width="54" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="179" y="58" text-anchor="middle">wait</text><rect class="g" x="206" y="44" width="68" height="20"/><text class="t" x="240" y="58" text-anchor="middle">backward</text><rect class="g" x="274" y="44" width="56" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="302" y="58" text-anchor="middle">wait</text><rect class="g" x="52" y="92" width="56" height="20"/><text class="t" x="80" y="106" text-anchor="middle">forward</text><rect class="g" x="108" y="92" width="68" height="20"/><text class="t" x="142" y="106" text-anchor="middle">backward</text><rect class="g" x="176" y="92" width="56" height="20"/><text class="t" x="204" y="106" text-anchor="middle">update</text><rect class="g" x="52" y="116" width="56" height="20"/><text class="t" x="80" y="130" text-anchor="middle">forward</text><rect class="g" x="108" y="116" width="68" height="20"/><text class="t" x="142" y="130" text-anchor="middle">backward</text><rect class="g" x="176" y="116" width="56" height="20"/><text class="t" x="204" y="130" text-anchor="middle">update</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="52" y="20" width="44" height="20"/><text class="ta" x="74" y="34" text-anchor="middle">split</text><rect class="a" x="52" y="44" width="44" height="20" stroke-dasharray="4 3"/><text class="ta" x="74" y="58" text-anchor="middle">wait</text><text class="ta" x="170" y="166" text-anchor="middle">1. GPU 0 splits the batch; GPU 1 waits</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="96" y="20" width="56" height="20"/><text class="ta" x="124" y="34" text-anchor="middle">forward</text><rect class="a" x="96" y="44" width="56" height="20"/><text class="ta" x="124" y="58" text-anchor="middle">forward</text><text class="ta" x="170" y="166" text-anchor="middle">2. Both GPUs make their guesses</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="152" y="20" width="54" height="20"/><text class="ta" x="179" y="34" text-anchor="middle">collect</text><rect class="a" x="152" y="44" width="54" height="20" stroke-dasharray="4 3"/><text class="ta" x="179" y="58" text-anchor="middle">wait</text><text class="ta" x="170" y="166" text-anchor="middle">3. GPU 0 collects every answer</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="274" y="20" width="56" height="20"/><text class="ta" x="302" y="34" text-anchor="middle">update</text><rect class="a" x="274" y="44" width="56" height="20" stroke-dasharray="4 3"/><text class="ta" x="302" y="58" text-anchor="middle">wait</text><text class="ta" x="170" y="166" text-anchor="middle">4. GPU 0 updates the weights alone</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="52" y="92" width="56" height="20"/><text class="ta" x="80" y="106" text-anchor="middle">forward</text><rect class="a" x="108" y="92" width="68" height="20"/><text class="ta" x="142" y="106" text-anchor="middle">backward</text><rect class="a" x="176" y="92" width="56" height="20"/><text class="ta" x="204" y="106" text-anchor="middle">update</text><rect class="a" x="52" y="116" width="56" height="20"/><text class="ta" x="80" y="130" text-anchor="middle">forward</text><rect class="a" x="108" y="116" width="68" height="20"/><text class="ta" x="142" y="130" text-anchor="middle">backward</text><rect class="a" x="176" y="116" width="56" height="20"/><text class="ta" x="204" y="130" text-anchor="middle">update</text><text class="ta" x="170" y="166" text-anchor="middle">5. DDP: no boss, so nobody waits</text></g></svg>
<figcaption>Same work, two ways. The bar lengths show the idea; they are not measurements.</figcaption>
</figure>

- **What it is:** two ways to train the same model on several GPUs.
- **Why it matters:** with DP, the other GPUs often wait for GPU 0. You pay for them, but they do nothing.
- **How it came about:** DP came first and needs only one extra line. DDP came later, to remove the boss.
- **What it can't do:** neither one makes a model fit that is too big. Every GPU holds a full copy.

**The core idea, step by step** (follow the figure)

Think of a team with one boss.

1. The boss (GPU 0) hands out the work. The others wait.
2. Everyone works. Good.
3. The boss collects all the answers. The others wait again.
4. The boss alone updates the marking guide. More waiting. Next time, everyone needs a new copy of it.
5. With DDP, each person takes their own work, and they agree on the changes together. Nobody waits for a boss.

**Which one?**

| | DataParallel (DP) | DDP |
|---|---|---|
| Programs running | one, for all GPUs | one per GPU |
| Extra work for GPU 0 | yes, a lot | no |
| More than one computer | no | yes |
| Code to add | 1 line | a few lines |
| Use it? | no | **yes** |

**Worked example: why the boss runs out of memory first**

A language model guesses the next word. For each position it gives a score to every word it knows. Say it knows 50,000 words. We use 32 texts of 512 words each, on 4 GPUs.

1. Scores: 32 x 512 x 50,000 = 819 million numbers.
2. At 4 bytes each, that is about **3.3 GB**.
3. With DP, all of it is collected on GPU 0.
4. With DDP, each GPU keeps its own quarter: about **0.8 GB**.

**What to do**

1. New project? Use DDP, even with only 2 GPUs.
2. Old code with `nn.DataParallel`? Change it to DDP. Exercise 1 shows how.

**Why this matters to you**

- If GPU 0 is full and busy while the others are half empty, look for `nn.DataParallel` in the code.
- PyTorch's own documentation says to use DDP, even on one computer.

### DataParallel (DP) - Legacy Approach

"Legacy" means old. You only need to recognise it:

```python
model = nn.DataParallel(model)  # only change

for x, y in loader:
    x, y = x.to(device), y.to(device)
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
```

There is a second reason it is slow. DP uses one Python program with several threads, and Python lets only one thread run Python code at a time. DDP uses separate programs, so they don't block each other.

### DistributedDataParallel (DDP) - Recommended

The training loop stays the same. You add these lines around it:

```python
dist.init_process_group(backend)  # 1. join
model = DDP(model)                # 2. wrap
sampler = DistributedSampler(dataset)  # 3.
loader = DataLoader(dataset, batch_size=32,
                    sampler=sampler)
sampler.set_epoch(epoch)  # 4. every epoch
```

1. Join the group, so the copies can talk.
2. Wrap the model. Now `backward()` also averages the gradients.
3. Give each GPU its own part of the data.
4. Shuffle in a new way each epoch.

### Performance Comparison

How much faster is DDP? It depends on your model and your computer, so measure it:

```python
import time

def ms_per_step(model, x, steps=50):
    for i in range(steps + 5):
        if i == 5:  # skip 5 warm-up steps
            start = time.time()
        model(x).sum().backward()
        if x.is_cuda:  # wait for the GPU
            torch.cuda.synchronize()
    return (time.time() - start) / steps * 1000
```

To be fair, give both the same *total* batch. With 4 GPUs, DP gets 128 examples in one batch, and each DDP copy gets 32.

## Implementing DDP: Complete Example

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

## Optimizing Data Loading

A GPU can only work if a batch is ready. With several GPUs this matters even more: they all share gradients at the same moment, so **one GPU waiting for data makes all of them wait**.

<figure class="viz">
<svg viewBox="0 0 340 106" role="img" aria-hidden="true"><text class="s" x="4" y="29">GPU 0</text><text class="s" x="4" y="61">GPU 1</text><line class="gl" x1="58" y1="78" x2="330" y2="78"/><rect class="g" x="58" y="12" width="46" height="26"/><text class="t" x="81" y="29" text-anchor="middle">load</text><rect class="g" x="104" y="12" width="76" height="26"/><text class="t" x="142" y="29" text-anchor="middle">compute</text><rect class="g" x="180" y="12" width="70" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="215" y="29" text-anchor="middle">wait</text><rect class="g" x="250" y="12" width="44" height="26"/><text class="t" x="272" y="29" text-anchor="middle">share</text><rect class="g" x="58" y="44" width="116" height="26"/><text class="t" x="116" y="61" text-anchor="middle">load (slow)</text><rect class="g" x="174" y="44" width="76" height="26"/><text class="t" x="212" y="61" text-anchor="middle">compute</text><rect class="g" x="250" y="44" width="44" height="26"/><text class="t" x="272" y="61" text-anchor="middle">share</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="12" width="46" height="26"/><text class="ta" x="81" y="29" text-anchor="middle">load</text><rect class="a" x="58" y="44" width="116" height="26"/><text class="ta" x="116" y="61" text-anchor="middle">load (slow)</text><text class="ta" x="170" y="98" text-anchor="middle">1. Both GPUs ask for a batch</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="104" y="12" width="76" height="26"/><text class="ta" x="142" y="29" text-anchor="middle">compute</text><rect class="a" x="58" y="44" width="116" height="26"/><text class="ta" x="116" y="61" text-anchor="middle">load (slow)</text><text class="ta" x="170" y="98" text-anchor="middle">2. GPU 0 has its batch and starts</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="58" y="44" width="116" height="26"/><text class="ta" x="116" y="61" text-anchor="middle">load (slow)</text><text class="ta" x="170" y="98" text-anchor="middle">3. GPU 1 is still waiting for data</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="180" y="12" width="70" height="26" stroke-dasharray="4 3"/><text class="ta" x="215" y="29" text-anchor="middle">wait</text><rect class="a" x="174" y="44" width="76" height="26"/><text class="ta" x="212" y="61" text-anchor="middle">compute</text><text class="ta" x="170" y="98" text-anchor="middle">4. GPU 0 is done, but must wait</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="250" y="12" width="44" height="26"/><text class="ta" x="272" y="29" text-anchor="middle">share</text><rect class="a" x="250" y="44" width="44" height="26"/><text class="ta" x="272" y="61" text-anchor="middle">share</text><text class="ta" x="170" y="98" text-anchor="middle">5. They share gradients together, late</text></g></svg>
<figcaption>One slow data loader slows every GPU, because they all share gradients at the same moment.</figcaption>
</figure>

- **What it is:** making sure every GPU always has its next batch ready.
- **Why it matters:** 4 GPUs need batches 4 times as fast as one GPU does.
- **How it came about:** GPUs got faster much more quickly than disks and CPUs did, so reading data is often the slow part.
- **What it can't do:** hide a slow disk. If reading is too slow, use a faster disk or prepare the data beforehand.

**The core idea, step by step** (follow the figure)

1. Both GPUs ask for a batch.
2. GPU 0 gets its batch quickly and starts to work.
3. GPU 1 is still waiting for its data.
4. GPU 0 finishes, but it can't go on without GPU 1.
5. They share gradients together, but late. GPU 0 lost time because of GPU 1's data.

**Worked example: how many workers do you need?**

A **worker** is a helper program that prepares batches. Say it takes 200 ms to prepare one batch, and a GPU uses one batch every 50 ms.

1. Each GPU needs 200 / 50 = **4 workers**.
2. With 4 GPUs, that is 4 x 4 = **16 workers** in total.
3. Your computer has only 8 CPU cores? Then it can't keep up. Make the preparation simpler, or do it once beforehand.

**What to do**

1. Start with `num_workers=4` for each GPU.
2. Measure how long the GPU waits for data (code below).
3. Still waiting? Add workers, but watch the number of CPU cores.
4. Still waiting? Prepare the data beforehand.

**Why this matters to you**

- `num_workers` is for *each* GPU. With 8 GPUs, `num_workers=8` starts 64 programs.
- Lesson 03 explains all the [data loading settings](03-pytorch-gpu-acceleration.md#optimizing-data-loading).

### Efficient DataLoader Configuration

```python
def make_loader(dataset, batch_size):
    sampler = DistributedSampler(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size,
        sampler=sampler,
        num_workers=4,    # for each GPU
        pin_memory=True,  # faster copy to GPU
        persistent_workers=True)  # keep them
    return loader, sampler
```

### Data Loading Bottleneck Detection

This measures how long you wait for each batch:

```python
import time

def data_wait_ms(loader, steps=50):
    waits = []
    start = time.time()
    for i, batch in enumerate(loader):
        waits.append(time.time() - start)
        if i == steps:
            break
        ...  # your training step goes here
        start = time.time()
    waits = waits[1:]  # the first is slow
    return sum(waits) / len(waits) * 1000
```

Close to 0 ms is good: the batch was already waiting for you. If the number is a big part of your step time, the data is too slow.

## Gradient Synchronization Optimization

Sharing gradients takes time, so sometimes you want to do it less often. The trick is to do several small batches, add up their gradients, and share only once. This is called **gradient accumulation**.

<figure class="viz">
<svg viewBox="0 0 340 202" role="img" aria-hidden="true"><text class="s" x="4" y="39">GPU 0 gradient</text><text class="s" x="4" y="67">GPU 0 total</text><text class="s" x="4" y="103">GPU 1 gradient</text><text class="s" x="4" y="131">GPU 1 total</text><text class="s" x="4" y="167">share, update</text><text class="s" x="120" y="15" text-anchor="middle">batch 1</text><text class="s" x="180" y="15" text-anchor="middle">batch 2</text><text class="s" x="240" y="15" text-anchor="middle">batch 3</text><text class="s" x="300" y="15" text-anchor="middle">batch 4</text><rect class="g" x="92" y="24" width="56" height="22"/><text class="t" x="120" y="39" text-anchor="middle">+2</text><rect class="g" x="92" y="52" width="56" height="22"/><text class="t" x="120" y="67" text-anchor="middle">2</text><rect class="g" x="92" y="88" width="56" height="22"/><text class="t" x="120" y="103" text-anchor="middle">+1</text><rect class="g" x="92" y="116" width="56" height="22"/><text class="t" x="120" y="131" text-anchor="middle">1</text><rect class="g" x="152" y="24" width="56" height="22"/><text class="t" x="180" y="39" text-anchor="middle">+4</text><rect class="g" x="152" y="52" width="56" height="22"/><text class="t" x="180" y="67" text-anchor="middle">6</text><rect class="g" x="152" y="88" width="56" height="22"/><text class="t" x="180" y="103" text-anchor="middle">+3</text><rect class="g" x="152" y="116" width="56" height="22"/><text class="t" x="180" y="131" text-anchor="middle">4</text><rect class="g" x="212" y="24" width="56" height="22"/><text class="t" x="240" y="39" text-anchor="middle">+1</text><rect class="g" x="212" y="52" width="56" height="22"/><text class="t" x="240" y="67" text-anchor="middle">7</text><rect class="g" x="212" y="88" width="56" height="22"/><text class="t" x="240" y="103" text-anchor="middle">+5</text><rect class="g" x="212" y="116" width="56" height="22"/><text class="t" x="240" y="131" text-anchor="middle">9</text><rect class="g" x="272" y="24" width="56" height="22"/><text class="t" x="300" y="39" text-anchor="middle">+1</text><rect class="g" x="272" y="52" width="56" height="22"/><text class="t" x="300" y="67" text-anchor="middle">8</text><rect class="g" x="272" y="88" width="56" height="22"/><text class="t" x="300" y="103" text-anchor="middle">+3</text><rect class="g" x="272" y="116" width="56" height="22"/><text class="t" x="300" y="131" text-anchor="middle">12</text><rect class="g" x="92" y="152" width="236" height="22"/><text class="t" x="210" y="167" text-anchor="middle">(8 + 12) / (2 GPUs x 4) = 2.5</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="92" y="24" width="56" height="22"/><text class="ta" x="120" y="39" text-anchor="middle">+2</text><rect class="a" x="92" y="52" width="56" height="22"/><text class="ta" x="120" y="67" text-anchor="middle">2</text><rect class="a" x="92" y="88" width="56" height="22"/><text class="ta" x="120" y="103" text-anchor="middle">+1</text><rect class="a" x="92" y="116" width="56" height="22"/><text class="ta" x="120" y="131" text-anchor="middle">1</text><text class="ta" x="170" y="194" text-anchor="middle">1. Small batch 1: keep the gradient</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="152" y="24" width="56" height="22"/><text class="ta" x="180" y="39" text-anchor="middle">+4</text><rect class="a" x="152" y="52" width="56" height="22"/><text class="ta" x="180" y="67" text-anchor="middle">6</text><rect class="a" x="152" y="88" width="56" height="22"/><text class="ta" x="180" y="103" text-anchor="middle">+3</text><rect class="a" x="152" y="116" width="56" height="22"/><text class="ta" x="180" y="131" text-anchor="middle">4</text><text class="ta" x="170" y="194" text-anchor="middle">2. Batch 2: add to the total, no sharing</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="212" y="24" width="56" height="22"/><text class="ta" x="240" y="39" text-anchor="middle">+1</text><rect class="a" x="212" y="52" width="56" height="22"/><text class="ta" x="240" y="67" text-anchor="middle">7</text><rect class="a" x="212" y="88" width="56" height="22"/><text class="ta" x="240" y="103" text-anchor="middle">+5</text><rect class="a" x="212" y="116" width="56" height="22"/><text class="ta" x="240" y="131" text-anchor="middle">9</text><text class="ta" x="170" y="194" text-anchor="middle">3. Batch 3: add again, still no sharing</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="272" y="24" width="56" height="22"/><text class="ta" x="300" y="39" text-anchor="middle">+1</text><rect class="a" x="272" y="52" width="56" height="22"/><text class="ta" x="300" y="67" text-anchor="middle">8</text><rect class="a" x="272" y="88" width="56" height="22"/><text class="ta" x="300" y="103" text-anchor="middle">+3</text><rect class="a" x="272" y="116" width="56" height="22"/><text class="ta" x="300" y="131" text-anchor="middle">12</text><text class="ta" x="170" y="194" text-anchor="middle">4. Batch 4: the last one</text></g><g class="vs vs5 k" style="--T:8s;--d:6.4s"><rect class="a" x="92" y="152" width="236" height="22"/><text class="ta" x="210" y="167" text-anchor="middle">(8 + 12) / (2 GPUs x 4) = 2.5</text><text class="ta" x="170" y="194" text-anchor="middle">5. Share once, average, update once</text></g></svg>
<figcaption>Four small batches act like one big batch, but the GPUs share only once.</figcaption>
</figure>

- **What it is:** ways to share gradients less often, and to keep them under control.
- **Why it matters:** you can use a big batch even when it doesn't fit in memory, and you send less data.
- **How it came about:** big models leave little room for data, so people cut big batches into small ones.
- **What it can't do:** save computing time. Four small batches are still four batches of work.

**The core idea, step by step** (follow the figure)

1. Do small batch 1, and keep its gradient. Don't share yet.
2. Do batch 2, and add its gradient to the total.
3. Do batch 3, and add again.
4. Do batch 4. This is the last one.
5. Now share once, take the average, and change the weights once.

**Worked example** (one weight, the numbers in the figure)

1. GPU 0 adds up 2 + 4 + 1 + 1 = 8.
2. GPU 1 adds up 1 + 3 + 5 + 3 = 12.
3. Together: 8 + 12 = 20.
4. That came from 2 GPUs x 4 batches = 8 batches.
5. The average is 20 / 8 = **2.5**. One big batch would give exactly the same.

In the code we divide each loss by 4, so the average comes out right by itself.

**When to use what**

| Your situation | What to do |
|---|---|
| The batch fits in memory | normal DDP, no accumulation |
| You want a bigger batch than fits | accumulation with `no_sync()` |
| The loss suddenly jumps up | gradient clipping (below) |

**Why this matters to you**

- The batch you really train with is: batch size x small batches x GPUs. For example, 32 x 4 x 4 = 512.
- Always use `no_sync()` with accumulation. Without it, the GPUs share after every small batch, for nothing.

### Default Behavior

With normal DDP you do nothing special. The sharing happens inside `backward()`:

```python
for x, y in loader:
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()   # shares here
    optimizer.step()
```

### Gradient Accumulation with no_sync()

`no_sync()` tells DDP: don't share yet.

```python
from contextlib import nullcontext

accum = 4  # small batches per update

for i, (x, y) in enumerate(loader):
    last = (i + 1) % accum == 0
    ctx = (nullcontext() if last
           else model.no_sync())
    with ctx:  # forward goes inside too
        loss = criterion(model(x), y) / accum
        loss.backward()  # shares only on last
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

## Mixed Precision with DDP

Computers store numbers in different sizes. **Mixed precision** uses small 16-bit numbers where that is safe, and 32-bit numbers where it isn't. It works with DDP, and you change only a few lines.

<figure class="viz">
<svg viewBox="0 0 340 176" role="img" aria-hidden="true"><text class="s" x="4" y="23">no scaling</text><text class="s" x="4" y="53">1. scale up</text><text class="s" x="4" y="83">2. backward</text><text class="s" x="4" y="113">3. DDP shares</text><text class="s" x="4" y="143">4. scale down</text><line class="gl" x1="210" y1="60" x2="210" y2="68"/><line class="gl" x1="210" y1="90" x2="210" y2="98"/><line class="gl" x1="210" y1="120" x2="210" y2="128"/><rect class="g" x="92" y="8" width="236" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="210" y="23" text-anchor="middle">0.00000001 becomes 0</text><rect class="g" x="92" y="38" width="236" height="22"/><text class="t" x="210" y="53" text-anchor="middle">loss x 65,536</text><rect class="g" x="92" y="68" width="236" height="22"/><text class="t" x="210" y="83" text-anchor="middle">gradient is now 0.00066</text><rect class="g" x="92" y="98" width="236" height="22"/><text class="t" x="210" y="113" text-anchor="middle">average over all GPUs</text><rect class="g" x="92" y="128" width="236" height="22"/><text class="t" x="210" y="143" text-anchor="middle">0.00066 / 65,536 = 0.00000001</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="92" y="8" width="236" height="22" stroke-dasharray="4 3"/><text class="ta" x="210" y="23" text-anchor="middle">0.00000001 becomes 0</text><text class="ta" x="170" y="168" text-anchor="middle">Problem: tiny gradients vanish in FP16</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="92" y="38" width="236" height="22"/><text class="ta" x="210" y="53" text-anchor="middle">loss x 65,536</text><text class="ta" x="170" y="168" text-anchor="middle">1. So first make the loss much bigger</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="92" y="68" width="236" height="22"/><text class="ta" x="210" y="83" text-anchor="middle">gradient is now 0.00066</text><text class="ta" x="170" y="168" text-anchor="middle">2. The gradients grow too, and survive</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="92" y="98" width="236" height="22"/><text class="ta" x="210" y="113" text-anchor="middle">average over all GPUs</text><text class="ta" x="170" y="168" text-anchor="middle">3. DDP averages them as usual</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="92" y="128" width="236" height="22"/><text class="ta" x="210" y="143" text-anchor="middle">0.00066 / 65,536 = 0.00000001</text><text class="ta" x="170" y="168" text-anchor="middle">4. Shrink them back, then update</text></g></svg>
<figcaption>Loss scaling with DDP: one tiny gradient, followed from start to finish.</figcaption>
</figure>

- **What it is:** mostly 16-bit numbers for the calculations, and 32-bit numbers for the weights.
- **Why it matters:** modern GPUs work much faster with 16-bit numbers, and activations take half the memory.
- **How it came about:** a 2017 paper by NVIDIA and Baidu showed that training still works well this way.
- **What it can't do:** make the sharing smaller. The weights stay 32-bit, so their gradients do too.

**The core idea, step by step** (follow the figure)

There are two kinds of 16-bit numbers. **FP16** can't store very small numbers, so it needs a trick:

- **The problem:** a tiny gradient like 0.00000001 becomes 0 in FP16. The model stops learning from it.

1. Make the loss 65,536 times bigger.
2. Now all the gradients are 65,536 times bigger too, and none of them vanish.
3. DDP averages them as usual.
4. Divide by 65,536 again, then change the weights.

**BF16**, the second kind, can store tiny numbers. It doesn't need the trick.

**Which one?**

| | FP16 | BF16 |
|---|---|---|
| Tiny numbers | become 0 | are kept |
| Needs the scaling trick | yes (`GradScaler`) | no |
| Use it on | older GPUs, like T4 or V100 | A100, H100 and newer |

**Worked example: tiny numbers**

1. The gradient is 0.00000001. In FP16 it is stored as **0**. It is lost.
2. Scaled up: 0.00000001 x 65,536 = 0.00066. FP16 can store that.
3. Scaled down after sharing: 0.00066 / 65,536 = 0.00000001. It is saved.

**What to do**

1. A100, H100 or newer? Use BF16. It is simpler.
2. Older GPU? Use FP16 with `GradScaler`.
3. Clipping with FP16? Call `scaler.unscale_(optimizer)` first. Otherwise you clip the scaled-up numbers.

**Why this matters to you**

- With BF16 you add one line to your training loop.
- See [mixed precision in lesson 03](03-pytorch-gpu-acceleration.md#mixed-precision-training) for how it works inside.

**BF16** (`device` is `'cuda'` or `'cpu'`):

```python
for x, y in loader:
    optimizer.zero_grad()
    with torch.autocast(device, torch.bfloat16):
        loss = criterion(model(x), y)
    loss.backward()  # outside autocast
    optimizer.step()
```

**FP16, with scaling and clipping:**

```python
scaler = torch.amp.GradScaler(device)

for x, y in loader:
    optimizer.zero_grad()
    with torch.autocast(device, torch.float16):
        loss = criterion(model(x), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)  # then clip
    clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

Old code uses `torch.cuda.amp`. PyTorch now warns about it. Use `torch.amp` instead.

## Monitoring Multi-GPU Training

With one GPU you ask "is it busy?". With several you also ask "**are they all the same?**". If one is different from the rest, that is usually where your problem is.

<figure class="viz">
<svg viewBox="0 0 340 134" role="img" aria-hidden="true"><text class="s" x="4" y="22">GPU 0</text><text class="s" x="4" y="48">GPU 1</text><text class="s" x="4" y="74">GPU 2</text><text class="s" x="4" y="100">GPU 3</text><rect class="g" x="58" y="8" width="140" height="20"/><text class="t" x="128" y="22" text-anchor="middle">100 ms</text><rect class="g" x="58" y="34" width="140" height="20"/><text class="t" x="128" y="48" text-anchor="middle">100 ms</text><rect class="g" x="58" y="60" width="140" height="20"/><text class="t" x="128" y="74" text-anchor="middle">100 ms</text><rect class="g" x="58" y="86" width="210" height="20"/><text class="t" x="163" y="100" text-anchor="middle">150 ms</text><rect class="g" x="198" y="8" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="233" y="22" text-anchor="middle">waits</text><rect class="g" x="198" y="34" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="233" y="48" text-anchor="middle">waits</text><rect class="g" x="198" y="60" width="70" height="20" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="233" y="74" text-anchor="middle">waits</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="8" width="140" height="20"/><text class="ta" x="128" y="22" text-anchor="middle">100 ms</text><text class="ta" x="170" y="126" text-anchor="middle">1. GPU 0 needs 100 ms for its work</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="58" y="34" width="140" height="20"/><text class="ta" x="128" y="48" text-anchor="middle">100 ms</text><rect class="a" x="58" y="60" width="140" height="20"/><text class="ta" x="128" y="74" text-anchor="middle">100 ms</text><text class="ta" x="170" y="126" text-anchor="middle">2. GPUs 1 and 2: the same</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="58" y="86" width="210" height="20"/><text class="ta" x="163" y="100" text-anchor="middle">150 ms</text><text class="ta" x="170" y="126" text-anchor="middle">3. GPU 3 needs 150 ms</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="198" y="8" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="233" y="22" text-anchor="middle">waits</text><rect class="a" x="198" y="34" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="233" y="48" text-anchor="middle">waits</text><rect class="a" x="198" y="60" width="70" height="20" stroke-dasharray="4 3"/><text class="ta" x="233" y="74" text-anchor="middle">waits</text><text class="ta" x="170" y="126" text-anchor="middle">4. The other three wait for it</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><line stroke="#f0a020" stroke-width="2.5" x1="268" y1="4" x2="268" y2="110"/><text class="ta" x="170" y="126" text-anchor="middle">5. So every step takes 150 ms</text></g></svg>
<figcaption>Compare the GPUs with each other. The odd one out sets the speed for all.</figcaption>
</figure>

- **What it is:** watching speed and memory on every GPU, not only the first one.
- **Why it matters:** the slowest GPU sets the speed for the whole team.
- **How it came about:** NVIDIA's tool `nvidia-smi` shows each GPU, but it can't see your training steps. So you also measure in your own code.
- **What it can't do:** tell you why a GPU is slow. It shows you where to look.

**The core idea, step by step** (follow the figure)

1. GPU 0 needs 100 ms for its work.
2. GPUs 1 and 2 need the same.
3. GPU 3 needs 150 ms.
4. The other three wait 50 ms for it.
5. So every step takes 150 ms, for everyone.

**Worked example: what does one slow GPU cost?**

1. Three GPUs wait 50 ms out of every 150 ms. They lose **a third** of their time.
2. A run that should take 10 hours now takes 10 x 150 / 100 = **15 hours**.
3. You pay for 4 GPUs for 5 extra hours: 20 GPU-hours.

**What you see, and what it means**

| What you see | Probably | Look at |
|---|---|---|
| All GPUs are often idle | data loading is slow | workers, disk |
| One GPU is slower | that GPU or its data | heat, other programs, unequal data |
| GPU 0 uses more memory | extra work on GPU 0 | `nn.DataParallel`, or loading files onto `cuda:0` |
| All slow, only with many GPUs | sharing is slow | the connection, `no_sync()` |

**What to do**

1. Keep `nvidia-smi` open in a second window.
2. Every 100 steps, compare the step time of all the ranks.
3. Is one always slow? Check that GPU first.

**Why this matters to you**

- A GPU that waits for others can still look busy in `nvidia-smi`. Measure the time in your own code too.
- Look at all the GPUs in the first few minutes. Problems found early are cheap.

### GPU Utilization Monitoring

Run this in a second window. It prints one line per GPU, every 5 seconds:

```bash
nvidia-smi -l 5 --format=csv --query-gpu=\
index,utilization.gpu,memory.used
```

To find a slow rank, time your own work *before* the sharing starts, then compare:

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

### Per-GPU Memory Tracking

Each copy of your program can see only the memory it uses *itself*. So every rank must print its own number:

```python
def print_memory():
    gb = 1024 ** 3
    now = torch.cuda.memory_allocated() / gb
    top = torch.cuda.max_memory_allocated() / gb
    print(f"rank {dist.get_rank()}: "
          f"{now:.1f} GB, peak {top:.1f} GB")
```

All ranks should print about the same.

## Synchronization and Communication

Each GPU knows only its own numbers. If you want one number for the whole team, such as the average loss, the GPUs must combine theirs. This section shows how to do that safely.

<figure class="viz">
<svg viewBox="0 0 340 184" role="img" aria-hidden="true"><text class="s" x="4" y="36">its loss</text><text class="s" x="4" y="74">add</text><text class="s" x="4" y="112">divide</text><text class="s" x="4" y="150">prints</text><text class="s" x="94" y="13" text-anchor="middle">rank 0</text><text class="s" x="161" y="13" text-anchor="middle">rank 1</text><text class="s" x="228" y="13" text-anchor="middle">rank 2</text><text class="s" x="295" y="13" text-anchor="middle">rank 3</text><rect class="g" x="62" y="20" width="64" height="24"/><text class="t" x="94" y="36" text-anchor="middle">0.9</text><line class="gl" x1="94" y1="44" x2="94" y2="58"/><rect class="g" x="129" y="20" width="64" height="24"/><text class="t" x="161" y="36" text-anchor="middle">1.1</text><line class="gl" x1="161" y1="44" x2="161" y2="58"/><rect class="g" x="196" y="20" width="64" height="24"/><text class="t" x="228" y="36" text-anchor="middle">0.8</text><line class="gl" x1="228" y1="44" x2="228" y2="58"/><rect class="g" x="263" y="20" width="64" height="24"/><text class="t" x="295" y="36" text-anchor="middle">1.2</text><line class="gl" x1="295" y1="44" x2="295" y2="58"/><line class="gl" x1="194" y1="82" x2="194" y2="96"/><line class="gl" x1="94" y1="120" x2="94" y2="134"/><rect class="g" x="62" y="58" width="265" height="24"/><text class="t" x="194.5" y="74" text-anchor="middle">0.9 + 1.1 + 0.8 + 1.2 = 4.0</text><rect class="g" x="62" y="96" width="265" height="24"/><text class="t" x="194.5" y="112" text-anchor="middle">4.0 / 4 = 1.0</text><rect class="g" x="62" y="134" width="64" height="24"/><text class="t" x="94" y="150" text-anchor="middle">1.0</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="62" y="20" width="64" height="24"/><text class="ta" x="94" y="36" text-anchor="middle">0.9</text><rect class="a" x="129" y="20" width="64" height="24"/><text class="ta" x="161" y="36" text-anchor="middle">1.1</text><rect class="a" x="196" y="20" width="64" height="24"/><text class="ta" x="228" y="36" text-anchor="middle">0.8</text><rect class="a" x="263" y="20" width="64" height="24"/><text class="ta" x="295" y="36" text-anchor="middle">1.2</text><text class="ta" x="170" y="176" text-anchor="middle">1. Each rank knows only its own loss</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="62" y="20" width="64" height="24"/><text class="ta" x="94" y="36" text-anchor="middle">0.9</text><text class="ta" x="170" y="176" text-anchor="middle">2. Rank 0 alone would say 0.9: wrong</text></g><g class="vs vs5 k" style="--T:8s;--d:3.2s"><rect class="a" x="62" y="58" width="265" height="24"/><text class="ta" x="194.5" y="74" text-anchor="middle">0.9 + 1.1 + 0.8 + 1.2 = 4.0</text><text class="ta" x="170" y="176" text-anchor="middle">3. all_reduce adds them up</text></g><g class="vs vs5" style="--T:8s;--d:4.8s"><rect class="a" x="62" y="96" width="265" height="24"/><text class="ta" x="194.5" y="112" text-anchor="middle">4.0 / 4 = 1.0</text><text class="ta" x="170" y="176" text-anchor="middle">4. Divide by the number of GPUs</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="62" y="134" width="64" height="24"/><text class="ta" x="94" y="150" text-anchor="middle">1.0</text><text class="ta" x="170" y="176" text-anchor="middle">5. Rank 0 prints the true average</text></g></svg>
<figcaption>To report one number for the whole job, first combine the numbers from every GPU.</figcaption>
</figure>

- **What it is:** small group actions that you call yourself, next to what DDP does for you.
- **Why it matters:** if you print only rank 0's loss, you see just a part of the picture.
- **How it came about:** these are the same group actions as in lesson 04. DDP uses them inside `backward()`.
- **What it can't do:** work if one rank forgets to call them. Then everyone waits.

**The core idea, step by step** (follow the figure)

1. Each rank has the loss for its own data only.
2. If rank 0 just prints its own, you see 0.9. That is not the whole truth.
3. `all_reduce` adds up the numbers from all ranks: 4.0.
4. Divide by the number of ranks: 4.0 / 4 = 1.0.
5. Now rank 0 prints **1.0**, the real average.

**Which action do you need?**

| You want to | Use |
|---|---|
| wait until everyone is here | `dist.barrier()` |
| give everyone rank 0's value | `dist.broadcast()` |
| add up a number from all ranks | `dist.all_reduce()` |
| see every rank's number | `dist.gather()` |

**Worked example: be careful with averages**

Rank 0 has 100 test examples and gets 90 right. Rank 1 has 50 and gets 30 right.

1. Average of the two scores: (90% + 60%) / 2 = 75%. **Wrong**, because the groups have different sizes.
2. Add up first: 90 + 30 = 120 right, out of 100 + 50 = 150.
3. 120 / 150 = **80%**. This is correct.

So add up the counts first, and divide at the end.

**What to do**

1. Every 50 or 100 steps, combine the loss. Not on every step: each time, the GPUs have to stop.
2. Call the group action on **every** rank.
3. Print only on rank 0.

**Why this matters to you**

- A wrong average can hide a real problem, or make a bad model look good.
- For test scores, share the *counts*, not the percentages.

### Synchronization Primitives

"Primitives" just means the basic building blocks.

```python
rank = dist.get_rank()
n = dist.get_world_size()

# wait for everyone
dist.barrier()

# everyone gets rank 0's numbers
x = torch.zeros(3, device=device)
if rank == 0:
    x += 5  # only rank 0 has fives
dist.broadcast(x, src=0)

# everyone gets the sum of all ranks
total = torch.tensor([rank], device=device)
dist.all_reduce(total)

# rank 0 gets a list with every rank's number
mine = torch.tensor([rank], device=device)
parts = None
if rank == 0:  # same number type as mine
    parts = [torch.zeros_like(mine)
             for _ in range(n)]
dist.gather(mine, parts, dst=0)
```

### Reducing Metrics Across Processes

"Reducing" means turning many numbers into one.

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

## Saving and Loading Checkpoints

A **checkpoint** is a saved copy of your training: the weights, the optimizer and where you stopped. Long jobs do crash. With a checkpoint you go on from there, and without one you start again from zero.

<figure class="viz">
<svg viewBox="0 0 340 106" role="img" aria-hidden="true"><text class="s" x="4" y="29">rank 0</text><text class="s" x="4" y="61">rank 1</text><line class="gl" x1="58" y1="78" x2="330" y2="78"/><rect class="g" x="58" y="12" width="53" height="26"/><text class="t" x="84.5" y="29" text-anchor="middle">epoch 1</text><rect class="g" x="113" y="12" width="53" height="26"/><text class="t" x="139.5" y="29" text-anchor="middle">save</text><rect class="g" x="168" y="12" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="194.5" y="29" text-anchor="middle">crash</text><rect class="g" x="223" y="12" width="53" height="26"/><text class="t" x="249.5" y="29" text-anchor="middle">load</text><rect class="g" x="278" y="12" width="53" height="26"/><text class="t" x="304.5" y="29" text-anchor="middle">epoch 2</text><rect class="g" x="58" y="44" width="53" height="26"/><text class="t" x="84.5" y="61" text-anchor="middle">epoch 1</text><rect class="g" x="113" y="44" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="139.5" y="61" text-anchor="middle">wait</text><rect class="g" x="168" y="44" width="53" height="26" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="194.5" y="61" text-anchor="middle">crash</text><rect class="g" x="223" y="44" width="53" height="26"/><text class="t" x="249.5" y="61" text-anchor="middle">load</text><rect class="g" x="278" y="44" width="53" height="26"/><text class="t" x="304.5" y="61" text-anchor="middle">epoch 2</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="12" width="53" height="26"/><text class="ta" x="84.5" y="29" text-anchor="middle">epoch 1</text><rect class="a" x="58" y="44" width="53" height="26"/><text class="ta" x="84.5" y="61" text-anchor="middle">epoch 1</text><text class="ta" x="170" y="98" text-anchor="middle">1. Both train epoch 1</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="113" y="12" width="53" height="26"/><text class="ta" x="139.5" y="29" text-anchor="middle">save</text><rect class="a" x="113" y="44" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="139.5" y="61" text-anchor="middle">wait</text><text class="ta" x="170" y="98" text-anchor="middle">2. Only rank 0 writes the file</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="168" y="12" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="194.5" y="29" text-anchor="middle">crash</text><rect class="a" x="168" y="44" width="53" height="26" stroke-dasharray="4 3"/><text class="ta" x="194.5" y="61" text-anchor="middle">crash</text><text class="ta" x="170" y="98" text-anchor="middle">3. The job crashes in epoch 2</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="223" y="12" width="53" height="26"/><text class="ta" x="249.5" y="29" text-anchor="middle">load</text><rect class="a" x="223" y="44" width="53" height="26"/><text class="ta" x="249.5" y="61" text-anchor="middle">load</text><text class="ta" x="170" y="98" text-anchor="middle">4. Every rank loads the same file</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="278" y="12" width="53" height="26"/><text class="ta" x="304.5" y="29" text-anchor="middle">epoch 2</text><rect class="a" x="278" y="44" width="53" height="26"/><text class="ta" x="304.5" y="61" text-anchor="middle">epoch 2</text><text class="ta" x="170" y="98" text-anchor="middle">5. Go on from epoch 2, not from zero</text></g></svg>
<figcaption>One rank saves, and every rank loads.</figcaption>
</figure>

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

### DDP Checkpointing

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

## Common Issues and Solutions

Most multi-GPU problems have the same cause: the copies of your program are **not doing the same thing**. When a job hangs, first ask "what is one rank doing that the others are not?".

<figure class="viz">
<svg viewBox="0 0 340 176" role="img" aria-hidden="true"><text class="s" x="4" y="35">rank 0</text><text class="s" x="4" y="61">rank 1</text><text class="s" x="4" y="111">rank 0</text><text class="s" x="4" y="137">rank 1</text><text class="s" x="58" y="13">if rank == 0: barrier</text><text class="s" x="58" y="89">barrier on every rank</text><rect class="g" x="58" y="20" width="56" height="22"/><text class="t" x="86" y="35" text-anchor="middle">train</text><rect class="g" x="114" y="20" width="214" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="221" y="35" text-anchor="middle">waits at the barrier</text><rect class="g" x="58" y="46" width="56" height="22"/><text class="t" x="86" y="61" text-anchor="middle">train</text><rect class="g" x="114" y="46" width="56" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="142" y="61" text-anchor="middle">skips it</text><rect class="g" x="170" y="46" width="158" height="22" stroke-dasharray="4 3" style="fill:none"/><text class="s" x="249" y="61" text-anchor="middle">waits to share</text><rect class="g" x="58" y="96" width="56" height="22"/><text class="t" x="86" y="111" text-anchor="middle">train</text><rect class="g" x="114" y="96" width="56" height="22"/><text class="t" x="142" y="111" text-anchor="middle">barrier</text><rect class="g" x="170" y="96" width="56" height="22"/><text class="t" x="198" y="111" text-anchor="middle">train</text><rect class="g" x="58" y="122" width="56" height="22"/><text class="t" x="86" y="137" text-anchor="middle">train</text><rect class="g" x="114" y="122" width="56" height="22"/><text class="t" x="142" y="137" text-anchor="middle">barrier</text><rect class="g" x="170" y="122" width="56" height="22"/><text class="t" x="198" y="137" text-anchor="middle">train</text><g class="vs vs5" style="--T:8s;--d:0s"><rect class="a" x="58" y="20" width="56" height="22"/><text class="ta" x="86" y="35" text-anchor="middle">train</text><rect class="a" x="58" y="46" width="56" height="22"/><text class="ta" x="86" y="61" text-anchor="middle">train</text><text class="ta" x="170" y="168" text-anchor="middle">1. Both finish a training step</text></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="114" y="20" width="214" height="22" stroke-dasharray="4 3"/><text class="ta" x="221" y="35" text-anchor="middle">waits at the barrier</text><text class="ta" x="170" y="168" text-anchor="middle">2. Only rank 0 calls the barrier</text></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="114" y="46" width="56" height="22" stroke-dasharray="4 3"/><text class="ta" x="142" y="61" text-anchor="middle">skips it</text><text class="ta" x="170" y="168" text-anchor="middle">3. Rank 1 skips it and goes on</text></g><g class="vs vs5 k" style="--T:8s;--d:4.8s"><rect class="a" x="114" y="20" width="214" height="22" stroke-dasharray="4 3"/><text class="ta" x="221" y="35" text-anchor="middle">waits at the barrier</text><rect class="a" x="170" y="46" width="158" height="22" stroke-dasharray="4 3"/><text class="ta" x="249" y="61" text-anchor="middle">waits to share</text><text class="ta" x="170" y="168" text-anchor="middle">4. Now each waits for the other</text></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="58" y="96" width="56" height="22"/><text class="ta" x="86" y="111" text-anchor="middle">train</text><rect class="a" x="114" y="96" width="56" height="22"/><text class="ta" x="142" y="111" text-anchor="middle">barrier</text><rect class="a" x="170" y="96" width="56" height="22"/><text class="ta" x="198" y="111" text-anchor="middle">train</text><rect class="a" x="58" y="122" width="56" height="22"/><text class="ta" x="86" y="137" text-anchor="middle">train</text><rect class="a" x="114" y="122" width="56" height="22"/><text class="ta" x="142" y="137" text-anchor="middle">barrier</text><rect class="a" x="170" y="122" width="56" height="22"/><text class="ta" x="198" y="137" text-anchor="middle">train</text><text class="ta" x="170" y="168" text-anchor="middle">5. Fixed: every rank calls it</text></g></svg>
<figcaption>A deadlock: two GPUs, each waiting for something the other will never do.</figcaption>
</figure>

- **What it is:** the three mistakes that almost everyone makes once.
- **Why it matters:** two of them give you no error message. The job just stops, or learns badly.
- **How it came about:** you write one program, but many copies of it run. One small `if` can send them in different directions.
- **What it can't do:** cover everything. For more help, see [debugging in lesson 04](04-distributed-training-fundamentals.md#debugging-distributed-training).

**The core idea, step by step** (follow the figure)

A **barrier** is a meeting point: nobody goes on until everyone is there.

1. Both ranks finish a training step.
2. Rank 0 goes into `if rank == 0` and calls the barrier. It waits for rank 1.
3. Rank 1 is not rank 0, so it skips the barrier and goes on.
4. Rank 1 wants to share gradients, and waits for rank 0. Now both wait, and nothing happens. This is a **deadlock**.
5. The fix: call the barrier on every rank.

**What you see, and what to do**

| What you see | Cause | Fix |
|---|---|---|
| Stops at the end of an epoch | ranks have different numbers of batches | `DistributedSampler` |
| Stops after saving or printing | a group action inside `if rank == 0` | move it out of the `if` |
| All GPUs use the same random changes | same seed on every rank | a different seed per rank |

**Worked example: 1,001 examples on 4 GPUs**

1. 1,001 / 4 = 250.25. They can't be shared equally.
2. `DistributedSampler` normally repeats 3 examples: 1,004 / 4 = **251** each.
3. With `drop_last=True` it leaves 1 out: 1,000 / 4 = **250** each.
4. Both ways are equal for every GPU, so neither one hangs.

**What to do**

1. The job stops? Find the last line that each rank printed.
2. Look at what comes next in the code. Is there an `if rank` around it?
3. Test the fix with 2 copies on your CPU.

**Why this matters to you**

- One simple rule: group actions **outside** `if rank == 0`; printing and saving **inside**.

### Issue 1: Uneven Batch Sizes

If one GPU has more batches than another, it waits forever at the end. This happens when you split the data by hand. Let the sampler do it:

```python
# repeats a few examples if needed
sampler = DistributedSampler(dataset)

# or: leaves a few out
sampler = DistributedSampler(dataset,
                             drop_last=True)
```

### Issue 2: Different Random Seeds

A **seed** is the starting point for random numbers. The same seed gives the same "random" numbers. If all ranks use the same seed, they all make the same random changes to their images, and you get less variety.

```python
import random
import numpy as np

def set_seed(seed, rank):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)  # GPU too
```

Don't worry about the model's starting weights: DDP copies them from rank 0 to everyone. But leave the seed of `DistributedSampler` alone. It must be the same on every rank.

### Issue 3: Deadlocks

```python
# Wrong: only rank 0 gets here, and waits
# if rank == 0:
#     save_model()
#     dist.barrier()

# Right: every rank calls the barrier
if rank == 0:
    save_model()
dist.barrier()
```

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

1. **DP vs DDP**: DP has a boss GPU and is slower; DDP has equal partners
2. **A complete program**: one file, started by `torchrun` once per GPU
3. **Data loading**: one slow loader slows every GPU
4. **Sharing less often**: `no_sync()` for accumulation, then clipping
5. **Mixed precision**: BF16 on new GPUs, FP16 with scaling on older ones
6. **Monitoring**: compare the GPUs with each other
7. **Checkpoints**: rank 0 saves, every rank loads

## Key Takeaways

- **Use DDP, not DP**, even with 2 GPUs
- **DistributedSampler** gives each GPU its own data, and the same number of batches
- **Group actions on every rank**, printing and saving on rank 0 only
- **Watch all the GPUs**: the slowest one sets the speed
- **Test with 2 copies on your CPU** before you pay for GPUs

## Further Reading

- [PyTorch DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [Getting Started with DDP](https://pytorch.org/tutorials/beginner/ddp_series_intro.html)
- [DDP Best Practices](https://pytorch.org/tutorials/intermediate/ddp_series_multigpu.html)
- [PyTorch DDP Paper](https://arxiv.org/abs/2006.15704) - How DDP works inside
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) - The 2017 paper

## Next Steps

In the next lesson, **Model and Pipeline Parallelism**, we'll explore strategies for training models that don't fit on a single GPU, including layer-wise splitting and pipeline parallelism.
