---
deck: infra/p2-gpu-docker.deck.json
read: 5
---

# GPU Docker Cheat Sheet

Quick reference for running GPU workloads in containers. Covers Module 03. Assumes the Phase 1 Docker cheat sheet.

## Mental Model

- The **NVIDIA driver** lives on the host. Containers never install it.
- The **CUDA libraries** live in the image.
- The **NVIDIA Container Toolkit** connects the two when you pass `--gpus`.
- The image's CUDA version must be **≤ the CUDA version `nvidia-smi` shows** on the host.

## Host Setup (once per machine)

```bash
nvidia-smi                                         # driver works? which CUDA does it support?

# Install the NVIDIA Container Toolkit (Ubuntu)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Smoke test
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## Running GPU Containers

| Flag | What it does |
|---|---|
| `--gpus all` | Every GPU on the host |
| `--gpus 2` | Any two GPUs |
| `--gpus '"device=0,1"'` | Exactly GPUs 0 and 1 (note the quotes) |
| `-e NVIDIA_VISIBLE_DEVICES=2` | Pick GPU 2 via env var |
| `-e CUDA_VISIBLE_DEVICES=0` | Inside the container, limit what CUDA apps use |
| `--shm-size=16g` | More shared memory for DataLoader / NCCL |
| `--ipc=host` | Use host shared memory (multi-GPU training) |
| `-v ~/.cache/huggingface:/root/.cache/huggingface` | Reuse downloaded model weights |

```bash
docker run -d --name llm --gpus '"device=0"' -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest --model Qwen/Qwen2.5-1.5B-Instruct
```

## Choosing a CUDA Base Image

| Tag | Contains | Use it for |
|---|---|---|
| `nvidia/cuda:<ver>-base-*` | CUDA runtime basics | Smoke tests |
| `nvidia/cuda:<ver>-runtime-*` | + CUDA math libs | Final image of an app |
| `nvidia/cuda:<ver>-cudnn-runtime-*` | + cuDNN | Deep learning apps |
| `nvidia/cuda:<ver>-devel-*` | + nvcc, headers | Building CUDA extensions |
| `pytorch/pytorch:<ver>-cuda<x>-cudnn<y>-runtime` | PyTorch already matched | Most ML apps |

## Multi-Stage GPU Dockerfile

```dockerfile
# Stage 1: build with the compiler
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r requirements.txt

# Stage 2: ship without the compiler
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY . .
USER 1000
CMD ["python3", "serve.py"]
```

## Checking and Monitoring

```bash
docker exec -it llm nvidia-smi
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv -l 1
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda, torch.cuda.device_count())"

# GPU metrics for Prometheus
docker run -d --gpus all -p 9400:9400 nvcr.io/nvidia/k8s/dcgm-exporter:latest
```

Key DCGM metrics: `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_GPU_TEMP`, `DCGM_FI_DEV_POWER_USAGE`.

## Multi-GPU in a Container

```bash
docker run --rm --gpus all --ipc=host --network=host \
  -e NCCL_DEBUG=INFO -v $PWD:/app -w /app \
  pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime \
  torchrun --nproc_per_node=4 train.py
```

## Common Errors

| Error | Cause | Fix |
|---|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | Toolkit missing or not configured | Install toolkit, `nvidia-ctk runtime configure`, restart Docker |
| `CUDA driver version is insufficient` | Image CUDA newer than host driver | Upgrade driver or use older CUDA image |
| `torch.cuda.is_available()` is `False` | CPU-only torch wheel | Install with the `cuXXX` index URL |
| `Bus error (core dumped)` | `/dev/shm` is 64 MB | `--shm-size=16g` or `--ipc=host` |
| `CUDA out of memory` | Model + batch too big, or another process | Smaller batch, bf16, check `nvidia-smi` |
| NCCL hangs | Network or shm | `--network=host`, `--ipc=host`, `NCCL_DEBUG=INFO` |

## Common Gotchas

- **Never install the NVIDIA driver inside the image.**
- **Weights in the image make it huge.** Mount them or download at start.
- **`devel` images are 5+ GB.** Use them only to build.
- **Pin CUDA, cuDNN and torch versions together.** Mixing them is the top cause of breakage.

## See Also

- Module 03 lesson: [GPU Docker](../../lessons/mod-03-containerization/01-gpu-docker.md)
- NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/
- CUDA image tags: https://hub.docker.com/r/nvidia/cuda
