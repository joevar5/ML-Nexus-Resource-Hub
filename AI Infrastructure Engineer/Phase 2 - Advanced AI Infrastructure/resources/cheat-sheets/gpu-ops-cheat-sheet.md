---
deck: infra/p2-gpu-ops.deck.json
read: 5
---

# GPU Ops & Sizing Cheat Sheet

Quick reference for running GPUs day to day: sizing a GPU for a model, `nvidia-smi`, DCGM metrics, MIG, topology and hardware errors. Supports Modules 03, 04, 07 and 10.

## Mental Model

- **Memory capacity decides which GPU.** Memory bandwidth decides how fast it decodes.
- **Fit first, then price.** Pick the cheapest GPU that fits with headroom, then measure $/token.
- **Watch it:** `nvidia-smi` on the box, DCGM in Prometheus.
- **Know your errors:** Xid codes tell you whether to fix code or drain the node.

## Sizing a GPU

| Workload | Memory ≈ |
|---|---|
| Inference weights | `params × bytes` (fp16 2, fp8 1, int4 0.5) |
| Inference total | weights × ~1.2 + KV cache for your users × context |
| Full fine-tune (Adam, mixed precision) | ~16 bytes/param + activations |
| LoRA (bf16 base) | weights (2 B/param) + small adapter + activations |
| QLoRA (4-bit base) | ~0.5–0.7 B/param + adapter + activations |

| Model | fp16 serve | INT4 serve | LoRA | QLoRA | Full FT |
|---|---|---|---|---|---|
| 1.5B | ~4 GB | ~1.5 GB | ~6 GB | ~3 GB | ~24 GB |
| 7–8B | ~18 GB | ~6 GB | ~20 GB | ~8 GB | ~120 GB |
| 13B | ~30 GB | ~9 GB | ~32 GB | ~12 GB | ~210 GB |
| 70B | ~150 GB | ~42 GB | ~150 GB | ~45 GB | ~1.1 TB |

Rough numbers with short context. Long context and many users add KV cache on top.

## GPU Lineup

| GPU | Memory | Bandwidth | bf16 / fp8 | Good for | Cloud |
|---|---|---|---|---|---|
| T4 | 16 GB | ~0.3 TB/s | No / No | ≤3B, embeddings | g4dn, n1 |
| L4 | 24 GB | ~0.3 TB/s | Yes / Yes | 7–8B quantized serving | g6, g2 |
| A10G | 24 GB | ~0.6 TB/s | Yes / No | 7B serving, LoRA | g5 |
| L40S | 48 GB | ~0.86 TB/s | Yes / Yes | 13B, mid serving | g6e |
| A100 | 40/80 GB | ~1.6–2 TB/s | Yes / No | Training, 70B INT4 | p4d, a2 |
| H100 | 80 GB | ~3.3 TB/s | Yes / Yes | Big training, fast serving | p5, a3 |
| H200 | 141 GB | ~4.8 TB/s | Yes / Yes | Big models, long context | p5e, a3-ultra |

## nvidia-smi

```bash
nvidia-smi                                   # overview
watch -n 1 nvidia-smi                        # live
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
  --format=csv -l 5                          # log every 5 s
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi dmon -s pucm                      # power, util, clocks, memory per second
nvidia-smi -q -d PERFORMANCE                 # throttle reasons
nvidia-smi -q -d ECC                         # memory errors
nvidia-smi topo -m                           # GPU interconnect matrix
nvidia-smi nvlink --status
sudo nvidia-smi -pm 1                        # persistence mode
sudo nvidia-smi -pl 250 -i 0                 # power cap (W)
sudo nvidia-smi --gpu-reset -i 0             # reset an idle, stuck GPU
nvtop                                        # htop for GPUs
```

| `topo -m` value | Meaning | Speed |
|---|---|---|
| `NV#` | # NVLink connections | Fastest |
| `PIX` / `PXB` | Through PCIe switch(es) | Good |
| `PHB` | Through the CPU's PCIe host bridge | Slower |
| `SYS` | Across CPU sockets | Slowest |

## DCGM Metrics

```bash
docker run -d --gpus all -p 9400:9400 nvcr.io/nvidia/k8s/dcgm-exporter:latest
curl localhost:9400/metrics | grep DCGM_FI_DEV_GPU_UTIL
dcgmi diag -r 2          # health check (levels 1–4)
```

| Metric | Use |
|---|---|
| `DCGM_FI_DEV_GPU_UTIL` | % time busy |
| `DCGM_FI_PROF_SM_ACTIVE` | How much of the GPU is really working |
| `DCGM_FI_PROF_DRAM_ACTIVE` | Memory bandwidth use (decode lives here) |
| `DCGM_FI_DEV_FB_USED` / `FB_FREE` | Memory used / free (MiB) |
| `DCGM_FI_DEV_GPU_TEMP` | Temperature |
| `DCGM_FI_DEV_POWER_USAGE` | Power (W) |
| `DCGM_FI_DEV_XID_ERRORS` | Last Xid error |

```promql
avg by (Hostname, gpu) (DCGM_FI_DEV_GPU_UTIL)                    # util per GPU
max_over_time(DCGM_FI_DEV_GPU_TEMP[10m]) > 85                    # hot GPUs
changes(DCGM_FI_DEV_XID_ERRORS[15m]) > 0                         # new Xid errors
```

## MIG (A100 / H100)

```bash
sudo nvidia-smi -i 0 -mig 1                       # enable (then reset/reboot)
nvidia-smi mig -lgip                              # list profiles
sudo nvidia-smi mig -i 0 -cgi 3g.40gb,3g.40gb -C  # two halves of an A100 80GB
nvidia-smi -L                                     # list GPUs and MIG devices
sudo nvidia-smi mig -i 0 -dci && sudo nvidia-smi mig -i 0 -dgi   # tear down
```

## Errors & Health

```bash
sudo dmesg -T | grep -i xid
journalctl -k | grep -i nvrm
```

| Xid | Usually means | Action |
|---|---|---|
| 13, 31, 43 | Application fault (bad memory access, killed context) | Fix the code |
| 48, 63, 64, 94, 95 | ECC / row-remapping events | Watch; drain if it repeats |
| 74 | NVLink error | Check links, drain |
| 79 | GPU fell off the bus | Drain and reboot, likely hardware |
| 119, 120 | GSP firmware error | Driver update or reboot |

Exact meanings vary by driver; check NVIDIA's Xid catalog.

| Symptom | Check |
|---|---|
| GPU slower than expected | `-q -d PERFORMANCE` throttle reasons, temperature, power cap |
| Memory full, nothing running | `--query-compute-apps`; zombie process |
| `CUDA error: no CUDA-capable device` | Driver loaded? `nvidia-smi` works? Container got `--gpus`? |
| Multi-GPU slow | `topo -m`, NVLink status, `NCCL_DEBUG=INFO` |

## Common Gotchas

- **GPU-Util 100% doesn't mean efficient.** Check SM active.
- **vLLM pre-allocates memory**, so "memory used" is always high. Watch KV usage instead.
- **T4 has no bf16.** Use fp16 with a GradScaler.
- **MIG needs a reset** to turn on, and K8s needs the MIG strategy set.
- **Power caps and hot racks** quietly cut clocks.

## See Also

- Cheat sheets: [GPU computing](gpu-computing-cheat-sheet.md) · [GPU Docker](gpu-docker-cheat-sheet.md) · [Kubernetes for GPUs](kubernetes-gpu-cheat-sheet.md) · [LLM serving optimization](llm-serving-optimization-cheat-sheet.md)
- nvidia-smi docs: https://docs.nvidia.com/deploy/nvidia-smi/
- Xid catalog: https://docs.nvidia.com/deploy/xid-errors/
- DCGM exporter: https://github.com/NVIDIA/dcgm-exporter
