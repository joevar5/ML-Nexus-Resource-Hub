---
deck: infra/p2-vllm.deck.json
read: 6
---

# vLLM Cheat Sheet

Quick reference for serving LLMs with vLLM: commands, flags, the API, metrics and Kubernetes. Covers Module 10, Lesson 02 (and parts of 06 and 11).

> Flag names change between vLLM releases. Run `vllm serve --help` for your installed version.

## Mental Model

- `vllm serve <model>` gives you an **OpenAI-compatible API** on port 8000.
- **PagedAttention** stores the KV cache in small blocks, so little memory is wasted.
- **Continuous batching** adds and removes requests at every token step.
- Most tuning is four flags: **memory share, context length, batch size, GPUs**.

## Start a Server

```bash
pip install vllm

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name chat \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --api-key "$VLLM_API_KEY"

# Docker
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:latest --model meta-llama/Llama-3.1-8B-Instruct
```

## Key Flags

| Flag | What it does | Tune when |
|---|---|---|
| `--gpu-memory-utilization 0.90` | Share of GPU memory for weights + KV cache | Raise for more concurrency, lower if sharing the GPU |
| `--max-model-len 4096` | Max prompt + output tokens | OOM at start-up, or you don't need long context |
| `--max-num-seqs 128` | Max requests per batch | Preemptions or latency spikes |
| `--max-num-batched-tokens 8192` | Tokens per scheduler step | Balance prefill speed vs decode smoothness |
| `--tensor-parallel-size N` | Split each layer over N GPUs (one node) | Model doesn't fit one GPU |
| `--pipeline-parallel-size N` | Split layers over N stages (across nodes) | Model doesn't fit one node |
| `--enable-prefix-caching` | Reuse KV for shared prompt prefixes (on by default in recent releases) | Same system prompt / RAG template |
| `--quantization fp8` | Quantize weights on the fly | Ada/Hopper GPU, need memory |
| `--kv-cache-dtype fp8` | 8-bit KV cache | Need more concurrent requests |
| `--enable-lora --lora-modules name=path` | Serve LoRA adapters | Fine-tuned adapters on one base |
| `--speculative-config '{...}'` | Speculative decoding | Decode-bound, copy-heavy outputs |
| `--served-model-name` | Name clients use | Swap weights without client changes |
| `--api-key` | Require a bearer token | Always, if reachable by others |

## Call the API

```bash
curl localhost:8000/v1/models

curl localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "chat",
       "messages": [{"role": "user", "content": "Explain KV cache in one line."}],
       "temperature": 0, "max_tokens": 128, "stream": false}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["VLLM_API_KEY"])
stream = client.chat.completions.create(
    model="chat",
    messages=[{"role": "user", "content": "Write a SQL query for top 5 customers."}],
    temperature=0, max_tokens=256, stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

| Parameter | Use |
|---|---|
| `temperature: 0` | Repeatable output: SQL, evals, extraction |
| `max_tokens` | Always set; caps cost and latency |
| `stream: true` | Users see the first token fast |
| `stop: ["</sql>"]` | End generation at a marker |
| `response_format: {"type": "json_schema", ...}` | Force structured output |
| `model: "<lora-name>"` | Use a served LoRA adapter |

## Offline Batch Inference

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", max_model_len=4096, gpu_memory_utilization=0.9)
params = SamplingParams(temperature=0, max_tokens=256)
outputs = llm.generate(prompts, params)          # pass the whole list at once
for o in outputs:
    print(o.outputs[0].text)
```

## Metrics & Health

| Metric | Meaning | Watch for |
|---|---|---|
| `vllm:num_requests_waiting` | Queue length | Autoscaling signal; sustained > 0 = add replicas |
| `vllm:num_requests_running` | Requests in the batch | Near `max-num-seqs` = batch full |
| `vllm:kv_cache_usage_perc` | KV cache fill (0–1) | Near 1 = preemptions next |
| `vllm:num_preemptions_total` | Evicted requests | Any growth = memory pressure |
| `vllm:time_to_first_token_seconds` | TTFT histogram | p95 vs your SLO |
| `vllm:inter_token_latency_seconds` | Time between tokens (TPOT) | Decode smoothness |
| `vllm:generation_tokens_total` | Output tokens | `rate()` = tokens/s |

```promql
sum(vllm:num_requests_waiting)
histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
sum(rate(vllm:generation_tokens_total[5m]))
```

Metric names have changed across versions. Check `curl :8000/metrics` on your build.

## Benchmark

```bash
vllm bench serve \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset-name random --random-input-len 512 --random-output-len 128 \
  --num-prompts 500 --max-concurrency 32 \
  --goodput ttft:1000 tpot:50
```

Change **one** flag at a time and re-run the same benchmark.

## Kubernetes Deployment

```yaml
containers:
  - name: vllm
    image: vllm/vllm-openai:latest
    args: ["--model", "Qwen/Qwen2.5-1.5B-Instruct", "--max-model-len", "4096",
           "--gpu-memory-utilization", "0.90", "--enable-prefix-caching"]
    ports: [{ containerPort: 8000, name: http }]
    resources:
      limits: { nvidia.com/gpu: 1, memory: 32Gi }
    env:
      - name: HF_TOKEN
        valueFrom: { secretKeyRef: { name: hf, key: token } }
    startupProbe:
      httpGet: { path: /health, port: 8000 }
      failureThreshold: 60
      periodSeconds: 10
    readinessProbe:
      httpGet: { path: /health, port: 8000 }
    volumeMounts:
      - { name: shm, mountPath: /dev/shm }
      - { name: hf-cache, mountPath: /root/.cache/huggingface }
volumes:
  - name: shm
    emptyDir: { medium: Memory, sizeLimit: 8Gi }
  - name: hf-cache
    persistentVolumeClaim: { claimName: hf-cache }
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| OOM / "not enough KV cache" at start | Lower `--max-model-len`, raise `--gpu-memory-utilization`, quantize |
| Latency spikes under load | Preemptions: lower `--max-num-seqs`, `--kv-cache-dtype fp8` |
| Slow first token with long prompts | `--enable-prefix-caching`, check queue wait |
| Pod killed while loading | Add a `startupProbe` with a long budget |
| Weird or repeated output | Wrong chat template; use the `-Instruct` model and chat endpoint |
| NCCL errors with TP | `--ipc=host` / shm, check NVLink, `NCCL_DEBUG=INFO` |

## See Also

- Lessons: [vLLM deployment](../../lessons/mod-10-llm-infrastructure/02-vllm-deployment.md) · [Serving optimization](../../lessons/mod-10-llm-infrastructure/06-llm-serving-optimization.md) · [Autoscaling with KEDA](../../lessons/mod-10-llm-infrastructure/11-autoscaling-on-queue-depth-keda.md)
- Cheat sheets: [LLM serving optimization](llm-serving-optimization-cheat-sheet.md) · [LLM platform](llm-platform-cheat-sheet.md)
- vLLM docs: https://docs.vllm.ai/
