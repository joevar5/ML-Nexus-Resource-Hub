# Lecture 05: Shipping a Kernel as a PyTorch Op

## Learning Objectives

By the end of this lesson, you will be able to:

- Wrap a CUDA kernel so Python calls it with `torch.Tensor` arguments, on PyTorch's current stream
- Register it as a custom op (`torch.library`) so `torch.compile`, autograd and fake tensors work
- Check dtype, contiguity and device with `TORCH_CHECK` before launching
- Benchmark it fairly against PyTorch and cuBLAS: warm-up, L2 flush, events, median and p95, achieved vs peak
- Test numerics against a reference, knowing why reduction order changes results

## Assumed from earlier

You have a correct kernel (Lesson 1 sanitizer run) with a measured speed against its roofline (Lessons 2 to 4). This lesson is the last mile: making it a safe, composable, honestly benchmarked op.

## Why

You wrote a CUDA kernel. Calling it from Python without ceremony is the goal.

PyTorch's `torch.utils.cpp_extension` builds C++ + CUDA sources into a Python
module that:
- Accepts `torch.Tensor` arguments
- Returns `torch.Tensor` outputs
- Plays well with autograd if you wire backward

## The wrapper

```cpp
#include <torch/extension.h>

extern "C" void launch_add(int n, const float* a, const float* b, float* c);

torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda(), "a must be CUDA");
    TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");
    auto c = torch::empty_like(a);
    launch_add(a.numel(), a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>());
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add, "Custom add (CUDA)");
}
```

## setup.py

```python
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="my_ops",
    ext_modules=[CUDAExtension("my_ops", ["my_ops.cpp", "add_kernel.cu"])],
    cmdclass={"build_ext": BuildExtension},
)
```

## Build + use

```bash
pip install -e .
python -c "import my_ops, torch; print(my_ops.add(torch.ones(10).cuda(), torch.ones(10).cuda()))"
```

## Register it as a custom op (so `torch.compile` can see it)

A raw pybind function is a black box to `torch.compile`: it causes a graph break. Registering through `torch.library` gives the compiler a schema and a shape rule:

```python
import torch
from torch.library import custom_op

@custom_op("my_ops::add", mutates_args=())
def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.add(a, b)                    # calls the CUDA extension

@add.register_fake
def _(a, b):                               # shape/dtype rule, no real compute
    return torch.empty_like(a)

# autograd, if you need it
def setup_context(ctx, inputs, output): ...
def backward(ctx, grad): return grad, grad
add.register_autograd(backward, setup_context=setup_context)
```

The **fake (meta) implementation** lets the compiler trace through your op without running it. Without it, `torch.compile(fullgraph=True)` fails on your op. Test it: run the op eagerly, under `torch.compile`, and under `torch.library.opcheck`.

## Benchmarking honestly

A benchmark is a controlled experiment. The checklist:

1. **Warm up** (20+ iterations): JIT, cuBLAS handles, clocks, allocator.
2. **Time on the GPU** with `torch.cuda.Event(enable_timing=True)`, not `time.time()`; synchronize before reading.
3. **Flush L2** between iterations (write a buffer larger than L2, 50 MB on H100) if production inputs will not be hot in cache. A kernel timed with its inputs resident in L2 reports bandwidth far above HBM peak.
4. **Many iterations, report median and p95**, not the minimum.
5. **Fix or record clocks** (`nvidia-smi -lgc`, or just record temperature and clock): thermal throttling produces drift.
6. **Compare at the shapes you will run**, including the awkward ones (non-multiple-of-tile, small batch).
7. **Report achieved vs roof**: GB/s as a fraction of HBM peak for memory-bound ops, TFLOPS as a fraction of the dtype's dense peak for compute-bound ones. "1.3× faster than PyTorch" is meaningless if PyTorch was at 40% of roof and you are at 52%.

```python
def bench(fn, *args, iters=100, warmup=20, flush=None):
    for _ in range(warmup): fn(*args)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush is not None: flush.zero_()         # evict L2
        starts[i].record(); fn(*args); ends[i].record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return ms[len(ms)//2], ms[int(len(ms)*0.95)]    # median, p95
```

Worked check: elementwise add of two 256 MB FP32 tensors on an H100 reads 512 MB and writes 256 MB = 768 MB. At 90% of 3.35 TB/s (3.0 TB/s) that is 0.25 ms. If your harness reports 0.08 ms, the data was in L2 or the timer is wrong.

## Testing numerics

Compare against a higher-precision reference, not just against PyTorch:

```python
ref = (a.double() @ b.double())
out = my_matmul(a.bfloat16(), b.bfloat16()).double()
rel = ((out - ref).norm() / ref.norm()).item()
assert rel < 2e-2        # BF16 GEMM, K in the thousands: ~1e-2 is normal; set per dtype
```

Use a norm-relative error for reductions: element-wise `allclose` with a tight tolerance fails on correct kernels because the sum order differs (see the deep dive below). Also test: shapes that are not tile multiples, K not a multiple of the tile, non-contiguous inputs (you should reject them or handle them), `requires_grad` inputs, and zero-size tensors.

## Companion

[engineer-solutions/mod-107 ex-02](https://github.com/ai-infra-curriculum/ai-infra-engineer-solutions/tree/main/modules/mod-107-gpu-computing/exercise-02-cuda-kernel) — working setup.py + bench.py.

---

## Deep dive: how it works (core logic)

### Anatomy of a PyTorch CUDA extension
1. **Kernel** (`.cu`): the `__global__` function.
2. **C++ wrapper:** takes `torch::Tensor`s, validates, launches:
```cpp
torch::Tensor my_op(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "need contiguous CUDA tensor");
  auto y = torch::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();   // launch on PyTorch's stream
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "my_op", [&] {
      kernel<scalar_t><<<G, B, 0, stream>>>(x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), x.numel());
  });
  return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("my_op", &my_op); }
```
3. **Build:** `torch.utils.cpp_extension.load_inline` / `load` (JIT) or a `setup.py` with `CUDAExtension`.
Three things people forget: launch on the **current stream** (or you break ordering), check dtype/contiguity, and make the output the right shape/dtype.

### Why correctness testing needs care ([Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/))
Floating-point addition is **not associative**: (a+b)+c ≠ a+(b+c) in the last bits. The result of a reduction depends on the *order* of additions. Kernels often change that order with batch size (e.g. split-K, different tile sizes, atomics). So the same prompt can give different logits depending on what else is in the batch. The fix is **batch-invariant kernels**: fix the reduction strategy independent of batch size (for RMSNorm, matmul and attention), at a small speed cost. Lesson for your extensions: compare against a reference with `allclose` and tolerances, and know your reduction order.

### Often you don't need CUDA
The [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) build fused softmax, matmul, fused attention in ~50 lines of Python each and get close to hand-written speed. Reach for raw CUDA only when Triton can't express it. Benchmark properly with [CUTLASS GEMM measurement methodology](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html) (warm-up, fixed clocks, many iterations, median), and run [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/).

### Read the originals

- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [CUTLASS GEMM measurement methodology](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html)
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/)

Source list: [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). The explanations above are a study summary; check the papers for exact figures.
