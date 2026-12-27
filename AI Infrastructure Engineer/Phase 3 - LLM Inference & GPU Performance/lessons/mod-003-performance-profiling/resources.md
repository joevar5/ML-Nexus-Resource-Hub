# Resources — Performance Profiling

- [Nsight Systems docs](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute docs](https://docs.nvidia.com/nsight-compute/)
- [PyTorch profiler guide](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [PyTorch memory_viz](https://pytorch.org/memory_viz)
- [GPU MODE Discord + lectures](https://www.youtube.com/@GPUMODE/) — community deep dives
- [Memory profiling, before and after](https://github.com/ai-infra-curriculum/ai-infra-engineer-solutions/tree/main/modules/mod-107-gpu-computing/exercise-07-gpu-memory-profiling) (companion repo)


---

## Further reading: Wafer GPU performance list

Curated links from [wafer-ai/gpu-perf-engineering-resources](https://github.com/wafer-ai/gpu-perf-engineering-resources) (MIT). Read these after the lecture notes, not before.

### Profiling, benchmarking, correctness

- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/) - System timelines, CPU-GPU interaction, and distributed traces.
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) - Kernel metrics, sections, replay, and roofline analysis.
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) - Memory, race, initialization, and synchronization checks.
- [CUTLASS GEMM measurement methodology](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html) - Reproducible GEMM benchmarking.
- [ROCm Compute Profiler](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/) - AMD performance counters and roofline analysis.
