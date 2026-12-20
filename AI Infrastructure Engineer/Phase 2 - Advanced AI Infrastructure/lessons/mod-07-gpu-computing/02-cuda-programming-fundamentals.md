# Lesson 02: CUDA Programming Fundamentals

## Learning Objectives

By the end of this lesson, you will be able to:

1. Explain how a CUDA program splits work between the CPU (host) and GPU (device)
2. Read a kernel and work out which element each thread handles
3. Describe grids, blocks, threads and warps, and why warp divergence is slow
4. Copy data to and from the GPU and pick the right memory type
5. Write and launch a simple kernel, and check for errors
6. See how PyTorch uses CUDA for you

## Why Learn CUDA?

PyTorch hides almost all CUDA. You still want the basics, because they explain why some code is fast and some is slow, and they let you read error messages and profiler output. Think of it as learning how an engine works even though you mostly drive the car.

## The CUDA Programming Model

**CUDA** is NVIDIA's platform for running general programs on a GPU. You write C/C++ (or use PyTorch), and thousands of GPU threads run your code at once.

- **Why it exists:** a CPU has a few strong cores for one task at a time. A GPU has thousands of simple cores for the same small job on lots of data. Neural networks are mostly that job: millions of independent multiply-adds.
- **Before CUDA:** GPUs only drew graphics. To use one for maths, you had to disguise the data as textures and the code as pixel shaders. It was painful.
- **How it came about:** in 2007 NVIDIA redesigned the GPU so its cores could run any code and share fast memory. It added a compiler (`nvcc`) and libraries on top, so a GPU became programmable like a normal machine.
- **What it can't do well:** it only runs on NVIDIA GPUs, copying data between CPU and GPU is slow, and code that can't split into many independent pieces gains nothing.

The **host** is the CPU and its memory. The **device** is the GPU and its memory. Your program runs on the host, and asks the device to run small functions called **kernels**.

<figure class="viz">
<svg viewBox="0 0 340 204" role="img" aria-hidden="true"><defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#f0a020"/></marker></defs><text class="t" x="68" y="16" text-anchor="middle">Host (CPU)</text><text class="ta" x="272" y="16" text-anchor="middle">Device (GPU)</text><rect class="g" x="10" y="28" width="116" height="26" rx="13"/><text class="t" x="68" y="45" text-anchor="middle">1  cudaMalloc</text><rect class="g" x="214" y="28" width="116" height="26" rx="13"/><text class="s" x="272" y="45" text-anchor="middle">memory reserved</text><line x1="130" y1="41" x2="210" y2="41" stroke="#cfcfcf" stroke-width="1.6" marker-end="url(#ah)" opacity=".5"/><rect class="g" x="10" y="62" width="116" height="26" rx="13"/><text class="t" x="68" y="79" text-anchor="middle">2  cudaMemcpy</text><rect class="g" x="214" y="62" width="116" height="26" rx="13"/><text class="s" x="272" y="79" text-anchor="middle">inputs arrive</text><line x1="130" y1="75" x2="210" y2="75" stroke="#cfcfcf" stroke-width="1.6" marker-end="url(#ah)" opacity=".5"/><rect class="g" x="10" y="96" width="116" height="26" rx="13"/><text class="t" x="68" y="113" text-anchor="middle">3  launch</text><rect class="g" x="214" y="96" width="116" height="26" rx="13"/><text class="s" x="272" y="113" text-anchor="middle">threads run</text><line x1="130" y1="109" x2="210" y2="109" stroke="#cfcfcf" stroke-width="1.6" marker-end="url(#ah)" opacity=".5"/><rect class="g" x="10" y="130" width="116" height="26" rx="13"/><text class="t" x="68" y="147" text-anchor="middle">4  cudaMemcpy</text><rect class="g" x="214" y="130" width="116" height="26" rx="13"/><text class="s" x="272" y="147" text-anchor="middle">results come back</text><line x1="210" y1="143" x2="130" y2="143" stroke="#cfcfcf" stroke-width="1.6" marker-end="url(#ah)" opacity=".5"/><rect class="g" x="10" y="164" width="116" height="26" rx="13"/><text class="t" x="68" y="181" text-anchor="middle">5  cudaFree</text><rect class="g" x="214" y="164" width="116" height="26" rx="13"/><text class="s" x="272" y="181" text-anchor="middle">memory released</text><line x1="130" y1="177" x2="210" y2="177" stroke="#cfcfcf" stroke-width="1.6" marker-end="url(#ah)" opacity=".5"/><g class="vs vs5" style="--T:8.0s;--d:0.0s"><rect class="a" x="10" y="28" width="116" height="26" rx="13"/><text class="ta" x="68" y="45" text-anchor="middle">1  cudaMalloc</text><rect class="a" x="214" y="28" width="116" height="26" rx="13"/><text class="ta" x="272" y="45" text-anchor="middle">memory reserved</text><line x1="130" y1="41" x2="210" y2="41" stroke="#f0a020" stroke-width="2" marker-end="url(#ah)"/></g><g class="vs vs5" style="--T:8.0s;--d:1.6s"><rect class="a" x="10" y="62" width="116" height="26" rx="13"/><text class="ta" x="68" y="79" text-anchor="middle">2  cudaMemcpy</text><rect class="a" x="214" y="62" width="116" height="26" rx="13"/><text class="ta" x="272" y="79" text-anchor="middle">inputs arrive</text><line x1="130" y1="75" x2="210" y2="75" stroke="#f0a020" stroke-width="2" marker-end="url(#ah)"/></g><g class="vs vs5 k" style="--T:8.0s;--d:3.2s"><rect class="a" x="10" y="96" width="116" height="26" rx="13"/><text class="ta" x="68" y="113" text-anchor="middle">3  launch</text><rect class="a" x="214" y="96" width="116" height="26" rx="13"/><text class="ta" x="272" y="113" text-anchor="middle">threads run</text><line x1="130" y1="109" x2="210" y2="109" stroke="#f0a020" stroke-width="2" marker-end="url(#ah)"/></g><g class="vs vs5" style="--T:8.0s;--d:4.800000000000001s"><rect class="a" x="10" y="130" width="116" height="26" rx="13"/><text class="ta" x="68" y="147" text-anchor="middle">4  cudaMemcpy</text><rect class="a" x="214" y="130" width="116" height="26" rx="13"/><text class="ta" x="272" y="147" text-anchor="middle">results come back</text><line x1="210" y1="143" x2="130" y2="143" stroke="#f0a020" stroke-width="2" marker-end="url(#ah)"/></g><g class="vs vs5" style="--T:8.0s;--d:6.4s"><rect class="a" x="10" y="164" width="116" height="26" rx="13"/><text class="ta" x="68" y="181" text-anchor="middle">5  cudaFree</text><rect class="a" x="214" y="164" width="116" height="26" rx="13"/><text class="ta" x="272" y="181" text-anchor="middle">memory released</text><line x1="130" y1="177" x2="210" y2="177" stroke="#f0a020" stroke-width="2" marker-end="url(#ah)"/></g></svg>
<figcaption>A CUDA program is five steps: allocate, copy in, launch, copy out, free.</figcaption>
</figure>

```cpp
__global__ void myKernel(float* data, int n) { /* runs on the GPU */ }

float* d_data;
cudaMalloc(&d_data, bytes);                                   // 1 allocate on the GPU
cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);    // 2 copy inputs in
myKernel<<<blocks, threads>>>(d_data, n);                     // 3 launch
cudaMemcpy(h_out, d_data, bytes, cudaMemcpyDeviceToHost);     // 4 copy results back
cudaFree(d_data);                                             // 5 free
```

Three keywords tell the compiler where code runs:

| Keyword | Runs on | Called from |
|---|---|---|
| `__global__` | GPU | CPU (this is a kernel) |
| `__device__` | GPU | GPU |
| `__host__` | CPU | CPU |

## Threads, Blocks and Grids

A kernel launch creates thousands of threads. The GPU groups them in two levels:

- **Thread:** one worker. It runs your kernel once, on one piece of data.
- **Block:** a group of threads (for example 256). A block runs together on one SM (the GPU's processing unit).
- **Grid:** all the blocks of one launch.

<figure class="viz">
<svg viewBox="0 0 340 202" role="img" aria-hidden="true"><text class="t" x="170" y="14" text-anchor="middle">Threads read the array in parallel</text><rect class="g" x="20" y="26" width="92" height="52" rx="8"/><text class="s" x="66" y="40" text-anchor="middle">Block 0</text><rect class="g" x="28" y="50" width="16" height="16" rx="3"/><text class="s" x="36" y="62" text-anchor="middle">0</text><rect class="g" x="48" y="50" width="16" height="16" rx="3"/><text class="s" x="56" y="62" text-anchor="middle">1</text><rect class="g" x="68" y="50" width="16" height="16" rx="3"/><text class="s" x="76" y="62" text-anchor="middle">2</text><rect class="g" x="88" y="50" width="16" height="16" rx="3"/><text class="s" x="96" y="62" text-anchor="middle">3</text><rect class="g" x="120" y="26" width="92" height="52" rx="8"/><text class="s" x="166" y="40" text-anchor="middle">Block 1</text><rect class="g" x="128" y="50" width="16" height="16" rx="3"/><text class="s" x="136" y="62" text-anchor="middle">0</text><rect class="g" x="148" y="50" width="16" height="16" rx="3"/><text class="s" x="156" y="62" text-anchor="middle">1</text><rect class="g" x="168" y="50" width="16" height="16" rx="3"/><text class="s" x="176" y="62" text-anchor="middle">2</text><rect class="g" x="188" y="50" width="16" height="16" rx="3"/><text class="s" x="196" y="62" text-anchor="middle">3</text><rect class="g" x="220" y="26" width="92" height="52" rx="8"/><text class="s" x="266" y="40" text-anchor="middle">Block 2</text><rect class="g" x="228" y="50" width="16" height="16" rx="3"/><text class="s" x="236" y="62" text-anchor="middle">0</text><rect class="g" x="248" y="50" width="16" height="16" rx="3"/><text class="s" x="256" y="62" text-anchor="middle">1</text><rect class="g" x="268" y="50" width="16" height="16" rx="3"/><text class="s" x="276" y="62" text-anchor="middle">2</text><rect class="g" x="288" y="50" width="16" height="16" rx="3"/><text class="s" x="296" y="62" text-anchor="middle">3</text><rect class="g" x="16" y="118" width="22" height="22" rx="4"/><text class="s" x="27" y="133" text-anchor="middle">0</text><rect class="g" x="42" y="118" width="22" height="22" rx="4"/><text class="s" x="53" y="133" text-anchor="middle">1</text><rect class="g" x="68" y="118" width="22" height="22" rx="4"/><text class="s" x="79" y="133" text-anchor="middle">2</text><rect class="g" x="94" y="118" width="22" height="22" rx="4"/><text class="s" x="105" y="133" text-anchor="middle">3</text><rect class="g" x="120" y="118" width="22" height="22" rx="4"/><text class="s" x="131" y="133" text-anchor="middle">4</text><rect class="g" x="146" y="118" width="22" height="22" rx="4"/><text class="s" x="157" y="133" text-anchor="middle">5</text><rect class="g" x="172" y="118" width="22" height="22" rx="4"/><text class="s" x="183" y="133" text-anchor="middle">6</text><rect class="g" x="198" y="118" width="22" height="22" rx="4"/><text class="s" x="209" y="133" text-anchor="middle">7</text><rect class="g" x="224" y="118" width="22" height="22" rx="4"/><text class="s" x="235" y="133" text-anchor="middle">8</text><rect class="g" x="250" y="118" width="22" height="22" rx="4"/><text class="s" x="261" y="133" text-anchor="middle">9</text><rect class="g" x="276" y="118" width="22" height="22" rx="4"/><text class="s" x="287" y="133" text-anchor="middle">10</text><rect class="g" x="302" y="118" width="22" height="22" rx="4"/><text class="s" x="313" y="133" text-anchor="middle">11</text><text class="s" x="170" y="156" text-anchor="middle">Array in memory</text><text class="t" x="170" y="176" text-anchor="middle">i = blockIdx.x * blockDim.x + threadIdx.x</text><rect class="al vzb" x="20" y="26" width="92" height="52" rx="8" style="--d:0.0s"/><rect class="al vzb" x="120" y="26" width="92" height="52" rx="8" style="--d:5.6s"/><rect class="al vzb" x="220" y="26" width="92" height="52" rx="8" style="--d:11.2s"/><g class="vzo" style="--d:0.0s"><line x1="36" y1="66" x2="27" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="28" y="50" width="16" height="16" rx="3"/><text class="ta" x="36" y="62" text-anchor="middle">0</text><rect class="a" x="16" y="118" width="22" height="22" rx="4"/><text class="ta" x="27" y="133" text-anchor="middle">0</text><text class="ta" x="170" y="194" text-anchor="middle">i = 0 * 4 + 0 = 0</text></g><g class="vzo" style="--d:1.4s"><line x1="56" y1="66" x2="53" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="48" y="50" width="16" height="16" rx="3"/><text class="ta" x="56" y="62" text-anchor="middle">1</text><rect class="a" x="42" y="118" width="22" height="22" rx="4"/><text class="ta" x="53" y="133" text-anchor="middle">1</text><text class="ta" x="170" y="194" text-anchor="middle">i = 0 * 4 + 1 = 1</text></g><g class="vzo" style="--d:2.8s"><line x1="76" y1="66" x2="79" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="68" y="50" width="16" height="16" rx="3"/><text class="ta" x="76" y="62" text-anchor="middle">2</text><rect class="a" x="68" y="118" width="22" height="22" rx="4"/><text class="ta" x="79" y="133" text-anchor="middle">2</text><text class="ta" x="170" y="194" text-anchor="middle">i = 0 * 4 + 2 = 2</text></g><g class="vzo" style="--d:4.2s"><line x1="96" y1="66" x2="105" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="88" y="50" width="16" height="16" rx="3"/><text class="ta" x="96" y="62" text-anchor="middle">3</text><rect class="a" x="94" y="118" width="22" height="22" rx="4"/><text class="ta" x="105" y="133" text-anchor="middle">3</text><text class="ta" x="170" y="194" text-anchor="middle">i = 0 * 4 + 3 = 3</text></g><g class="vzo" style="--d:5.6s"><line x1="136" y1="66" x2="131" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="128" y="50" width="16" height="16" rx="3"/><text class="ta" x="136" y="62" text-anchor="middle">0</text><rect class="a" x="120" y="118" width="22" height="22" rx="4"/><text class="ta" x="131" y="133" text-anchor="middle">4</text><text class="ta" x="170" y="194" text-anchor="middle">i = 1 * 4 + 0 = 4</text></g><g class="vzo" style="--d:7.0s"><line x1="156" y1="66" x2="157" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="148" y="50" width="16" height="16" rx="3"/><text class="ta" x="156" y="62" text-anchor="middle">1</text><rect class="a" x="146" y="118" width="22" height="22" rx="4"/><text class="ta" x="157" y="133" text-anchor="middle">5</text><text class="ta" x="170" y="194" text-anchor="middle">i = 1 * 4 + 1 = 5</text></g><g class="vzo k" style="--d:8.4s"><line x1="176" y1="66" x2="183" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="168" y="50" width="16" height="16" rx="3"/><text class="ta" x="176" y="62" text-anchor="middle">2</text><rect class="a" x="172" y="118" width="22" height="22" rx="4"/><text class="ta" x="183" y="133" text-anchor="middle">6</text><text class="ta" x="170" y="194" text-anchor="middle">i = 1 * 4 + 2 = 6</text></g><g class="vzo" style="--d:9.8s"><line x1="196" y1="66" x2="209" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="188" y="50" width="16" height="16" rx="3"/><text class="ta" x="196" y="62" text-anchor="middle">3</text><rect class="a" x="198" y="118" width="22" height="22" rx="4"/><text class="ta" x="209" y="133" text-anchor="middle">7</text><text class="ta" x="170" y="194" text-anchor="middle">i = 1 * 4 + 3 = 7</text></g><g class="vzo" style="--d:11.2s"><line x1="236" y1="66" x2="235" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="228" y="50" width="16" height="16" rx="3"/><text class="ta" x="236" y="62" text-anchor="middle">0</text><rect class="a" x="224" y="118" width="22" height="22" rx="4"/><text class="ta" x="235" y="133" text-anchor="middle">8</text><text class="ta" x="170" y="194" text-anchor="middle">i = 2 * 4 + 0 = 8</text></g><g class="vzo" style="--d:12.6s"><line x1="256" y1="66" x2="261" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="248" y="50" width="16" height="16" rx="3"/><text class="ta" x="256" y="62" text-anchor="middle">1</text><rect class="a" x="250" y="118" width="22" height="22" rx="4"/><text class="ta" x="261" y="133" text-anchor="middle">9</text><text class="ta" x="170" y="194" text-anchor="middle">i = 2 * 4 + 1 = 9</text></g><g class="vzo" style="--d:14.0s"><line x1="276" y1="66" x2="287" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="268" y="50" width="16" height="16" rx="3"/><text class="ta" x="276" y="62" text-anchor="middle">2</text><rect class="a" x="276" y="118" width="22" height="22" rx="4"/><text class="ta" x="287" y="133" text-anchor="middle">10</text><text class="ta" x="170" y="194" text-anchor="middle">i = 2 * 4 + 2 = 10</text></g><g class="vzo" style="--d:15.4s"><line x1="296" y1="66" x2="313" y2="118" stroke="#f0a020" stroke-width="1.5"/><rect class="a" x="288" y="50" width="16" height="16" rx="3"/><text class="ta" x="296" y="62" text-anchor="middle">3</text><rect class="a" x="302" y="118" width="22" height="22" rx="4"/><text class="ta" x="313" y="133" text-anchor="middle">11</text><text class="ta" x="170" y="194" text-anchor="middle">i = 2 * 4 + 3 = 11</text></g></svg>
<figcaption>Each thread turns its block and thread numbers into the index of the element it owns.</figcaption>
</figure>

Every thread finds its own data in three steps, using built-in variables:

1. `threadIdx.x`: my position inside my block.
2. `blockIdx.x`: which block I am in.
3. `blockDim.x`: how many threads each block has.

Combine them into one global index, and each thread picks its own element:

```cpp
__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];        // the guard: the grid is rounded up, so extra threads must do nothing
}

int threads = 256;
int blocks  = (n + threads - 1) / threads;   // round up so every element is covered
vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
```

Pick a block size that is a multiple of 32 (128 or 256 are common defaults). The next section explains why.

## Warps: The Hidden Group of 32

Blocks and warps are two different ways of grouping the same threads:

| | Block | Warp |
|---|---|---|
| Who decides | You, in `<<<blocks, threads>>>` | The GPU, always |
| Size | Any size up to 1024 (for example 256) | Always 32 threads |
| Purpose | Threads share memory and can wait for each other | The unit the GPU actually runs |

You never create warps. The GPU cuts each block into groups of 32 consecutive threads. A block of 256 threads becomes **8 warps**: threads 0-31, 32-63, and so on up to 224-255.

All 32 threads of a warp run the **same instruction at the same time**, like a row of soldiers marching in step.

<figure class="viz">
<svg viewBox="0 0 340 180" role="img" aria-hidden="true"><text class="s" x="170" y="14" text-anchor="middle">A warp = 32 threads (16 shown)</text><text class="t" x="14" y="40" text-anchor="start">No branch</text><text class="s" x="14" y="63" text-anchor="start">1 pass</text><text class="t" x="14" y="92" text-anchor="start">if / else inside a warp</text><text class="s" x="14" y="115" text-anchor="start">pass 1</text><text class="s" x="14" y="139" text-anchor="start">pass 2</text><rect class="g" x="110" y="50" width="11" height="18" rx="2"/><rect class="g" x="123" y="50" width="11" height="18" rx="2"/><rect class="g" x="136" y="50" width="11" height="18" rx="2"/><rect class="g" x="149" y="50" width="11" height="18" rx="2"/><rect class="g" x="162" y="50" width="11" height="18" rx="2"/><rect class="g" x="175" y="50" width="11" height="18" rx="2"/><rect class="g" x="188" y="50" width="11" height="18" rx="2"/><rect class="g" x="201" y="50" width="11" height="18" rx="2"/><rect class="g" x="214" y="50" width="11" height="18" rx="2"/><rect class="g" x="227" y="50" width="11" height="18" rx="2"/><rect class="g" x="240" y="50" width="11" height="18" rx="2"/><rect class="g" x="253" y="50" width="11" height="18" rx="2"/><rect class="g" x="266" y="50" width="11" height="18" rx="2"/><rect class="g" x="279" y="50" width="11" height="18" rx="2"/><rect class="g" x="292" y="50" width="11" height="18" rx="2"/><rect class="g" x="305" y="50" width="11" height="18" rx="2"/><rect class="g" x="110" y="102" width="11" height="18" rx="2"/><rect class="g" x="123" y="102" width="11" height="18" rx="2"/><rect class="g" x="136" y="102" width="11" height="18" rx="2"/><rect class="g" x="149" y="102" width="11" height="18" rx="2"/><rect class="g" x="162" y="102" width="11" height="18" rx="2"/><rect class="g" x="175" y="102" width="11" height="18" rx="2"/><rect class="g" x="188" y="102" width="11" height="18" rx="2"/><rect class="g" x="201" y="102" width="11" height="18" rx="2"/><rect class="g" x="214" y="102" width="11" height="18" rx="2"/><rect class="g" x="227" y="102" width="11" height="18" rx="2"/><rect class="g" x="240" y="102" width="11" height="18" rx="2"/><rect class="g" x="253" y="102" width="11" height="18" rx="2"/><rect class="g" x="266" y="102" width="11" height="18" rx="2"/><rect class="g" x="279" y="102" width="11" height="18" rx="2"/><rect class="g" x="292" y="102" width="11" height="18" rx="2"/><rect class="g" x="305" y="102" width="11" height="18" rx="2"/><rect class="g" x="110" y="126" width="11" height="18" rx="2"/><rect class="g" x="123" y="126" width="11" height="18" rx="2"/><rect class="g" x="136" y="126" width="11" height="18" rx="2"/><rect class="g" x="149" y="126" width="11" height="18" rx="2"/><rect class="g" x="162" y="126" width="11" height="18" rx="2"/><rect class="g" x="175" y="126" width="11" height="18" rx="2"/><rect class="g" x="188" y="126" width="11" height="18" rx="2"/><rect class="g" x="201" y="126" width="11" height="18" rx="2"/><rect class="g" x="214" y="126" width="11" height="18" rx="2"/><rect class="g" x="227" y="126" width="11" height="18" rx="2"/><rect class="g" x="240" y="126" width="11" height="18" rx="2"/><rect class="g" x="253" y="126" width="11" height="18" rx="2"/><rect class="g" x="266" y="126" width="11" height="18" rx="2"/><rect class="g" x="279" y="126" width="11" height="18" rx="2"/><rect class="g" x="292" y="126" width="11" height="18" rx="2"/><rect class="g" x="305" y="126" width="11" height="18" rx="2"/><text class="s" x="170" y="168" text-anchor="middle">Half the threads wait each time, so it takes twice as long.</text><g class="vs vs3" style="--T:7.199999999999999s;--d:0.0s"><rect class="a" x="110" y="50" width="11" height="18" rx="2"/><rect class="a" x="123" y="50" width="11" height="18" rx="2"/><rect class="a" x="136" y="50" width="11" height="18" rx="2"/><rect class="a" x="149" y="50" width="11" height="18" rx="2"/><rect class="a" x="162" y="50" width="11" height="18" rx="2"/><rect class="a" x="175" y="50" width="11" height="18" rx="2"/><rect class="a" x="188" y="50" width="11" height="18" rx="2"/><rect class="a" x="201" y="50" width="11" height="18" rx="2"/><rect class="a" x="214" y="50" width="11" height="18" rx="2"/><rect class="a" x="227" y="50" width="11" height="18" rx="2"/><rect class="a" x="240" y="50" width="11" height="18" rx="2"/><rect class="a" x="253" y="50" width="11" height="18" rx="2"/><rect class="a" x="266" y="50" width="11" height="18" rx="2"/><rect class="a" x="279" y="50" width="11" height="18" rx="2"/><rect class="a" x="292" y="50" width="11" height="18" rx="2"/><rect class="a" x="305" y="50" width="11" height="18" rx="2"/></g><g class="vs vs3 k" style="--T:7.199999999999999s;--d:2.4s"><rect class="a" x="110" y="102" width="11" height="18" rx="2"/><rect class="a" x="123" y="102" width="11" height="18" rx="2"/><rect class="a" x="136" y="102" width="11" height="18" rx="2"/><rect class="a" x="149" y="102" width="11" height="18" rx="2"/><rect class="a" x="162" y="102" width="11" height="18" rx="2"/><rect class="a" x="175" y="102" width="11" height="18" rx="2"/><rect class="a" x="188" y="102" width="11" height="18" rx="2"/><rect class="a" x="201" y="102" width="11" height="18" rx="2"/></g><g class="vs vs3 k" style="--T:7.199999999999999s;--d:4.8s"><rect class="a" x="214" y="126" width="11" height="18" rx="2"/><rect class="a" x="227" y="126" width="11" height="18" rx="2"/><rect class="a" x="240" y="126" width="11" height="18" rx="2"/><rect class="a" x="253" y="126" width="11" height="18" rx="2"/><rect class="a" x="266" y="126" width="11" height="18" rx="2"/><rect class="a" x="279" y="126" width="11" height="18" rx="2"/><rect class="a" x="292" y="126" width="11" height="18" rx="2"/><rect class="a" x="305" y="126" width="11" height="18" rx="2"/></g></svg>
<figcaption>Threads in a warp move in lockstep. A branch that splits them runs both paths one after the other.</figcaption>
</figure>

This is fast, until the threads of one warp disagree at an `if`:

1. Some threads want the `if` path, others want the `else` path.
2. The warp cannot split, so the GPU runs the `if` path first. The other threads wait.
3. Then it runs the `else` path. The first group waits.

This is **warp divergence**: the two paths run one after the other, so the warp takes about twice as long.

```cpp
// Slow: even and odd threads in the same warp take different paths
if (threadIdx.x % 2 == 0) doA(); else doB();

// Better: branch on whole warps, so each warp stays together
if ((threadIdx.x / 32) % 2 == 0) doA(); else doB();
```

**Why warps matter to you:** you never write "warp code", but warps decide your speed.

- Make the block size a multiple of 32, or the last warp runs partly empty.
- Keep `if` branches the same for all 32 threads of a warp.
- When a warp's 32 threads read neighbouring memory addresses, the GPU fetches them in one go.

**Trap:** `__syncthreads()` makes every thread in a block wait for the others. Never put it inside a branch that only some threads take, or the block hangs forever.

**Rule of thumb:** keep branches simple, and decide them per warp (`threadIdx.x / 32`), not per thread.

## Memory: Use the Fastest One You Can

<figure class="viz">
<svg viewBox="0 0 340 184" role="img" aria-hidden="true"><text class="t" x="170" y="14" text-anchor="middle">Where data lives</text><rect class="g" x="14" y="26" width="312" height="34" rx="8"/><text class="t" x="26" y="47" text-anchor="start">Registers</text><text class="s" x="170" y="47" text-anchor="middle">one thread</text><text class="s" x="314" y="47" text-anchor="end">fastest</text><rect class="g" x="14" y="70" width="312" height="34" rx="8"/><text class="t" x="26" y="91" text-anchor="start">Shared memory</text><text class="s" x="170" y="91" text-anchor="middle">one block</text><text class="s" x="314" y="91" text-anchor="end">fast</text><rect class="g" x="14" y="114" width="312" height="34" rx="8"/><text class="t" x="26" y="135" text-anchor="start">Global memory</text><text class="s" x="170" y="135" text-anchor="middle">every thread</text><text class="s" x="314" y="135" text-anchor="end">slowest, biggest</text><text class="s" x="170" y="172" text-anchor="middle">Load once, reuse from fast memory</text><g class="vs vs3" style="--T:5.4s;--d:0.0s"><rect class="a" x="14" y="114" width="312" height="34" rx="8"/><text class="ta" x="26" y="135" text-anchor="start">Global memory</text><text class="ta" x="170" y="135" text-anchor="middle">every thread</text><text class="ta" x="314" y="135" text-anchor="end">slowest, biggest</text></g><g class="vs vs3 k" style="--T:5.4s;--d:1.8s"><rect class="a" x="14" y="70" width="312" height="34" rx="8"/><text class="ta" x="26" y="91" text-anchor="start">Shared memory</text><text class="ta" x="170" y="91" text-anchor="middle">one block</text><text class="ta" x="314" y="91" text-anchor="end">fast</text></g><g class="vs vs3" style="--T:5.4s;--d:3.6s"><rect class="a" x="14" y="26" width="312" height="34" rx="8"/><text class="ta" x="26" y="47" text-anchor="start">Registers</text><text class="ta" x="170" y="47" text-anchor="middle">one thread</text><text class="ta" x="314" y="47" text-anchor="end">fastest</text></g></svg>
<figcaption>Use the fastest memory you can for the data you reuse most.</figcaption>
</figure>

| Memory | Who can see it | Speed | How you get it |
|---|---|---|---|
| Registers | One thread | Fastest | Ordinary local variables |
| Shared memory | One block | Fast | `__shared__` |
| Global memory | Every thread | Slowest, but biggest | `cudaMalloc` |

The pattern is: load from slow global memory **once**, keep the data in shared memory or registers, and reuse it.

```cpp
__shared__ float tile[256];          // one copy per block, visible to all its threads
tile[threadIdx.x] = in[i];           // each thread loads one element from global memory
__syncthreads();                     // wait until the whole block has loaded
// now every thread can read any tile[...] quickly
```

### Moving data

Copying between CPU and GPU memory is far slower than the maths, so:

- Copy as little as you can, and keep data on the GPU between kernels.
- Plain host memory is staged by the driver before the copy. **Pinned memory** (`cudaMallocHost`) can be copied directly, so it is faster and allows async copies.

## Check for Errors

A kernel launch returns immediately and the GPU runs it in the background, so an error may show up later. Check after every launch:

```cpp
#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("%s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

myKernel<<<blocks, threads>>>(d_data, n);
CUDA_CHECK(cudaGetLastError());        // was the launch itself valid?
CUDA_CHECK(cudaDeviceSynchronize());   // did the kernel run without errors?
```

Wrap every `cuda...` call in `CUDA_CHECK` while you are learning.

## CUDA in PyTorch

PyTorch hides all of this. When you run `x @ y` on the GPU, it launches ready-made kernels from libraries like cuBLAS.

<figure class="viz">
<svg viewBox="0 0 340 220" role="img" aria-hidden="true"><text class="t" x="170" y="14" text-anchor="middle">What runs when you write x @ y</text><rect class="g" x="60" y="26" width="220" height="28" rx="8"/><text class="s" x="170" y="44" text-anchor="middle">Your Python  ·  x @ y</text><line class="gl" x1="170" y1="54" x2="170" y2="64"/><rect class="g" x="60" y="64" width="220" height="28" rx="8"/><text class="s" x="170" y="82" text-anchor="middle">PyTorch  ·  picks the right kernel</text><line class="gl" x1="170" y1="92" x2="170" y2="102"/><rect class="g" x="60" y="102" width="220" height="28" rx="8"/><text class="s" x="170" y="120" text-anchor="middle">cuBLAS / cuDNN  ·  tuned CUDA kernels</text><line class="gl" x1="170" y1="130" x2="170" y2="140"/><rect class="g" x="60" y="140" width="220" height="28" rx="8"/><text class="s" x="170" y="158" text-anchor="middle">CUDA driver  ·  launches on the GPU</text><line class="gl" x1="170" y1="168" x2="170" y2="178"/><rect class="g" x="60" y="178" width="220" height="28" rx="8"/><text class="s" x="170" y="196" text-anchor="middle">GPU  ·  does the math</text><g class="vs vs5" style="--T:7.0s;--d:0.0s"><rect class="a" x="60" y="26" width="220" height="28" rx="8"/><text class="ta" x="170" y="44" text-anchor="middle">Your Python  ·  x @ y</text></g><g class="vs vs5" style="--T:7.0s;--d:1.4s"><line x1="170" y1="54" x2="170" y2="64" stroke="#f0a020" stroke-width="1.8"/><rect class="a" x="60" y="64" width="220" height="28" rx="8"/><text class="ta" x="170" y="82" text-anchor="middle">PyTorch  ·  picks the right kernel</text></g><g class="vs vs5 k" style="--T:7.0s;--d:2.8s"><line x1="170" y1="92" x2="170" y2="102" stroke="#f0a020" stroke-width="1.8"/><rect class="a" x="60" y="102" width="220" height="28" rx="8"/><text class="ta" x="170" y="120" text-anchor="middle">cuBLAS / cuDNN  ·  tuned CUDA kernels</text></g><g class="vs vs5" style="--T:7.0s;--d:4.199999999999999s"><line x1="170" y1="130" x2="170" y2="140" stroke="#f0a020" stroke-width="1.8"/><rect class="a" x="60" y="140" width="220" height="28" rx="8"/><text class="ta" x="170" y="158" text-anchor="middle">CUDA driver  ·  launches on the GPU</text></g><g class="vs vs5" style="--T:7.0s;--d:5.6s"><line x1="170" y1="168" x2="170" y2="178" stroke="#f0a020" stroke-width="1.8"/><rect class="a" x="60" y="178" width="220" height="28" rx="8"/><text class="ta" x="170" y="196" text-anchor="middle">GPU  ·  does the math</text></g></svg>
<figcaption>PyTorch calls ready-made CUDA kernels for you. Writing your own is rarely needed.</figcaption>
</figure>

```python
import torch

x = torch.randn(1000, 1000).cuda()   # allocate on the GPU and copy in (steps 1 and 2)
y = x @ x                            # PyTorch launches a CUDA kernel (step 3)
print(y.device, y.is_cuda)           # cuda:0 True
out = y.cpu()                        # copy back (step 4)
```

Every PyTorch GPU operation is the same five steps you just saw. When you need something PyTorch lacks, you can write a kernel and load it with `torch.utils.cpp_extension.load_inline`, or use Triton, which Phase 3 covers.

## Performance Tips

<figure class="viz">
<svg viewBox="0 0 340 204" role="img" aria-hidden="true"><defs><marker id="ah2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#f0a020"/></marker></defs><text class="t" x="170" y="14" text-anchor="middle">Five habits for fast kernels</text><rect class="g" x="10" y="26" width="320" height="26" rx="8"/><text class="t" x="22" y="43" text-anchor="start">1  Many threads</text><rect class="g" x="214" y="34" width="10" height="10" rx="2"/><rect class="g" x="228" y="34" width="10" height="10" rx="2"/><rect class="g" x="242" y="34" width="10" height="10" rx="2"/><rect class="g" x="256" y="34" width="10" height="10" rx="2"/><rect class="g" x="270" y="34" width="10" height="10" rx="2"/><rect class="g" x="284" y="34" width="10" height="10" rx="2"/><rect class="g" x="298" y="34" width="10" height="10" rx="2"/><rect class="g" x="312" y="34" width="10" height="10" rx="2"/><rect class="g" x="10" y="60" width="320" height="26" rx="8"/><text class="t" x="22" y="77" text-anchor="start">2  Coalesced reads</text><rect class="g" x="214" y="68" width="112" height="10" rx="2"/><line x1="228" y1="68" x2="228" y2="78" stroke="#fff" stroke-width="1"/><line x1="242" y1="68" x2="242" y2="78" stroke="#fff" stroke-width="1"/><line x1="256" y1="68" x2="256" y2="78" stroke="#fff" stroke-width="1"/><line x1="270" y1="68" x2="270" y2="78" stroke="#fff" stroke-width="1"/><line x1="284" y1="68" x2="284" y2="78" stroke="#fff" stroke-width="1"/><line x1="298" y1="68" x2="298" y2="78" stroke="#fff" stroke-width="1"/><line x1="312" y1="68" x2="312" y2="78" stroke="#fff" stroke-width="1"/><rect class="g" x="10" y="94" width="320" height="26" rx="8"/><text class="t" x="22" y="111" text-anchor="start">3  Reuse in shared</text><rect class="g" x="214" y="102" width="44" height="10" rx="2"/><line x1="264" y1="107" x2="282" y2="107" stroke="#f0a020" stroke-width="1.6" marker-end="url(#ah2)" opacity="0.35"/><rect class="g" x="288" y="102" width="22" height="10" rx="2"/><rect class="g" x="10" y="128" width="320" height="26" rx="8"/><text class="t" x="22" y="145" text-anchor="start">4  No warp splits</text><rect class="g" x="214" y="133" width="10" height="10" rx="2"/><rect class="g" x="228" y="133" width="10" height="10" rx="2"/><rect class="g" x="242" y="133" width="10" height="10" rx="2"/><rect class="g" x="256" y="133" width="10" height="10" rx="2"/><rect class="g" x="270" y="133" width="10" height="10" rx="2"/><rect class="g" x="284" y="133" width="10" height="10" rx="2"/><rect class="g" x="298" y="133" width="10" height="10" rx="2"/><rect class="g" x="312" y="133" width="10" height="10" rx="2"/><line x1="214" y1="148" x2="322" y2="148" stroke="#f0a020" stroke-width="1.6" opacity="0.35"/><rect class="g" x="10" y="162" width="320" height="26" rx="8"/><text class="t" x="22" y="179" text-anchor="start">5  Few copies</text><rect class="g" x="214" y="168" width="30" height="14" rx="2"/><line x1="250" y1="175" x2="272" y2="175" stroke="#f0a020" stroke-width="1.6" marker-end="url(#ah2)" opacity="0.35"/><rect class="g" x="278" y="168" width="30" height="14" rx="2"/><text class="s" x="316" y="179" text-anchor="start">1x</text><g class="vs vs5 k" style="--T:8s;--d:0.0s"><rect class="a" x="10" y="26" width="320" height="26" rx="8"/><text class="ta" x="22" y="43" text-anchor="start">1  Many threads</text><rect class="a" style="stroke:#f0a020" x="214" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="228" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="242" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="256" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="270" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="284" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="298" y="34" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="312" y="34" width="10" height="10" rx="2"/></g><g class="vs vs5" style="--T:8s;--d:1.6s"><rect class="a" x="10" y="60" width="320" height="26" rx="8"/><text class="ta" x="22" y="77" text-anchor="start">2  Coalesced reads</text><rect class="a" style="stroke:#f0a020" x="214" y="68" width="112" height="10" rx="2"/><line x1="228" y1="68" x2="228" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="242" y1="68" x2="242" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="256" y1="68" x2="256" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="270" y1="68" x2="270" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="284" y1="68" x2="284" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="298" y1="68" x2="298" y2="78" stroke="#fff1d6" stroke-width="1"/><line x1="312" y1="68" x2="312" y2="78" stroke="#fff1d6" stroke-width="1"/></g><g class="vs vs5" style="--T:8s;--d:3.2s"><rect class="a" x="10" y="94" width="320" height="26" rx="8"/><text class="ta" x="22" y="111" text-anchor="start">3  Reuse in shared</text><rect class="a" style="stroke:#f0a020" x="214" y="102" width="44" height="10" rx="2"/><line x1="264" y1="107" x2="282" y2="107" stroke="#f0a020" stroke-width="1.6" marker-end="url(#ah2)" opacity="1"/><rect class="a" style="stroke:#f0a020" x="288" y="102" width="22" height="10" rx="2"/></g><g class="vs vs5" style="--T:8s;--d:4.800000000000001s"><rect class="a" x="10" y="128" width="320" height="26" rx="8"/><text class="ta" x="22" y="145" text-anchor="start">4  No warp splits</text><rect class="a" style="stroke:#f0a020" x="214" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="228" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="242" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="256" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="270" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="284" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="298" y="133" width="10" height="10" rx="2"/><rect class="a" style="stroke:#f0a020" x="312" y="133" width="10" height="10" rx="2"/><line x1="214" y1="148" x2="322" y2="148" stroke="#f0a020" stroke-width="1.6" opacity="1"/></g><g class="vs vs5" style="--T:8s;--d:6.4s"><rect class="a" x="10" y="162" width="320" height="26" rx="8"/><text class="ta" x="22" y="179" text-anchor="start">5  Few copies</text><rect class="a" style="stroke:#f0a020" x="214" y="168" width="30" height="14" rx="2"/><line x1="250" y1="175" x2="272" y2="175" stroke="#f0a020" stroke-width="1.6" marker-end="url(#ah2)" opacity="1"/><rect class="a" style="stroke:#f0a020" x="278" y="168" width="30" height="14" rx="2"/><text class="ta" x="316" y="179" text-anchor="start">1x</text></g></svg>
<figcaption>Five habits that keep the GPU busy and its memory fast.</figcaption>
</figure>

- Launch enough threads to keep the GPU busy (many thousands).
- Coalesce global memory access.
- Reuse data through shared memory.
- Avoid divergence inside a warp.
- Minimize host-device copies, and keep data on the GPU between kernels.

## Practice

The hands-on version of this lesson is the **CUDA Kernel** exercise in this module. Try these first:

1. **Vector scaling:** write a kernel that multiplies every element by a constant.
2. **Dot product:** each block sums its part in shared memory, then combine the results. This is your first reduction.

## Summary

- The **host** (CPU) launches **kernels** on the **device** (GPU): allocate, copy in, launch, copy out, free.
- Threads form **blocks**, blocks form a **grid**, and each thread finds its element with `blockIdx * blockDim + threadIdx`.
- The hardware runs threads in **warps of 32**, so avoid divergence inside a warp.
- Registers are fastest, shared memory is the speed-up tool, global memory is big and slow.
- Launches are asynchronous, so **always check errors**.
- PyTorch runs this same flow for you through tuned kernels.

## Further Reading

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [PyTorch CUDA Extension](https://pytorch.org/tutorials/advanced/cpp_extension.html)

## Next Steps

Phase 3 assumes you can write a 1D kernel with the `if (i < n)` guard, and explain warps and the three memory types.

Next, **PyTorch GPU Acceleration**: using GPUs well in PyTorch, including mixed precision and memory optimization.
