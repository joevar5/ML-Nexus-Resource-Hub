// Try it: ResNet-50 inference on a 16 GB T4-class GPU vs a CPU. Numbers are a simple model, close to real T4 figures.
const GPU_GB = 16;
const PER_IMG_MS = { cpu: 16, fp32: 1.2, fp16: 0.45 }; // compute per image
const OVERHEAD_MS = { cpu: 8, gpu: 3 };                 // launch + host->device copy per batch

function perf(s) {
    const key = s.device === 'cpu' ? 'cpu' : s.precision;
    const lat = OVERHEAD_MS[s.device] + s.batch * PER_IMG_MS[key];
    const bytes = s.precision === 'fp16' ? 0.5 : 1;
    const mem = s.device === 'cpu' ? 0 : 0.3 + 0.1 * bytes + s.batch * 0.1 * bytes; // CUDA context + weights + activations
    const oom = mem > GPU_GB;
    return { lat, mem, oom, thr: oom ? NaN : s.batch / lat * 1000, util: s.device === 'cpu' ? 0 : s.batch * PER_IMG_MS[key] / lat };
}

registerLab({
    title: 'Tune a GPU for real inference traffic',
    intro: 'A ResNet-50 image classifier is serving requests. Move it to a GPU, then use **batch size** and **precision** to get the most images per second without running out of GPU memory or breaking your latency target.',
    outro: 'Big batches keep the GPU busy, but every extra image adds activation memory and latency. FP16 halves memory and uses the GPU\'s fast tensor paths. Real serving picks **the largest batch that still meets the latency target**, which is what Parts 3 and 4 of this exercise measure.',
    state: { device: 'cpu', batch: 1, precision: 'fp32' },
    controls: [
        { id: 'device', label: 'Device', type: 'pick', options: [['cpu', 'CPU'], ['gpu', 'GPU (16 GB)']], code: s => `model = model.to("${s.device === 'gpu' ? 'cuda' : 'cpu'}")` },
        { id: 'batch', label: 'Batch size', type: 'range', values: [1, 2, 4, 8, 16, 32, 64, 128, 256], code: s => `x = torch.randn(${s.batch}, 3, 224, 224, device=device)` },
        { id: 'precision', label: 'Precision', type: 'pick', options: [['fp32', 'FP32'], ['fp16', 'FP16']], code: s => s.precision === 'fp16' ? 'model = model.half(); x = x.half()' : 'model = model.float()' },
    ],
    derive: perf,
    metrics: [
        { label: 'Images / s', value: (s, d) => d.oom ? 'OOM' : Math.round(d.thr).toLocaleString(), bad: (s, d) => d.oom, fill: (s, d) => d.oom ? 0 : d.thr / 2200 },
        { label: 'Batch latency', value: (s, d) => d.oom ? '—' : d.lat.toFixed(1) + ' ms', bad: (s, d) => !d.oom && d.lat > 50, fill: (s, d) => d.lat / 120 },
        { label: 'GPU memory', value: (s, d) => s.device === 'cpu' ? '—' : `${d.mem.toFixed(1)} / ${GPU_GB} GB`, bad: (s, d) => d.oom, fill: (s, d) => d.mem / GPU_GB },
        { label: 'GPU busy', value: (s, d) => s.device === 'cpu' || d.oom ? '—' : Math.round(d.util * 100) + '%', fill: (s, d) => d.oom ? 0 : d.util },
    ],
    views: [
        {
            kind: 'cells', title: 'GPU cores at work', count: 128,
            on: (s, d) => s.device === 'cpu' ? 0 : d.oom ? 1 : d.util,
            bad: (s, d) => d.oom,
            speed: (s, d) => d.oom ? 1 : Math.max(0.35, 1.6 - d.thr / 1500),
            caption: (s, d) => s.device === 'cpu' ? 'Idle: the model is still on the CPU.' : d.oom ? 'Crashed: CUDA out of memory.' : `${Math.round(d.util * 100)}% busy with math, the rest waits on launch + copy overhead.`,
        },
        {
            kind: 'bar', title: 'GPU memory (red line = 16 GB)', max: GPU_GB,
            parts: (s, d) => s.device === 'cpu' ? [] : [
                { label: 'CUDA context', value: 0.3, text: '0.3 GB', tone: 'a' },
                { label: 'weights', value: d.mem > 0 ? (s.precision === 'fp16' ? 0.05 : 0.1) : 0, text: s.precision === 'fp16' ? '50 MB' : '100 MB', tone: 'b' },
                { label: `activations × ${s.batch}`, value: Math.max(0, d.mem - 0.3 - (s.precision === 'fp16' ? 0.05 : 0.1)), text: (d.mem - 0.3 - (s.precision === 'fp16' ? 0.05 : 0.1)).toFixed(1) + ' GB', tone: 'c' },
            ],
            caption: (s, d) => s.device === 'cpu' ? 'Nothing on the GPU yet.' : d.oom ? `Needs ${d.mem.toFixed(1)} GB, the card has ${GPU_GB} GB: out of memory.` : `${d.mem.toFixed(1)} of ${GPU_GB} GB used.`,
        },
        { kind: 'chart', title: 'Images / s at each batch size (✕ = out of memory)', x: 'batch', y: (s, d) => d.thr },
        { kind: 'chart', title: 'Batch latency, ms (line = 50 ms target)', x: 'batch', y: (s, d) => d.oom ? NaN : d.lat, limit: 50, limitLabel: '50 ms' },
        { kind: 'console', title: 'Your PyTorch code' },
    ],
    steps: [
        {
            title: 'Why a GPU', show: [],
            ask: 'The model does about 41 images/s on the CPU. Why should a GPU be much faster for this?',
            choices: [
                { label: 'Its clock speed is higher', why: 'GPU clocks are usually lower than CPU clocks. The win is somewhere else.' },
                { label: 'It runs thousands of multiply-adds in parallel, and a neural net is mostly matrix multiplies', correct: true, why: 'Right. A CPU has a few strong cores; a GPU has thousands of simple ones built for exactly this math.' },
                { label: 'It has more memory than the CPU', why: 'Usually the opposite: this GPU has 16 GB, the server has far more RAM.' },
            ],
        },
        {
            title: 'Move to the GPU', show: ['device'],
            ask: 'Move the model to the GPU. How much faster is it at batch size 1?',
            goal: s => s.device === 'gpu',
            done: 'About 6x faster. But look at **GPU busy**: at batch 1 the GPU spends most of its time on launch and copy overhead, not math.',
        },
        {
            title: 'Fill the GPU', show: ['device', 'batch'],
            ask: 'Using only **batch size**, push past **700 images/s**.',
            hint: 'Overhead is paid once per batch, so a bigger batch spreads it over more images.',
            goal: (s, d) => s.device === 'gpu' && d.thr > 700,
            done: 'Watch the throughput chart flatten: past a point, the GPU is already busy and a bigger batch only adds latency.',
        },
        {
            title: 'Too far', show: ['device', 'batch'],
            ask: 'Keep going and set batch size to **256**.',
            goal: s => s.device === 'gpu' && s.batch === 256 && s.precision === 'fp32',
            done: '**CUDA out of memory.** Every image in the batch needs its own activations on the GPU: 256 of them do not fit in 16 GB.',
        },
        {
            title: 'Pick the fix', show: ['device', 'batch'],
            ask: 'You hit CUDA out of memory. Which fix actually works?',
            choices: [
                { label: 'Call torch.cuda.empty_cache() before the batch', why: 'It only hands back memory PyTorch cached but no longer uses. The batch\'s activations are live, so they still do not fit.' },
                { label: 'Use a smaller batch, or lower precision so each value takes less memory', correct: true, why: 'Right. Memory is roughly context + weights + batch x activations; shrink the batch term or the bytes per value.' },
                { label: 'Restart the Python process', why: 'A fresh process starts at the same budget and runs out at the same batch size.' },
            ],
        },
        {
            title: 'Half precision', show: ['device', 'batch', 'precision'],
            ask: 'Switch to **FP16** and find a setting with **at least 1,500 images/s** and **batch latency under 50 ms**.',
            hint: 'FP16 halves memory and runs about 2.5x faster per image here. Try batch 16 to 64.',
            goal: (s, d) => s.device === 'gpu' && s.precision === 'fp16' && !d.oom && d.thr >= 1500 && d.lat < 50,
            done: 'Same GPU, more than double the throughput, and batch 256 now fits too.',
        },
        {
            title: 'Meet a latency target', show: ['device', 'batch', 'precision'],
            ask: 'Your API promises each batch returns within **15 ms**. Find the **highest throughput** that still meets it.',
            hint: 'Use the latency chart: find the biggest batch whose point is below 15 ms, in the fastest precision.',
            goal: (s, d) => s.device === 'gpu' && s.precision === 'fp16' && d.lat <= 15 && s.batch === 16,
            done: 'Batch 16 in FP16: about 1,570 images/s inside 15 ms. Batch 32 would be faster overall but breaks the promise. That trade-off is the core of inference tuning.',
        },
    ],
});
