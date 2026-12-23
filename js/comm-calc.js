// Sync vs compute calculator. A lesson places <div data-commcalc></div>; LessonUI.render() calls CommCalc.mountAll().
(function () {
    // Per GPU: BF16 peak FLOPS without sparsity, one-way link speeds in bytes/s, memory in GB (NVIDIA product pages)
    const GPUS = {
        a100: { name: 'A100', flops: 312e12, nvlink: 300e9, pcie: 32e9, mem: 80 },
        h100: { name: 'H100', flops: 989e12, nvlink: 450e9, pcie: 64e9, mem: 80 },
    };
    const LINKS = [['nvlink', 'NVLink'], ['pcie', 'PCIe'], ['ib', '400 Gb/s network'], ['eth', '100 Gb/s network']];
    const NET = { ib: 50e9, eth: 12.5e9 };
    const USE = 0.4;      // shortcut: assumes 40% of peak FLOPS, make it an input if people bring measured numbers
    const TARGET = 0.1;   // sync under 10% of compute counts as comfortable
    const POW2 = (lo, hi) => { const a = []; for (let x = lo; x <= hi; x *= 2) a.push(x); return a; };
    const SLIDE = { tokens: POW2(512, 131072), gpus: POW2(2, 1024), accum: POW2(1, 64) };

    const sig = x => x >= 100 ? Math.round(x).toLocaleString() : String(+x.toPrecision(2));
    const time = s => s >= 1 ? sig(s) + ' s' : sig(s * 1000) + ' ms';
    const pct = x => x < 0.01 ? '<1%' : Math.round(x * 100).toLocaleString() + '%';
    const size = b => sig(b / 1e9) + ' GB';

    function calc(v) {
        const g = GPUS[v.gpu], N = v.params * 1e9, speed = NET[v.link] || g[v.link];
        const bytes = N * v.bytes, sent = 2 * (v.gpus - 1) / v.gpus * bytes;
        const comm = sent / speed, compute = 6 * N * v.tokens * v.accum / (g.flops * USE);
        const ratio = comm / compute;
        return { g, speed, bytes, sent, comm, compute, ratio, eff: 1 / (1 + ratio), copy: 16 * v.params };
    }

    // One next step, most important first
    function tip(v, r) {
        if (r.copy > r.g.mem) return `A full copy with Adam needs about ${r.copy} GB (16 bytes per parameter) and this GPU has ${r.g.mem} GB. Shard the model first, for example with FSDP.`;
        if (v.link === 'nvlink' && v.gpus > 8) return 'NVLink usually joins the 8 GPUs inside one server. Across servers, pick a network link.';
        if (r.ratio <= TARGET) return '';
        const need = SLIDE.accum.find(a => a >= v.accum * r.ratio / TARGET);
        return need ? `Try: accumulate ${need} micro-batches with <code>no_sync()</code>. That brings sync under 10% of compute.`
            : 'Try: a faster link first. Accumulation alone would need more than 64 micro-batches.';
    }

    function mount(root) {
        const { seg, field } = window.MemCalc.ui;
        const slider = (k, label, val) => field(k, `${label} <output name="${k}Out"></output>`,
            `<input type="range" name="${k}" aria-label="${label}" min="0" max="${SLIDE[k].length - 1}" value="${SLIDE[k].indexOf(val)}" step="1">`);
        root.classList.add('memcalc');
        root.innerHTML = `<form class="mc-form" onsubmit="return false">
<div class="mc-row">
${field('params', 'Model size', seg('params', [['0.5', '0.5B'], ['1', '1B'], ['3', '3B'], ['8', '8B']], '1'))}
${field('gpu', 'GPU', seg('gpu', Object.entries(GPUS).map(([k, g]) => [k, g.name]), 'a100'))}
</div>
${field('link', 'Slowest link', seg('link', LINKS, 'nvlink'))}
${field('bytes', 'Gradients', seg('bytes', [['4', 'FP32'], ['2', 'BF16']], '4'))}
<div class="mc-row mc-sliders">
${slider('tokens', 'Tokens per GPU', 16384)}
${slider('gpus', 'GPUs', 8)}
${slider('accum', 'Accumulation', 1)}
</div>
</form>
<div class="mc-out">
  <div class="mc-head"><div><div class="mc-lab">Sync / compute</div><div class="mc-big"></div></div><div class="mc-status" aria-live="polite"></div></div>
  <div class="mc-bar" aria-hidden="true"></div>
  <ul class="mc-legend"></ul>
  <p class="mc-tip"></p>
  <details class="mc-math"><summary>Show the math</summary><table class="mc-table"><tbody></tbody></table></details>
  <p class="mc-note">Data parallel, one sync per optimizer step, tokens counted per micro-batch. Assumes 40% of peak FLOPS, full link speed and no overlap. DDP sends during backward, so real runs often lose less.</p>
</div>`;
        const f = root.querySelector('form');
        f.addEventListener('input', () => update(root, f));
        update(root, f);
    }

    function update(root, f) {
        const e = f.elements, pick = k => SLIDE[k][+e[k].value];
        const v = { params: +e.params.value, gpu: e.gpu.value, link: e.link.value, bytes: +e.bytes.value, tokens: pick('tokens'), gpus: pick('gpus'), accum: pick('accum') };
        e.tokensOut.value = v.tokens >= 1024 ? v.tokens / 1024 + 'K' : v.tokens;
        e.gpusOut.value = v.gpus.toLocaleString(); e.accumOut.value = v.accum + 'x';
        const r = calc(v), step = r.comm + r.compute, $ = s => root.querySelector(s);
        const rows = [['a', 'Compute', r.compute], ['w', 'Sync', r.comm]];
        $('.mc-big').innerHTML = `${pct(r.ratio)} <span>${time(step)} per step</span>`;
        $('.mc-status').className = 'mc-status ' + (r.ratio <= TARGET ? 'ok' : 'over');
        $('.mc-status').textContent = `${pct(r.eff)} efficient · ${sig(r.eff * v.gpus)}x on ${v.gpus.toLocaleString()} GPUs`;
        $('.mc-bar').innerHTML = rows.map(([c, , t]) => `<span class="mc-s mc-${c}" style="width:${t / step * 100}%"></span>`).join('');
        $('.mc-legend').innerHTML = rows.map(([c, n, t]) => `<li><span class="mc-sw mc-${c}"></span><span class="mc-n">${n}</span><b>${time(t)}</b><em>${pct(t / step)}</em></li>`).join('');
        $('.mc-tip').innerHTML = tip(v, r);
        $('.mc-table tbody').innerHTML = [
            ['Gradients', `${v.params}B x ${v.bytes} bytes`, size(r.bytes)],
            ['Each GPU sends', `2 x ${v.gpus - 1}/${v.gpus} x ${size(r.bytes)}`, size(r.sent)],
            ['Sync', `${size(r.sent)} / ${r.speed / 1e9} GB/s one way`, time(r.comm)],
            ['Compute', `6 x ${v.params}B x ${v.tokens.toLocaleString()} tokens x ${v.accum} / (40% of ${r.g.flops / 1e12} TFLOPS)`, time(r.compute)],
            ['Efficiency', 'compute / (compute + sync)', pct(r.eff)],
        ].map(x => `<tr>${x.map(c => `<td>${c}</td>`).join('')}</tr>`).join('');
    }

    window.CommCalc = { calc, tip, mountAll: el => el.querySelectorAll('[data-commcalc]').forEach(mount) };
})();
