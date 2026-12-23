// GPU memory calculator. A lesson places <div data-memcalc></div>; LessonUI.render() calls MemCalc.mountAll().
(function () {
    // Llama 3.x shapes: layers, hidden size, KV heads, head dim
    const MODELS = { 1: [16, 2048, 8, 64], 3: [28, 3072, 8, 128], 8: [32, 4096, 8, 128], 70: [80, 8192, 8, 128], 405: [126, 16384, 8, 128] };
    const TASKS = [['full', 'Full training'], ['lora', 'LoRA fine-tune'], ['infer', 'Inference']];
    const PREC = {
        full: [['mixed', 'Mixed BF16'], ['fp32', 'FP32']],
        lora: [['bf16', 'BF16 base'], ['int4', '4-bit (QLoRA)']],
        infer: [['bf16', 'BF16'], ['int8', 'INT8'], ['int4', 'INT4']],
    };
    const OPTS = [['adam', 'Adam'], ['adam8', '8-bit Adam'], ['sgdm', 'SGD + mom.'], ['sgd', 'SGD']];
    const GPUS = [['16', 'T4 / V100', 16], ['24', 'RTX 4090', 24], ['40', 'A100 40G', 40], ['80', 'A100 / H100', 80], ['141', 'H200', 141], ['192', 'B200', 192]];
    const WB = { fp32: 4, mixed: 2, bf16: 2, int8: 1, int4: 0.5 };
    const OPT = { adam: 8, adam8: 2, sgdm: 4, sgd: 0 };
    const POW2 = (lo, hi) => { const a = []; for (let x = lo; x <= hi; x *= 2) a.push(x); return a; };
    const SLIDE = { batch: POW2(1, 256), seq: POW2(512, 131072), gpus: POW2(1, 512) };
    const LORA = 0.005; // shortcut: assumes adapters are 0.5% of the model (rank ~16 on all linear layers)
    const NAMES = { w: 'Weights', g: 'Gradients', o: 'Optimizer state', a: 'Activations', k: 'KV cache', h: 'Allocator + CUDA' };

    const gb = x => { const g = x / 1e9; return (g < 10 ? g.toFixed(1) : Math.round(g).toLocaleString()) + ' GB'; };
    const short = n => n >= 1024 ? n / 1024 + 'K' : String(n);
    const seg = (name, list, val) => `<div class="mc-seg" role="radiogroup">${list.map(([v, t]) =>
        `<label><input type="radio" name="${name}" value="${v}"${v === val ? ' checked' : ''}><span>${t}</span></label>`).join('')}</div>`;
    const field = (k, label, inner) => `<div class="mc-field" data-k="${k}"><div class="mc-lab">${label}</div>${inner}</div>`;
    const slider = (k, label, idx) => field(k, `${label} <output name="${k}Out"></output>`,
        `<input type="range" name="${k}" min="0" max="${SLIDE[k].length - 1}" value="${idx}" step="1">`);

    function mount(root) {
        root.classList.add('memcalc');
        root.innerHTML = `<form class="mc-form" onsubmit="return false">
${field('mode', 'Task', seg('mode', TASKS, 'full'))}
${field('model', 'Model size', seg('model', Object.keys(MODELS).map(k => [k, k + 'B']), '8'))}
<div class="mc-row">
${field('prec', 'Precision', `<div class="mc-prec">${seg('prec', PREC.full, 'fp32')}</div>`)}
${field('opt', 'Optimizer', seg('opt', OPTS, 'adam'))}
</div>
<div class="mc-row mc-sliders">
${slider('batch', 'Batch per GPU', 0)}
${slider('seq', 'Sequence length', 2)}
${slider('gpus', 'GPUs', 0)}
</div>
<div class="mc-row">
${field('gpu', 'GPU', `<select name="gpu">${GPUS.map(([v, t, g]) => `<option value="${v}"${v === '80' ? ' selected' : ''}>${t} · ${g} GB</option>`).join('')}</select>`)}
${field('ckpt', 'Gradient checkpointing', `<label class="mc-switch"><input type="checkbox" name="ckpt"><span></span>Recompute activations</label>`)}
</div>
</form>
<div class="mc-out">
  <div class="mc-head"><div><div class="mc-lab">Per GPU</div><div class="mc-big"></div></div><div class="mc-status" aria-live="polite"></div></div>
  <div class="mc-bar" aria-hidden="true"></div>
  <div class="mc-scale" aria-hidden="true"></div>
  <ul class="mc-legend"></ul>
  <p class="mc-tip"></p>
  <details class="mc-math"><summary>Show the math</summary><table class="mc-table"><tbody></tbody></table></details>
  <p class="mc-note">Estimate for Llama 3-shaped models. Activations assume FlashAttention; real use varies by framework.</p>
</div>`;
        const f = root.querySelector('form');
        f.addEventListener('change', e => {
            if (e.target.name === 'mode') { const m = f.elements.mode.value; f.querySelector('.mc-prec').innerHTML = seg('prec', PREC[m], PREC[m][0][0]); }
            update(root, f);
        });
        f.addEventListener('input', () => update(root, f));
        update(root, f);
    }

    function calc(v) {
        const [L, h, kvh, hd] = MODELS[v.model], N = v.model * 1e9, B = v.model + 'B', p = v.prec, G = v.gpus;
        const rows = []; // [key, math, bytes per GPU, shards over GPUs]
        const kvTok = 2 * L * kvh * hd * 2;
        if (v.mode === 'infer') {
            rows.push(['w', `${B} x ${WB[p]} bytes${G > 1 ? ` / ${G} GPUs` : ''}`, N * WB[p] / G, 1]);
            rows.push(['k', `2 x ${L} layers x ${kvh} heads x ${hd} x 2 bytes = ${kvTok / 1024} KB per token, x ${v.seq.toLocaleString()} tokens x ${v.batch} requests`, kvTok * v.seq * v.batch / G, 1]);
        } else {
            const ob = OPT[v.opt], div = G > 1 ? ` / ${G} GPUs` : '';
            if (v.mode === 'full') {
                const master = p === 'mixed' ? 4 : 0; // mixed precision keeps an FP32 copy of the weights
                rows.push(['w', `${B} x ${WB[p]} bytes${div}`, N * WB[p] / G, 1]);
                rows.push(['g', `${B} x ${WB[p]} bytes${div}`, N * WB[p] / G, 1]);
                rows.push(['o', `${B} x ${master ? `(${ob} + 4 FP32 master)` : ob} bytes${div}`, N * (ob + master) / G, 1]);
            } else {
                rows.push(['w', `${B} x ${WB[p]} bytes, frozen${div}`, N * WB[p] / G, 1]);
                rows.push(['g', `adapters (0.5% of ${B}) x 4 bytes${div}`, N * LORA * 4 / G, 1]);
                rows.push(['o', `adapters (0.5% of ${B}) x ${ob} bytes${div}`, N * LORA * ob / G, 1]);
            }
            const ab = p === 'fp32' ? 2 : 1, tok = v.seq * v.batch * h * ab; // per layer: 34 x tokens x hidden bytes (16-bit)
            const x2 = ab > 1 ? ' x 2 (FP32)' : '';
            rows.push(v.ckpt
                ? ['a', `(2 x ${L} layers + 34) x ${v.seq.toLocaleString()} x ${v.batch} x ${h}${x2}`, (2 * L + 34) * tok, 0]
                : ['a', `34 x ${L} layers x ${v.seq.toLocaleString()} x ${v.batch} x ${h}${x2}`, 34 * L * tok, 0]);
        }
        const sub = rows.reduce((s, r) => s + r[2], 0);
        rows.push(['h', '15% headroom', sub * 0.15, 0]);
        const total = sub * 1.15, mem = v.mem * 1e9;
        const shard = rows.filter(r => r[3]).reduce((s, r) => s + r[2], 0) * G, fixed = total - shard * 1.15 / G;
        const minG = mem > fixed ? Math.ceil(shard * 1.15 / (mem - fixed)) : 0;
        return { rows, total, mem, minG, kvTok };
    }

    // One concrete next step for an over-budget setup, biggest lever first.
    function tip(v, r) {
        if (r.total <= r.mem) return '';
        const big = r.rows.slice(0, -1).reduce((a, b) => (b[2] > a[2] ? b : a));
        const fix = {
            o: v.opt === 'adam' ? 'switch to 8-bit Adam, shard over more GPUs, or use LoRA' : 'shard over more GPUs or use LoRA',
            w: v.mode === 'infer' ? 'quantize to INT8/INT4 or split over more GPUs' : 'shard over more GPUs, or use QLoRA',
            g: 'shard over more GPUs or use LoRA',
            a: v.ckpt ? 'lower the batch or sequence length' : 'turn on gradient checkpointing or lower the batch',
            k: 'serve fewer concurrent requests, shorten the context, or use an FP8 KV cache',
        }[big[0]];
        return `Biggest piece: <b>${NAMES[big[0]]}</b> (${gb(big[2])}). Try: ${fix}.`;
    }

    function update(root, f) {
        const e = f.elements, pick = k => SLIDE[k][+e[k].value];
        const v = {
            model: +e.model.value, mode: e.mode.value, prec: e.prec.value, opt: e.opt.value, ckpt: e.ckpt.checked,
            mem: +e.gpu.value, batch: pick('batch'), seq: pick('seq'), gpus: pick('gpus'),
        };
        const infer = v.mode === 'infer';
        f.querySelector('[data-k=opt]').hidden = infer;
        f.querySelector('[data-k=ckpt]').hidden = infer;
        f.querySelector('[data-k=batch] .mc-lab').firstChild.textContent = infer ? 'Concurrent requests ' : 'Batch per GPU ';
        e.batchOut.value = v.batch; e.seqOut.value = short(v.seq); e.gpusOut.value = v.gpus;

        const r = calc(v), { rows, total, mem, minG } = r, scale = Math.max(total, mem) * 1.04;
        const fits = total <= mem;
        root.querySelector('.mc-big').innerHTML = `${gb(total)} <span>/ ${v.mem} GB</span>`;
        const st = root.querySelector('.mc-status');
        st.className = 'mc-status ' + (fits ? 'ok' : 'over');
        st.textContent = fits
            ? `Fits · ${Math.round(total / mem * 100)}% used`
            : `Over by ${gb(total - mem)}` + (minG > v.gpus ? ` · needs ${minG.toLocaleString()}+ GPUs` : minG ? '' : ' · too big at this batch');
        root.querySelector('.mc-bar').innerHTML = rows.map(x => `<span class="mc-s mc-${x[0]}" style="width:${x[2] / scale * 100}%"></span>`).join('')
            + `<i class="mc-limit" style="left:${mem / scale * 100}%"></i>`;
        root.querySelector('.mc-scale').innerHTML = `<span style="left:${mem / scale * 100}%">${v.mem} GB limit</span>`;
        root.querySelector('.mc-legend').innerHTML = rows.map(x => `<li><span class="mc-sw mc-${x[0]}"></span><span class="mc-n">${NAMES[x[0]]}</span><b>${gb(x[2])}</b><em>${Math.round(x[2] / total * 100)}%</em></li>`).join('');
        root.querySelector('.mc-tip').innerHTML = tip(v, r);
        root.querySelector('.mc-table tbody').innerHTML = rows.map(x => `<tr><td>${NAMES[x[0]]}</td><td>${x[1]}</td><td>${gb(x[2])}</td></tr>`).join('');
    }

    window.MemCalc = { calc, ui: { seg, field }, mountAll: el => el.querySelectorAll('[data-memcalc]').forEach(mount) };
})();
