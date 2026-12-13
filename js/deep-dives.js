// Deep Dives (#deep-dives): a "stack map" of layers, and a code-trace page per topic (#deep-dives/<id>).
// Data: LAYERS below (topics with `id` open animations/deep-dives/<id>.trace.json; `core` opens the older
// Learn the core panel). Trace schema: animations/deep-dives/TRACE.md. Progress: localStorage['dd-trace'].
// The Tailwind CDN rescans the page on DOM changes, so this re-renders only on clicks and slider input.
(function () {
    const LAYERS = [
        { title: 'Inference engines', blurb: 'One server turning requests into tokens: schedulers, KV-cache managers and the forward pass.', color: '#ffb224', icon: 'memory',
          topics: [{ id: 'vllm-v1-engine', title: 'vLLM V1 engine', sub: 'token budget · KV blocks' }, { id: 'sglang-radix', title: 'SGLang', sub: 'RadixAttention · overlap scheduler' }, { id: 'eagle-spec-decoding', title: 'Speculative decoding in vLLM', sub: 'EAGLE drafts · rejection sampler' }] },
        { title: 'KV cache and cluster serving', blurb: 'Routing, moving and storing KV cache across many engines.', color: '#c4b5fd', icon: 'hub',
          topics: [{ id: 'nvidia-dynamo', title: 'NVIDIA Dynamo', sub: 'KV-aware routing · disaggregation' }, { id: 'lmcache-tiers', title: 'LMCache', sub: 'GPU → CPU → disk KV tiers' }, { id: 'llm-d-gateway', title: 'llm-d inference gateway', sub: 'model-aware load balancing' }] },
        { title: 'Kernels and compilers', blurb: 'The code that actually runs on the GPU, and the tools that write it.', color: '#f9a8d4', icon: 'bolt',
          topics: [{ id: 'torch-compile', title: 'torch.compile', sub: 'Dynamo → Inductor → Triton' }, { id: 'triton-matmul', title: 'Triton', sub: 'tiling one matmul' }, { id: 'flashinfer', title: 'FlashInfer', sub: 'attention kernels for serving' }] },
        { title: 'Training runtime', blurb: 'Many GPUs acting as one: sharding, collectives, experts and checkpoints.', color: '#a5b4fc', icon: 'device_hub',
          topics: [{ id: 'fsdp2', title: 'FSDP2 and DTensor', sub: 'per-parameter sharding' }, { id: 'nccl-allreduce', title: 'NCCL all-reduce', sub: 'ring vs tree' }, { id: 'deepep-moe', title: 'DeepEP', sub: 'MoE dispatch and combine' }, { id: 'async-checkpoint', title: 'Async distributed checkpoints', sub: 'save without stalling' }] },
        { title: 'Data and messaging', blurb: 'The storage and streaming systems ML platforms sit on, and what changed inside them.', color: '#7dd3fc', icon: 'database',
          topics: [{ core: 'deep-dives/kafka-4-share-groups', title: 'Kafka 4.0 share groups', sub: 'queues on Kafka' }, { core: 'deep-dives/redis-8-io-threads', title: 'Redis 8 I/O threads', sub: 'more cores, one main thread' }, { core: 'deep-dives/postgres-18-async-io', title: 'Postgres 18 async I/O', sub: 'io_uring and workers' }, { core: 'deep-dives/turbopuffer-ann-v3', title: 'turbopuffer ANN v3', sub: '100B vectors on object storage' }] },
        { title: 'Scheduling and RPC', blurb: 'How work gets placed on machines, and how services talk once it is there.', color: '#fdba74', icon: 'swap_calls',
          topics: [{ core: 'deep-dives/kubernetes-dra', title: 'Kubernetes DRA', sub: 'claims, classes, slices' }, { core: 'deep-dives/databricks-grpc-load-balancing', title: 'gRPC load balancing', sub: 'client-side over xDS' }] },
        { title: 'Core system design concepts', blurb: 'The ideas behind every design, each traced through a real system that uses it.', color: '#94a3b8', icon: 'school',
          topics: [{ id: 'raft-etcd', title: 'Raft inside etcd', sub: 'consensus' }, { id: 'quorum-replication', title: 'Quorums, R + W > N', sub: 'leaderless replication' }, { id: 'lsm-vs-btree', title: 'LSM tree vs B-tree', sub: 'storage engines' }, { id: 'isolation-levels', title: 'Isolation levels', sub: 'what each one allows' }, { id: 'caching-patterns', title: 'Caching patterns', sub: 'thundering herd' }, { id: 'sharding-rebalancing', title: 'Sharding and rebalancing', sub: 'moving data live' }, { id: 'idempotency-outbox', title: 'Idempotency and the outbox', sub: 'exactly-once effects' }, { id: 'sagas-vs-2pc', title: 'Sagas vs two-phase commit', sub: 'transactions across services' }, { id: 'backpressure', title: 'Backpressure and load shedding', sub: 'surviving overload' }] }
    ];
    // Pure helpers, checked by scripts/check-animations.js.
    const logic = {
        // Nodes shown at a zoom level: their own level or below, plus anything the stop lights up.
        visible: (nodes, zoom, on = []) => Object.keys(nodes).filter(id => (nodes[id].z || 0) <= zoom || on.includes(id)),
        // Progress per trace: { "<stop index>": picked option, _n: number of stops }. Done = every checkpoint answered.
        done: (p = {}) => !!p._n && Object.keys(p).filter(k => k !== '_n').length >= p._n
    };
    if (typeof module !== 'undefined') { module.exports = { LAYERS, logic }; return; }

    const DIR = 'animations/deep-dives/', KEY = 'dd-trace';
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const fmt = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
    const ico = n => `<span class="ms" aria-hidden="true">${n}</span>`;
    const pad = n => String(n).padStart(2, '0');
    const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; } };
    const save = v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch (e) { /* private mode: progress isn't kept */ } };
    const cache = {};
    const getTrace = id => cache[id] ||= fetch(`${DIR}${id}.trace.json?v=${window.DD_VERSION || 1}`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });

    // Tiny syntax colouring: comments, strings, keywords, calls, numbers. Works line by line on raw text.
    const KW = new Set('def class return if elif else for while in not and or is async await yield import from with as try except raise None True False lambda pass break continue func go struct const let var fn pub impl match type interface new self this void int auto template typename switch case default static public private package range defer select chan nil true false'.split(' '));
    function hl(line) {
        return line.replace(/(#.*|\/\/.*)|("[^"]*"|'[^']*')|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)(?=\s*\()|([A-Za-z_]\w*)|([\s\S])/g, (m, c, s, n, f, w, o) =>
            c ? `<span class="c">${esc(c)}</span>` : s ? `<span class="s">${esc(s)}</span>` : n ? `<span class="n">${n}</span>` :
            f ? (KW.has(f) ? `<span class="k">${f}</span>` : `<span class="f">${f}</span>`) : w ? (KW.has(w) ? `<span class="k">${w}</span>` : w) : esc(o));
    }

    // ── Stack map ──
    function map(view) {
        const prog = load();
        let traces = 0, cores = 0;
        LAYERS.forEach(l => l.topics.forEach(t => t.id ? traces++ : cores++));
        view.innerHTML = `<div class="dd"><div class="dd-wrap">
            <header class="dd-hero"><h1>Deep Dives</h1>
            <p>How ML infrastructure works inside, read from the code. Open a system and follow one request, one batch or one write through its real call path, a function at a time.</p>
            <div class="dd-stats"><span><b>${traces}</b> code traces</span><span><b>${cores}</b> walkthroughs</span><span><b>${LAYERS.length}</b> layers</span></div></header>
            <div class="dd-stack">${LAYERS.map((l, i) => `
                <section class="ct-section dd-layer" style="--c:${l.color}">
                    <div class="dd-lh"><div class="dd-n">Layer ${pad(i + 1)}</div><h2 class="ct-title">${esc(l.title)}</h2><p>${esc(l.blurb)}</p></div>
                    <div class="dd-topics">${l.topics.map(t => {
                        const done = t.id && logic.done(prog[t.id]);
                        const attr = t.id ? `href="#deep-dives/${t.id}"` : `href="#deep-dives" data-core="${esc(t.core)}"`;
                        return `<a class="dd-topic" ${attr}>${ico(l.icon)}<span><b>${esc(t.title)}</b><small>${esc(t.sub)}</small></span><span class="dd-tag${done ? ' is-done' : ''}">${done ? 'DONE' : t.id ? 'TRACE' : 'PANEL'}</span></a>`;
                    }).join('')}</div>
                </section>`).join('')}
            </div></div></div>`;
        view.querySelectorAll('[data-core]').forEach(a => a.addEventListener('click', e => e.preventDefault()));
    }

    // ── Trace page ──
    async function trace(view, id) {
        let T;
        try { T = await getTrace(id); } catch (e) { view.innerHTML = `<div class="dd"><div class="dd-wrap"><p class="dd-note">This deep dive did not load. <a href="#deep-dives">Back to the map</a></p></div></div>`; return; }
        const layerIx = LAYERS.findIndex(l => l.topics.some(t => t.id === id)), layer = LAYERS[layerIx];
        const st = { cur: 0, zoom: T.stops[0].zoom ?? 1, end: false };
        const prog = load(); prog[id] ||= {}; prog[id]._n = T.stops.length;
        const W = 140, H = 56;
        const center = n => [n.x + W / 2, n.y + H / 2];
        const zooms = T.zooms || ['System', 'Process', 'Function'];

        view.innerHTML = `<div class="dd"><div class="dd-wrap">
            <a class="dd-back" href="#deep-dives/${layerIx}">${ico('arrow_back')}All deep dives</a>
            <header class="dd-thead"><div><h1>${esc(T.title)}</h1><p>${fmt(T.hook)}</p></div>
                <div class="dd-meta"><span class="dd-pill acc" style="--c:${layer?.color}">Layer ${pad(layerIx + 1)} · ${esc(layer?.title)}</span><span class="dd-pill">${T.stops.length} stops · ~${T.minutes} min</span>
                ${(T.papers || []).map(p => `<a class="dd-pill" href="${esc(p.link)}" target="_blank" rel="noopener noreferrer">Read before: ${esc(p.title)} ↗</a>`).join('')}
                ${[T.source, ...(T.extra || [])].map(s => `<a class="dd-pill" href="${esc(s.link)}" target="_blank" rel="noopener noreferrer">${esc(s.label)} · ${esc(s.date)} ↗</a>`).join('')}</div></header>
            <div class="dd-zoom" role="group" aria-label="Diagram detail"><span>Zoom</span>${zooms.map((z, i) => `<button type="button" class="dd-zb" data-z="${i}">${esc(z)}</button>`).join('')}</div>
            <div class="dd-trace">
                <nav class="dd-card dd-rail" aria-label="Stops"><h3>Request trace</h3><ol></ol></nav>
                <div class="dd-card dd-stage"><svg viewBox="0 0 640 ${T.height || 500}" role="img" aria-label="System diagram"></svg><div class="dd-cap" aria-live="polite"></div></div>
                <div class="dd-card dd-code"></div>
            </div>
            ${T.instrument ? `<section class="dd-card dd-inst"><div class="dd-ctl"><h3>Instrument</h3><p>${fmt(T.instrument.intro)}</p><div class="dd-inputs"></div></div><div class="dd-viz"><pre class="dd-formula">${esc(T.instrument.formula)}</pre><div class="dd-bars"></div><p class="dd-legend">${fmt(T.instrument.legend || '')}</p></div><div class="dd-out"><div class="dd-verdict"></div><p class="dd-legend">${fmt(T.instrument.note || '')}</p></div></section>` : ''}
            <p class="dd-note">${fmt(T.note || 'Code excerpts are simplified from the real files for teaching; follow "Open the real file" for the source.')}</p>
        </div></div>`;
        const $ = s => view.querySelector(s);

        function drawStage() {
            const s = st.end ? { on: [], flow: [], cap: T.result?.cap || '' } : T.stops[st.cur];
            const vis = new Set(logic.visible(T.nodes, st.zoom, s.on));
            const flows = new Set((s.flow || []).map(f => f.join('>')));
            let g = '<defs><marker id="dd-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>';
            for (const b of T.boxes || []) if ((b.z || 0) <= st.zoom) g += `<rect class="dd-box" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="14"/><text class="dd-boxl" x="${b.x + 14}" y="${b.y + 20}">${esc(b.label)}</text>`;
            for (const [a, b] of T.edges) {
                if (!vis.has(a) || !vis.has(b)) continue;
                const on = flows.has(`${a}>${b}`), rev = flows.has(`${b}>${a}`);
                const [p, q] = rev ? [T.nodes[b], T.nodes[a]] : [T.nodes[a], T.nodes[b]];
                const [x1, y1] = center(p), [x2, y2] = center(q);
                // stop the line at the target box edge so the arrow head shows
                const dx = x2 - x1, dy = y2 - y1, t = Math.min(Math.abs(dx) > 1e-6 ? (W / 2 + 4) / Math.abs(dx) : 9, Math.abs(dy) > 1e-6 ? (H / 2 + 4) / Math.abs(dy) : 9);
                g += `<path class="dd-edge${on || rev ? ' on' : ''}" d="M${x1} ${y1}L${x2 - dx * t} ${y2 - dy * t}"${on || rev ? ' marker-end="url(#dd-ar)"' : ''}/>`;
            }
            for (const nid of Object.keys(T.nodes)) {
                if (!vis.has(nid)) continue;
                const n = T.nodes[nid], on = s.on.includes(nid);
                g += `<g class="dd-node${on ? ' on' : st.end ? '' : ' dim'}"><rect x="${n.x}" y="${n.y}" width="${W}" height="${H}" rx="10"/><text x="${n.x + 12}" y="${n.y + 24}">${esc(n.label)}</text><text class="s" x="${n.x + 12}" y="${n.y + 42}">${esc(n.sub || '')}</text></g>`;
            }
            $('svg').innerHTML = g;
            $('.dd-cap').innerHTML = fmt(s.cap);
            view.querySelectorAll('.dd-zb').forEach(b => { b.classList.toggle('on', +b.dataset.z === st.zoom); b.setAttribute('aria-pressed', +b.dataset.z === st.zoom); });
        }
        function drawRail() {
            const p = prog[id];
            $('.dd-rail ol').innerHTML = T.stops.map((x, i) => `<li><button type="button" class="dd-step${!st.end && i === st.cur ? ' on' : ''}${p[i] != null ? ' done' : ''}" data-i="${i}"><span class="dd-dot">${p[i] != null ? '✓' : i + 1}</span><span><b>${esc(x.title)}</b><small>${esc(x.file)}</small></span></button></li>`).join('') +
                `<li><button type="button" class="dd-step${st.end ? ' on' : ''}" data-i="end"><span class="dd-dot">${ico('flag')}</span><span><b>What to remember</b><small>takeaways · in production</small></span></button></li>`;
        }
        function drawCode() {
            if (st.end) {
                const r = T.result;
                $('.dd-code').innerHTML = `<h3>What to remember</h3><ul class="dd-list">${r.takeaways.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>
                    <h3>In production</h3><ul class="dd-list">${r.production.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>
                    ${r.avoid ? `<h3>When not to</h3><ul class="dd-list">${r.avoid.map(t => `<li>${fmt(t)}</li>`).join('')}</ul>` : ''}
                    <div class="dd-nav"><button type="button" class="dd-btn ghost" data-go="prev">← Last stop</button><a class="dd-btn" href="#deep-dives/${layerIx}">Back to the map</a></div>`;
                return;
            }
            const s = T.stops[st.cur], picked = prog[id][st.cur];
            const repo = s.repo || T.repo, url = repo && `https://github.com/${repo}/blob/${s.ref || T.ref || 'main'}/${s.file}`; // a stop may quote a second repo
            $('.dd-code').innerHTML = `<h3>The code</h3>
                <div class="dd-file">${ico('description')}<span>${esc(s.repo ? s.repo + ' · ' : '')}${esc(s.file)}</span>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">Open the real file ↗</a>` : ''}</div>
                <pre class="dd-pre">${s.code.split('\n').map((l, i) => `<span class="ln${(s.hl || []).includes(i + 1) ? ' hl' : ''}"><i>${i + 1}</i>${hl(l)}</span>`).join('')}</pre>
                <div class="dd-why">${fmt(s.why)}</div>
                <div class="dd-check"><p><b>Checkpoint.</b> ${fmt(s.check.q)}</p>${s.check.options.map((o, i) => `<button type="button" class="dd-opt${picked == null ? '' : i === s.check.answer ? ' right' : i === picked ? ' wrong' : ''}" data-o="${i}"${picked != null ? ' disabled' : ''}>${fmt(o)}</button>`).join('')}
                <p class="dd-cwhy"${picked == null ? ' hidden' : ''}>${picked === s.check.answer ? '<b>Right.</b> ' : '<b>Not quite.</b> '}${fmt(s.check.why)}</p></div>
                <div class="dd-nav"><button type="button" class="dd-btn ghost" data-go="prev"${st.cur ? '' : ' disabled'}>← Prev stop</button><button type="button" class="dd-btn" data-go="next">${st.cur === T.stops.length - 1 ? 'Finish →' : 'Next stop →'}</button></div>`;
        }
        const draw = () => { drawStage(); drawRail(); drawCode(); };
        const go = i => { if (i === 'end') { st.end = true; st.zoom = 0; } else { st.end = false; st.cur = i; st.zoom = T.stops[i].zoom ?? st.zoom; } draw(); };

        view.querySelector('.dd-trace').addEventListener('click', e => {
            const step = e.target.closest('.dd-step'), nav = e.target.closest('[data-go]'), opt = e.target.closest('.dd-opt');
            if (step) go(step.dataset.i === 'end' ? 'end' : +step.dataset.i);
            else if (nav?.dataset.go === 'prev') go(st.end ? T.stops.length - 1 : Math.max(0, st.cur - 1));
            else if (nav?.dataset.go === 'next') go(st.cur === T.stops.length - 1 ? 'end' : st.cur + 1);
            else if (opt && prog[id][st.cur] == null) { prog[id][st.cur] = +opt.dataset.o; save(prog); drawRail(); drawCode(); }
        });
        view.querySelectorAll('.dd-zb').forEach(b => b.addEventListener('click', () => { st.zoom = +b.dataset.z; drawStage(); }));
        draw();
        if (T.instrument) instrument($('.dd-inst'), T.instrument);
    }

    // ── Instrument: the same inputs/values/bars/verdict formulas as a Learn the core "Do the math" tab ──
    const num = v => !isFinite(v) ? '—' : Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) < 0.1 ? v.toPrecision(2) : Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
    function instrument(box, m) {
        const ids = m.inputs.map(x => x.id), vn = Object.keys(m.values || {}), names = [...ids, ...vn];
        const fn = (ns, e) => new Function(...ns, `return (${e});`); // formulas come from our own same-origin JSON files
        const vf = vn.map((k, i) => fn([...ids, ...vn.slice(0, i)], m.values[k]));
        const bars = m.bars.map(b => fn(names, b.expr)), verd = (m.verdict || []).map(v => [fn(names, v.when), v.text]);
        box.querySelector('.dd-inputs').innerHTML = m.inputs.map(x => x.options
            ? `<label class="dd-in"><span>${esc(x.label)}</span><select data-id="${x.id}">${x.options.map((o, i) => `<option value="${i}"${i === x.value ? ' selected' : ''}>${esc(o)}</option>`).join('')}</select></label>`
            : `<label class="dd-in"><span>${esc(x.label)} <b data-v="${x.id}"></b></span><input type="range" data-id="${x.id}" min="${x.min}" max="${x.max}" step="${x.step}" value="${x.value}"></label>`).join('');
        const inputs = [...box.querySelectorAll('[data-id]')];
        const run = () => {
            const a = inputs.map(i => +i.value);
            vf.forEach(f => a.push(f(...a)));
            const scope = Object.fromEntries(names.map((k, i) => [k, a[i]]));
            const v = bars.map(f => f(...a)), max = Math.max(...v.map(x => isFinite(x) ? Math.abs(x) : 0), 1e-9);
            m.inputs.forEach((x, i) => { const el = box.querySelector(`[data-v="${x.id}"]`); if (el) el.textContent = `${num(a[i])} ${x.unit || ''}`; });
            box.querySelector('.dd-bars').innerHTML = m.bars.map((b, i) => `<div class="dd-bar"><span>${esc(b.label)}</span><div><i style="width:${Math.max(1, Math.abs(v[i]) / max * 100)}%"></i></div><b>${num(v[i])} ${esc(b.unit || '')}</b></div>`).join('');
            v.forEach((x, i) => scope['b' + i] = x);
            const hit = verd.find(([f]) => f(...a));
            box.querySelector('.dd-verdict').innerHTML = hit ? fmt(hit[1].replace(/\{(\w+)\}/g, (_, k) => num(scope[k]))) : '';
        };
        inputs.forEach(i => i.addEventListener('input', run));
        run();
    }

    async function show(view, section) {
        window.LessonUI?.stopScenes?.();
        const topic = LAYERS.flatMap(l => l.topics).find(t => t.id && t.id === section);
        if (topic) await trace(view, topic.id);
        else map(view);
    }
    window.DeepDives = { show, layers: LAYERS };
})();
