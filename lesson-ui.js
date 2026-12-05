// Lesson page UI: README front matter, hero card, meta row, prev/next, and the "Design it" game.
// app.js calls LessonUI.split() before markdown parsing and LessonUI.render() after the page is in the DOM.
(function () {
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

    // ---------- Front matter ----------
    // Minimal YAML: "key: value" and "key:" followed by "  - item" lists. Enough for lesson metadata.
    function parseYaml(src) {
        const out = {};
        let listKey = null;
        for (const raw of src.split('\n')) {
            const line = raw.replace(/\s+$/, '');
            if (!line.trim() || line.trim().startsWith('#')) continue;
            const item = line.match(/^\s+-\s+(.*)$/);
            if (item && listKey) { out[listKey].push(unquote(item[1])); continue; }
            const kv = line.match(/^([A-Za-z_][\w-]*):\s*(.*)$/);
            if (!kv) continue;
            if (kv[2] === '') { listKey = kv[1]; out[listKey] = []; }
            else { listKey = null; out[kv[1]] = unquote(kv[2]); }
        }
        return out;
    }
    const unquote = v => v.replace(/^(['"])(.*)\1$/, '$2');

    function split(text) {
        const m = text.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
        if (!m) return { meta: {}, body: text };
        return { meta: parseYaml(m[1]), body: text.slice(m[0].length) };
    }

    // ---------- Hero art: small reusable line-art motifs ----------
    const ART = {
        scatter() {
            let dots = '';
            for (let i = 0; i < 34; i++) {
                const x = 40 + (i * 53) % 300, y = 30 + (i * 37) % 150;
                const above = y < 170 - x * 0.42;
                dots += `<circle cx="${x}" cy="${y}" r="7" class="${above ? 'a-hi' : 'a-lo'}" style="animation-delay:${i * 25}ms"/>`;
            }
            return `<line x1="20" y1="190" x2="360" y2="40" class="a-line"/>${dots}`;
        },
        bars() {
            const h = [70, 105, 140, 120, 95];
            return h.map((v, i) => `<rect x="${50 + i * 62}" y="${185 - v}" width="44" height="${v}" rx="2" class="${i === 2 ? 'a-hi-box' : 'a-box'}" style="animation-delay:${i * 80}ms"/>`).join('')
                + `<polyline points="72,110 134,85 196,45 258,62 320,90" class="a-line"/><line x1="30" y1="186" x2="360" y2="186" class="a-axis"/>`;
        },
        pipeline() {
            const xs = [30, 120, 210, 300];
            return xs.map((x, i) => `<rect x="${x}" y="85" width="60" height="40" rx="4" class="${i === 2 ? 'a-hi-box' : 'a-box'}" style="animation-delay:${i * 90}ms"/>`).join('')
                + xs.slice(0, 3).map(x => `<line x1="${x + 60}" y1="105" x2="${x + 90}" y2="105" class="a-flow"/>`).join('');
        },
        network() {
            const n = [[190, 60], [90, 130], [290, 130], [140, 190], [240, 190], [190, 120]];
            const e = [[5, 0], [5, 1], [5, 2], [5, 3], [5, 4], [1, 3], [2, 4]];
            return e.map(([a, b]) => `<line x1="${n[a][0]}" y1="${n[a][1]}" x2="${n[b][0]}" y2="${n[b][1]}" class="a-line"/>`).join('')
                + n.map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="${i === 5 ? 16 : 11}" class="${i === 5 ? 'a-hi' : 'a-lo'}" style="animation-delay:${i * 70}ms"/>`).join('');
        }
    };

    function heroCard(meta) {
        if (!meta.hook) return '';
        let hook = esc(meta.hook);
        if (meta.highlight) hook = hook.replace(esc(meta.highlight), `<em>${esc(meta.highlight)}</em>`);
        const art = (ART[meta.art] || ART.scatter)();
        return `<figure class="lesson-hero">
            ${meta.eyebrow ? `<p class="lesson-hero-eyebrow">${esc(meta.eyebrow)}</p>` : ''}
            <p class="lesson-hero-hook">${hook}</p>
            <svg viewBox="0 0 380 220" class="lesson-hero-art" aria-hidden="true">${art}</svg>
        </figure>`;
    }

    function metaRow(meta, words) {
        const mins = meta.read || Math.max(3, Math.round(words / 220));
        const level = meta.level ? `<span class="pill pill-level pill-${esc(meta.level.toLowerCase())}">${esc(meta.level)}</span>` : '';
        return `<div class="lesson-meta"><span class="material-symbols-outlined">schedule</span>${esc(mins)} min read${level ? '<span class="dot">·</span>' + level : ''}</div>`;
    }

    function knowsBlock(meta) {
        if (!Array.isArray(meta.knows) || !meta.knows.length) return '';
        return `<p class="lesson-knows"><strong>You already know:</strong> ${meta.knows.map(esc).join('; ')}.</p>`;
    }

    function prevNext(filePath) {
        if (typeof flattenedFiles === 'undefined') return '';
        const root = filePath.split('/')[0];
        const list = flattenedFiles.filter(f => f.path.startsWith(root + '/') && f.path.toLowerCase().endsWith('.md'));
        const i = list.findIndex(f => f.path === filePath);
        if (i < 0) return '';
        const link = (f, dir) => f ? `<a class="lesson-nav-${dir}" href="#${encodeURIComponent(f.path)}"><span>${dir === 'prev' ? 'Previous' : 'Next'} lesson</span>${esc(f.name)}</a>` : '<span></span>';
        return `<nav class="lesson-nav">${link(list[i - 1], 'prev')}${link(list[i + 1], 'next')}</nav>`;
    }

    // ---------- Render into the reader ----------
    function render(meta, filePath, body) {
        const content = document.getElementById('markdown-content');
        const h1 = content.querySelector('h1');
        const words = body.split(/\s+/).length;
        const head = document.createElement('div');
        head.className = 'lesson-head';
        head.innerHTML = metaRow(meta, words) + heroCard(meta) + knowsBlock(meta);
        if (h1) h1.after(head); else content.prepend(head);

        document.querySelector('.lesson-nav')?.remove();
        document.getElementById('reader-done-actions')?.insertAdjacentHTML('afterend', prevNext(filePath));

        const reader = document.getElementById('reader-view');
        const ANIM = 'animations/'; // all scene and game files live here, named after their lesson
        activePlayer?.destroy();
        if (meta.scenes) {
            const sp = document.createElement('div');
            sp.id = 'watch-it-slot';
            head.after(sp);
            mountScenes(sp, ANIM + meta.scenes);
        }
        document.getElementById('design-it-slot')?.remove();
        reader.classList.toggle('has-game', !!meta.game);
        if (meta.game) {
            const slot = document.createElement('div');
            slot.id = 'design-it-slot';
            const wide = window.matchMedia('(min-width: 1280px)').matches;
            if (wide) reader.querySelector('aside > div')?.prepend(slot); else head.after(slot);
            mountGame(slot, ANIM + meta.game);
        }
    }

    // ---------- Design it game ----------
    const ICONS = { posts: 'upload_file', features: 'join_inner', model: 'hub', detect: 'radar', enforce: 'gavel', demote: 'trending_down', humans: 'groups', retrain: 'autorenew', default: 'widgets' };

    async function mountGame(slot, url) {
        let g;
        try {
            const r = await fetch(url);
            if (!r.ok) throw new Error(r.status);
            g = await r.json();
        } catch (e) { slot.innerHTML = ''; console.warn('Design it: could not load', url, e); return; }
        const bestKey = 'designit-best:' + url;
        const s = { step: -1, lives: 3, pts: 0, built: new Set(g.start || []), t0: 0, answered: false, paused: false };

        slot.innerHTML = `<section class="dz" aria-label="Design it game">
            <header class="dz-top"><span class="dz-tag">Design it</span><span class="dz-status"></span></header>
            <div class="dz-metrics"></div>
            <div class="dz-board"><svg class="dz-wires"></svg><div class="dz-nodes"></div></div>
            <div class="dz-legend"><span><i class="ok"></i>request</span><span><i class="bad"></i>failed</span><span class="dz-parts"></span>
                <span class="dz-ctrls"><button type="button" data-act="restart" aria-label="Restart"><span class="material-symbols-outlined">restart_alt</span></button><button type="button" data-act="pause" aria-label="Pause animation"><span class="material-symbols-outlined">pause</span></button><button type="button" data-act="expand" aria-label="Expand"><span class="material-symbols-outlined">open_in_full</span></button></span></div>
            <div class="dz-progress">${g.steps.map(() => '<i></i>').join('')}</div>
            <div class="dz-body" aria-live="polite"></div>
        </section>`;
        const $ = sel => slot.querySelector(sel);
        const root = $('.dz');

        root.addEventListener('click', e => {
            const b = e.target.closest('[data-act]');
            if (!b) return;
            const act = b.dataset.act;
            if (act === 'restart') { Object.assign(s, { step: -1, lives: 3, pts: 0, built: new Set(g.start || []) }); intro(); }
            if (act === 'pause') { s.paused = !s.paused; root.classList.toggle('is-paused', s.paused); b.firstElementChild.textContent = s.paused ? 'play_arrow' : 'pause'; }
            if (act === 'expand') { root.classList.toggle('is-expanded'); document.body.classList.toggle('dz-lock', root.classList.contains('is-expanded')); requestAnimationFrame(drawWires); }
            if (act === 'start') { s.step = 0; play(); }
            if (act === 'next') { s.step++; s.step < g.steps.length ? play() : finish(true); }
        });

        function status() {
            const hearts = '♥'.repeat(s.lives) + '<span class="dz-lost">' + '♥'.repeat(3 - s.lives) + '</span>';
            $('.dz-status').innerHTML = s.step < 0 ? '' : `${Math.min(s.step + 1, g.steps.length)}/${g.steps.length} · ${hearts} · ${s.pts} pts`;
            $('.dz-parts').textContent = `${s.built.size}/${g.nodes.length} parts`;
            [...$('.dz-progress').children].forEach((el, i) => el.className = i < s.step ? 'done' : i === s.step ? 'now' : '');
        }

        function metrics(values = {}, bad = []) {
            $('.dz-metrics').innerHTML = g.metrics.map(m => `<div class="dz-metric${bad.includes(m.id) ? ' bad' : ''}"><span>${esc(m.label)}</span><b>${esc(values[m.id] ?? '—')}</b></div>`).join('');
        }

        function board(failing) {
            const cols = Math.max(...g.nodes.map(n => n.x)) + 1, rows = Math.max(...g.nodes.map(n => n.y)) + 1;
            $('.dz-nodes').style.setProperty('--cols', cols);
            $('.dz-nodes').style.setProperty('--rows', rows);
            const st = g.steps[s.step];
            $('.dz-nodes').innerHTML = g.nodes.filter(n => s.built.has(n.id) || n.id === failing).map((n, i) => {
                const fail = n.id === failing;
                const badge = st?.scale && g.start?.[0] === n.id ? `<em class="dz-badge">${esc(st.scale)}</em>` : '';
                return `<div class="dz-node${fail ? ' fail' : ''}${n.id === s.justBuilt ? ' pop' : ''}" data-id="${n.id}" style="grid-column:${n.x + 1};grid-row:${n.y + 1}">
                    ${fail ? `<em class="dz-flag">Failing · ${esc(st?.failing || '100%')}</em>` : badge}
                    <span class="material-symbols-outlined">${ICONS[n.icon || n.id] || ICONS.default}</span>
                    <span class="dz-label">${fail ? `<small>${esc(n.label)}</small>${esc(s.picked || 'Nothing yet')}` : esc(n.label)}</span>
                    <i class="dz-load" style="--load:${fail ? 100 : 35 + (i * 17) % 40}%"></i>
                </div>`;
            }).join('');
            s.justBuilt = null;
            requestAnimationFrame(drawWires);
        }

        function drawWires() {
            const svg = $('.dz-wires'), board = $('.dz-board').getBoundingClientRect();
            const pos = id => { const el = slot.querySelector(`.dz-node[data-id="${id}"]`); if (!el) return null; const r = el.getBoundingClientRect(); return { x: r.left - board.left + r.width / 2, y: r.top - board.top + r.height / 2 }; };
            svg.setAttribute('viewBox', `0 0 ${board.width} ${board.height}`);
            svg.innerHTML = (g.edges || []).map(([a, b], i) => {
                const p = pos(a), q = pos(b);
                if (!p || !q) return '';
                const bad = slot.querySelector(`.dz-node.fail[data-id="${b}"],.dz-node.fail[data-id="${a}"]`);
                const d = `M${p.x},${p.y} L${q.x},${q.y}`;
                return `<path d="${d}" class="${bad ? 'w-bad' : 'w-ok'}"/>` + (bad ? '' : `<circle r="3.5" class="w-dot"><animateMotion dur="${1.6 + (i % 3) * 0.4}s" repeatCount="indefinite" path="${d}"/></circle>`);
            }).join('');
        }

        function intro() {
            metrics(); board(null); status();
            const best = +localStorage.getItem(bestKey) || 0;
            $('.dz-body').innerHTML = `<h3 class="dz-title">${esc(g.title)}</h3><p class="dz-intro">${esc(g.intro)}</p>
                <p class="dz-rules">${g.steps.length} decisions · 3 lives · faster answers score more</p>
                <button type="button" class="dz-cta" data-act="start">Start building <span class="material-symbols-outlined">arrow_forward</span></button>
                <p class="dz-best">Your best: <b>${best}</b> pts</p>`;
        }

        function play() {
            const st = g.steps[s.step];
            s.answered = false; s.t0 = performance.now(); s.picked = null;
            metrics(st.metrics, st.bad || []); board(st.fails); status();
            const letters = 'ABCD';
            $('.dz-body').innerHTML = `<p class="dz-stepname">Step ${s.step + 1} of ${g.steps.length} · <b>${esc(st.title)}</b></p>
                ${st.alert ? `<div class="dz-alert"><b>Alert</b> ${esc(st.alert.name)}<span class="dz-patched" hidden></span></div>` : ''}
                <p class="dz-q">${esc(st.question)}</p>
                <div class="dz-choices">${st.choices.map((c, i) => `<button type="button" class="dz-choice" data-i="${i}"><b>${letters[i]}</b><span>${esc(c.label)}${c.sub ? `<small>${esc(c.sub)}</small>` : ''}</span></button><p class="dz-why" hidden></p>`).join('')}</div>`;
            $('.dz-choices').addEventListener('click', e => {
                const btn = e.target.closest('.dz-choice');
                if (!btn || s.answered || btn.disabled) return;
                const c = st.choices[+btn.dataset.i];
                const why = btn.nextElementSibling;
                why.hidden = false; why.textContent = c.why || '';
                btn.disabled = true;
                s.picked = c.label;
                const patched = $('.dz-patched');
                if (patched) { patched.hidden = false; patched.textContent = 'Patched with: ' + c.label; }
                if (!c.correct) board(st.fails); // failing box now shows the wrong pick
                if (c.correct) {
                    s.answered = true;
                    const secs = (performance.now() - s.t0) / 1000;
                    s.pts += 100 + Math.max(0, Math.round(50 - secs * 2));
                    btn.classList.add('right'); why.classList.add('right');
                    (st.adds || []).forEach(id => { s.built.add(id); s.justBuilt = id; });
                    metrics({ ...st.metrics, ...(st.after || {}) }, []);
                    board(null); status();
                    $('.dz-choices').insertAdjacentHTML('afterend', `<button type="button" class="dz-cta" data-act="next">${s.step + 1 < g.steps.length ? 'Next stage' : 'Finish'} <span class="material-symbols-outlined">arrow_forward</span></button>`);
                } else {
                    s.lives--; btn.classList.add('wrong'); why.classList.add('wrong');
                    root.classList.remove('shake'); void root.offsetWidth; root.classList.add('shake');
                    status();
                    if (s.lives <= 0) setTimeout(() => finish(false), 900);
                }
            });
        }

        function finish(won) {
            const best = Math.max(+localStorage.getItem(bestKey) || 0, s.pts);
            localStorage.setItem(bestKey, best);
            s.step = won ? g.steps.length : s.step;
            status(); board(null);
            $('.dz-body').innerHTML = `<h3 class="dz-title">${won ? 'System shipped.' : 'Out of lives.'}</h3>
                <p class="dz-intro">${won ? esc(g.outro || 'Every stage held. That is the design the lesson walks through.') : 'Each wrong answer showed what breaks. Read the lesson section, then try again.'}</p>
                <p class="dz-score"><b>${s.pts}</b> pts · best ${best}</p>
                <button type="button" class="dz-cta" data-act="restart">Play again <span class="material-symbols-outlined">restart_alt</span></button>`;
        }

        new ResizeObserver(drawWires).observe($('.dz-board'));
        intro();
    }

    // ---------- Watch it: animated scene player ----------
    // Data: a *.scenes.json next to the lesson (parts, links, counters, scenes). One player per page.
    let activePlayer = null;
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const S = 64, D = 56; // isometric block half-width and depth
    const dims = p => p.kind === 'tool' ? [S * .78, D * .62] : p.kind === 'chip' ? [S * .66, D * .34] : [S, D];

    // Isometric part: faces + surface detail (vents, status LEDs) + icon laid flat on the top face
    function shape(p) {
        const { x, y } = p;
        if (p.kind === 'person') {
            return `<ellipse cx="${x}" cy="${y + 30}" rx="30" ry="9" class="sp-shadow"/>
                <path d="M${x - 22},${y + 28} q0,-46 22,-46 q22,0 22,46 z" class="f-left"/>
                <circle cx="${x}" cy="${y - 36}" r="15" class="f-top"/>
                <path d="M${x - 15},${y - 40} q15,-16 30,0" class="f-hair"/>`;
        }
        if (p.kind === 'db') {
            const r = S * .78, h = D + 10;
            return `<ellipse cx="${x}" cy="${y + h + 6}" rx="${r * 1.15}" ry="${r * .42}" class="sp-shadow"/>
                <path d="M${x - r},${y} v${h} a${r},${r * .4} 0 0 0 ${r * 2},0 v-${h} z" class="f-right"/>
                <path d="M${x - r},${y + h * .5} a${r},${r * .4} 0 0 0 ${r * 2},0" class="f-band"/>
                <ellipse cx="${x}" cy="${y}" rx="${r}" ry="${r * .4}" class="f-top"/>
                ${p.icon ? `<text class="sp-glyph" transform="translate(${x},${y}) scale(1,.55)" dominant-baseline="central">${esc(p.icon)}</text>` : ''}`;
        }
        const [s, d] = dims(p), vents = p.kind === 'chip' ? '' : [0, 1, 2].map(k => {
            const o = d * .28 + k * d * .17;
            return `<line x1="${x - s + 9}" y1="${y + 4.5 + o}" x2="${x - s * .45}" y2="${y + s * .275 + o}" class="f-vent"/>`;
        }).join('');
        const leds = p.kind === 'chip' ? '' : [0, 1, 2].map(k => `<circle cx="${x + 9}" cy="${y + s / 2 - 4 + d * .3 + k * d * .17}" r="2.2" class="f-led${k === 0 ? ' on' : ''}"/>`).join('');
        return `<ellipse cx="${x}" cy="${y + d + s * .28}" rx="${s * 1.12}" ry="${s * .52}" class="sp-shadow"/>
            <polygon points="${x - s},${y} ${x},${y + s / 2} ${x},${y + s / 2 + d} ${x - s},${y + d}" class="f-left"/>
            <polygon points="${x},${y + s / 2} ${x + s},${y} ${x + s},${y + d} ${x},${y + s / 2 + d}" class="f-right"/>
            <polygon points="${x},${y - s / 2} ${x + s},${y} ${x},${y + s / 2} ${x - s},${y}" class="f-top"/>
            ${vents}${leds}
            ${p.icon ? `<text class="sp-glyph" transform="translate(${x},${y}) matrix(.86,.43,-.86,.43,0,0)" dominant-baseline="central" style="font-size:${s * .62}px">${esc(p.icon)}</text>` : ''}`;
    }
    const anchor = p => ({ x: p.x, y: p.kind === 'person' || p.kind === 'grid' ? p.y : p.y + dims(p)[1] * .55 + dims(p)[0] * .25 });
    const labelY = p => p.kind === 'person' ? p.y + 56 : p.kind === 'db' ? p.y + D + 48 : p.y + dims(p)[1] + dims(p)[0] * .5 + 26;

    // Grid of small isometric cells (GPU SMs, batch slots, KV-cache blocks).
    // pattern: one char per cell, row by row: "." off, "a".."f" lit in palette colour 1..6, "!" failing.
    const PALETTE = ['lime', 'violet', 'sky', 'peach', 'teal', 'slate'];
    function gridPattern(g, v) {
        const n = g.rows * g.cols;
        const s = typeof v === 'number' ? 'a'.repeat(Math.min(n, v)) : String(v ?? '').replace(/\s+/g, '');
        return s.padEnd(n, '.').slice(0, n);
    }
    function drawGrid(g, pat, before) {
        const c = g.cell || 14, h = c * .55, s = c * .86, pal = g.palette || [g.color || 'lime', ...PALETTE];
        const y0 = g.y - (g.rows + g.cols - 2) * c / 4;
        let cells = '', pops = 0;
        for (let r = 0; r < g.rows; r++) for (let k = 0; k < g.cols; k++) {
            const i = r * g.cols + k, ch = pat[i], x = g.x + (k - r) * c, y = y0 + (k + r) * c / 2;
            const lit = ch !== '.', col = ch === '!' ? 'warn' : lit ? 'c-' + (pal['abcdef'.indexOf(ch)] || 'slate') : 'g-off';
            const pop = lit && before && before[i] !== ch;
            cells += `<g class="sp-cell ${col}${lit ? ' g-lit' : ''}${pop ? ' g-pop' : ''}"${pop ? ` style="animation-delay:${Math.min(pops++, 24) * 30}ms"` : ''}>
                <polygon points="${x - s},${y} ${x},${y + s / 2} ${x},${y + s / 2 + h} ${x - s},${y + h}" class="f-left"/>
                <polygon points="${x},${y + s / 2} ${x + s},${y} ${x + s},${y + h} ${x},${y + s / 2 + h}" class="f-right"/>
                <polygon points="${x},${y - s / 2} ${x + s},${y} ${x},${y + s / 2} ${x - s},${y}" class="f-top"/></g>`;
        }
        const bottom = y0 + (g.rows + g.cols - 2) * c / 2 + c / 2 + h, ly = bottom + 24;
        return `<g class="sp-grid" data-id="${g.id}"><ellipse cx="${g.x}" cy="${g.y + h * 2}" rx="${(g.rows + g.cols) * c * .5}" ry="${(g.rows + g.cols) * c * .24}" class="sp-shadow"/>${cells}
            ${g.label ? `<text x="${g.x}" y="${ly}" class="sp-label">${esc(g.label)}</text>` : ''}
            ${g.sub ? `<text x="${g.x}" y="${ly + 17}" class="sp-sub">${esc(g.sub)}</text>` : ''}</g>`;
    }

    // Meter: a bar under a part (or at x,y) that fills between scenes; turns red at warnAt
    function drawMeter(m, p, v, before) {
        const w = m.width || 140, max = m.max || 100, unit = m.unit ?? '%';
        const x = p.x - w / 2 + (m.dx || 0), y = (m.on ? labelY(p) + (p.sub ? 40 : 22) : p.y) + (m.dy || 0);
        const k = v => Math.max(0, Math.min(1, v / max)), bad = v >= (m.warnAt ?? max * .9);
        return `<g class="sp-meter c-${m.color || p.color || 'slate'}${bad ? ' m-bad' : ''}" transform="translate(${x},${y})">
            <text y="-6" class="sp-meter-l">${esc(m.label)}</text>
            <text x="${w}" y="-6" class="sp-meter-v" data-m="${m.id}" data-from="${before ?? v}" data-to="${v}${unit}">${v}${unit}</text>
            <clipPath id="spm-${m.id}"><rect width="${w}" height="10" rx="5"/></clipPath>
            <rect width="${w}" height="10" rx="5" class="sp-meter-track"/>
            <rect width="${w}" height="10" clip-path="url(#spm-${m.id})" class="sp-meter-fill" data-k="${k(v)}" style="transform:scaleX(${k(before ?? v)})"/></g>`;
    }

    // "7.8k" → tween the number, keep prefix/suffix
    function tween(el, to, ms) {
        const m = String(to).match(/^([^\d-]*)(-?[\d.,]+)(.*)$/);
        const from = parseFloat((el.dataset.v || '0').replace(/,/g, '')) || 0;
        if (!m || ms <= 0) { el.textContent = to; el.dataset.v = m ? m[2] : 0; return; }
        const target = parseFloat(m[2].replace(/,/g, '')), dec = (m[2].split('.')[1] || '').length, t0 = performance.now();
        const step = now => {
            const k = Math.min(1, (now - t0) / ms), v = from + (target - from) * (1 - Math.pow(1 - k, 3));
            el.textContent = m[1] + v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }) + m[3];
            if (k < 1) el._raf = requestAnimationFrame(step);
        };
        cancelAnimationFrame(el._raf); el._raf = requestAnimationFrame(step);
        el.dataset.v = target;
    }

    async function mountScenes(slot, url) {
        activePlayer?.destroy();
        let d;
        try { const r = await fetch(url); if (!r.ok) throw new Error(r.status); d = await r.json(); }
        catch (e) { slot.remove(); console.warn('Watch it: could not load', url, e); return; }
        d.grids ||= []; d.meters ||= [];
        // grids join the lookup so flows, tags and callouts can point at them
        const parts = Object.fromEntries([...d.parts, ...d.grids.map(g => ({ ...g, kind: 'grid' }))].map(p => [p.id, p]));
        const st = { i: 0, playing: false, speed: 1, cc: true, timer: null, prev: null };

        slot.innerHTML = `<section class="sp" tabindex="-1" aria-label="Watch it: ${esc(d.title)}">
            <div class="sp-main">
              <header class="sp-head"><span class="dz-tag">Watch it</span><span class="sp-count"></span></header>
              <h3 class="sp-title"></h3>
              <div class="sp-stage">
                <div class="sp-counters">${d.counters.map(c => `<div class="sp-counter"><span>${esc(c.label)}</span><b data-id="${c.id}">—</b></div>`).join('')}</div>
                <svg class="sp-svg" viewBox="0 0 ${d.width || 1000} ${d.height || 520}" role="img"></svg>
                <p class="sp-caption" aria-live="polite"></p>
              </div>
              <div class="sp-legend"><span><i class="call"></i>request / tool call</span><span><i class="obs"></i>result</span><span><i class="err"></i>failure</span><span class="sp-note">${esc(d.note || '')}</span></div>
              <ol class="sp-steps">${d.scenes.map((s, i) => `<li><button type="button" data-go="${i}" aria-label="Scene ${i + 1}: ${esc(s.name)}"><span class="material-symbols-outlined">${esc(s.icon || 'circle')}</span></button><em>${i + 1} ${esc(s.name)}</em></li>`).join('')}</ol>
              <div class="sp-ctrls">
                <button type="button" data-act="prev" class="sp-btn"><span class="material-symbols-outlined">arrow_back</span>Previous</button>
                <span class="sp-where"></span>
                <button type="button" data-act="play" class="sp-play" aria-label="Play"><span class="material-symbols-outlined">play_arrow</span></button>
                <label class="sp-guided"><input type="checkbox" role="switch" data-act="guided"><i></i>Guided</label>
                <button type="button" data-act="cc" class="sp-icon is-on" aria-label="Captions">CC</button>
                <button type="button" data-act="speed" class="sp-icon" aria-label="Speed">1×</button>
                <button type="button" data-act="restart" class="sp-icon" aria-label="Restart"><span class="material-symbols-outlined">restart_alt</span></button>
                <button type="button" data-act="full" class="sp-icon" aria-label="Fullscreen"><span class="material-symbols-outlined">fullscreen</span></button>
                <button type="button" data-act="next" class="sp-btn sp-next">Next<span class="material-symbols-outlined">arrow_forward</span></button>
              </div>
            </div>
            <aside class="sp-explain">
              <div class="sp-pane sp-pane-explain"></div>
              <p class="sp-keys"><kbd>Space</kbd> play / pause · <kbd>←</kbd><kbd>→</kbd> scenes</p>
            </aside>
        </section>`;
        const root = slot.querySelector('.sp'), $ = s => root.querySelector(s);

        function draw(sc) {
            const on = new Set(sc.active || []), warn = new Set(sc.warn || []), dim = new Set(sc.dim || []);
            // Parts/grids/meters with "hidden": true appear only in scenes that list them in "show"; "hide" removes any.
            const shownIds = new Set([...d.parts, ...d.grids, ...d.meters].filter(p => !(sc.hide || []).includes(p.id) && (!p.hidden || (sc.show || []).includes(p.id))).map(p => p.id));
            const pv = st.prev, isNew = id => pv && !pv.vis.has(id), wasThere = id => !pv || pv.vis.has(id);
            const links = d.links.filter(([a, b]) => shownIds.has(a) && shownIds.has(b)).map(([a, b, label]) => {
                const p = anchor(parts[a]), q = anchor(parts[b]), k = [a, b].sort().join('|');
                const f = (sc.flows || []).find(f => [f.from, f.to].sort().join('|') === k);
                const cls = f ? (f.kind === 'err' ? 'l-err' : 'l-on') : (dim.has(a) || dim.has(b) ? 'l-dim' : '');
                const tag = label ? `<g class="sp-linklabel" transform="translate(${(p.x + q.x) / 2},${(p.y + q.y) / 2 + 22})"><rect x="${-(label.length * 6.6 + 16) / 2}" y="-11" width="${label.length * 6.6 + 16}" height="22" rx="4"/><text y="4">${esc(label)}</text></g>` : '';
                return `<line x1="${p.x}" y1="${p.y}" x2="${q.x}" y2="${q.y}" class="sp-link ${cls}"/>${tag}`;
            }).join('');
            // A flow between parts with no permanent link (e.g. user → LLM, skipping the loop) gets a temporary line
            const linked = new Set(d.links.map(([a, b]) => [a, b].sort().join('|')));
            const temp = (sc.flows || []).filter(f => !linked.has([f.from, f.to].sort().join('|')))
                .filter((f, i, arr) => arr.findIndex(g => [g.from, g.to].sort().join('|') === [f.from, f.to].sort().join('|')) === i)
                .map(f => { const p = anchor(parts[f.from]), q = anchor(parts[f.to]); return `<line x1="${p.x}" y1="${p.y}" x2="${q.x}" y2="${q.y}" class="sp-link ${f.kind === 'err' ? 'l-err' : 'l-on'}"/>`; }).join('');
            let pops = 0;
            const nodes = d.parts.filter(p => shownIds.has(p.id) || wasThere(p.id) && pv).map(p => {
                // appearing parts pop in (staggered when several arrive at once); leaving parts shrink away
                const life = !shownIds.has(p.id) ? ' p-out' : isNew(p.id) ? ' p-pop' : '';
                const cls = (warn.has(p.id) ? 'p-warn' : on.has(p.id) ? 'p-on' : dim.has(p.id) ? 'p-dim' : '') + life;
                const ly = labelY(p);
                return `<g class="sp-part c-${p.color || 'slate'} ${cls}" data-id="${p.id}"${life === ' p-pop' ? ` style="animation-delay:${pops++ * 120}ms"` : ''}><g class="sp-body">${shape(p)}</g>
                    <text x="${p.x}" y="${ly}" class="sp-label">${esc(p.label)}</text>
                    ${p.sub ? `<text x="${p.x}" y="${ly + 17}" class="sp-sub">${esc(p.sub)}</text>` : ''}</g>`;
            }).join('');
            const flows = (sc.flows || []).map((f, i) => {
                const p = anchor(parts[f.from]), q = anchor(parts[f.to]), w = Math.max(44, f.label.length * 7.4 + 18);
                const dur = (f.dur || 2.2) / st.speed;
                if (matchMedia('(prefers-reduced-motion: reduce)').matches) // hold the token still, mid-way
                    return `<g class="sp-token t-${f.kind || 'call'}" transform="translate(${(p.x + q.x) / 2},${(p.y + q.y) / 2})"><rect x="${-w / 2}" y="-12" width="${w}" height="24" rx="12"/><text y="4">${esc(f.label)}</text></g>`;
                // hidden until its motion begins, else a delayed token waits at the SVG origin
                return `<g class="sp-token t-${f.kind || 'call'}"${(f.delay || i * 0.35) ? ` visibility="hidden"><set attributeName="visibility" to="visible" begin="${(f.delay || i * 0.35) / st.speed}s"/>` : '>'}<rect x="${-w / 2}" y="-12" width="${w}" height="24" rx="12"/><text y="4">${esc(f.label)}</text>
                    <animateMotion dur="${dur}s" begin="${(f.delay || i * 0.35) / st.speed}s" repeatCount="indefinite" path="M${p.x},${p.y} L${q.x},${q.y}" keyPoints="0;1;1" keyTimes="0;0.75;1" calcMode="linear"/></g>`;
            }).join('');
            const extras = [];
            (sc.callouts || []).forEach(c => {
                const p = parts[c.on], lines = (c.code || '').split('\n'), w = c.width || 300, h = 40 + lines.length * 19;
                const cx = p.x + (c.dx ?? -w / 2), cy = p.y - S - h - 30 + (c.dy || 0);
                extras.push(`<line x1="${p.x}" y1="${p.y - S / 2}" x2="${cx + w / 2}" y2="${cy + h}" class="sp-leader"/>
                    <foreignObject x="${cx}" y="${cy}" width="${w}" height="${h}" class="sp-callout-fo"><div xmlns="http://www.w3.org/1999/xhtml" class="sp-callout"><b>${esc(c.title)}</b><pre>${esc(c.code || '')}</pre></div></foreignObject>`);
            });
            if (sc.think) { const p = parts[sc.think]; extras.push(`<g class="sp-think" transform="translate(${p.x},${p.y - S - 20})"><rect x="-26" y="-14" width="52" height="28" rx="14"/><circle cx="-11" r="3.5"/><circle r="3.5"/><circle cx="11" r="3.5"/></g>`); }
            (sc.tags || []).forEach(t => { const p = parts[t.on]; const w = t.text.length * 7.6 + 18; extras.push(`<g class="sp-tag ${t.kind ? 'g-' + t.kind : ''}" transform="translate(${p.x},${p.y - S - (sc.think === t.on ? 52 : 22)})"><rect x="${-w / 2}" y="-12" width="${w}" height="24" rx="5"/><text y="4">${esc(t.text)}</text></g>`); });
            const pats = Object.fromEntries(d.grids.map(g => [g.id, gridPattern(g, sc.grids?.[g.id])]));
            const grids = d.grids.filter(g => shownIds.has(g.id)).map(g => drawGrid(g, pats[g.id], pv?.grids[g.id])).join('');
            const mv = { ...sc.meters };
            const meters = d.meters.filter(m => shownIds.has(m.id) && mv[m.id] != null && (!m.on || shownIds.has(m.on)))
                .map(m => drawMeter(m, m.on ? parts[m.on] : m, mv[m.id], pv?.meters[m.id])).join('');
            st.prev = { vis: shownIds, grids: pats, meters: mv };
            const svg = $('.sp-svg');
            svg.innerHTML = `<defs><filter id="sp-blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter></defs><g class="sp-links">${links}${temp}</g>${grids}${nodes}${meters}${flows}${extras.join('')}`;
            // meters start at last scene's value, then fill to this scene's
            requestAnimationFrame(() => requestAnimationFrame(() => {
                svg.querySelectorAll('.sp-meter-fill').forEach(r => r.style.transform = `scaleX(${r.dataset.k})`);
                svg.querySelectorAll('.sp-meter-v').forEach(t => { t.dataset.v = t.dataset.from; tween(t, t.dataset.to, 800); });
            }));
            if (!st.playing && root.classList.contains('is-paused')) svg.pauseAnimations?.();
        }

        function show(i, animate = true) {
            st.i = Math.max(0, Math.min(d.scenes.length - 1, i));
            const sc = d.scenes[st.i];
            $('.sp-count').textContent = `Scene ${st.i + 1} of ${d.scenes.length}`;
            $('.sp-title').textContent = sc.title;
            $('.sp-where').innerHTML = `Scene ${st.i + 1} of ${d.scenes.length} · <b>${esc(sc.name)}</b>`;
            $('.sp-caption').textContent = sc.caption || '';
            $('.sp-caption').hidden = !st.cc || !sc.caption;
            d.counters.forEach(c => tween(root.querySelector(`.sp-counter b[data-id="${c.id}"]`), sc.counters?.[c.id] ?? '—', animate ? 700 : 0));
            root.querySelectorAll('.sp-counter').forEach(el => el.classList.toggle('bad', (sc.badCounters || []).includes(el.querySelector('b').dataset.id)));
            root.querySelectorAll('.sp-steps li').forEach((li, k) => li.className = k < st.i ? 'done' : k === st.i ? 'now' : '');
            $('.sp-pane-explain').innerHTML = `<p class="sp-kind">${esc(sc.kind || d.kind || 'Flow')}<span>Scene ${st.i + 1} / ${d.scenes.length}</span></p>
                <h4>${esc(sc.title)}</h4>${(sc.explain || []).map(p => `<p>${md(p)}</p>`).join('')}`;
            draw(sc);
            schedule();
        }

        function schedule() {
            clearTimeout(st.timer);
            if (!st.playing) return;
            const sc = d.scenes[st.i];
            const words = ((sc.caption || '') + ' ' + (sc.explain || []).join(' ')).split(/\s+/).length;
            const ms = Math.max(5000, words * 220) / st.speed;
            st.timer = setTimeout(() => { if (st.i < d.scenes.length - 1) show(st.i + 1); else setPlaying(false); }, ms);
        }

        function setPlaying(v) {
            st.playing = v;
            root.classList.toggle('is-paused', !v);
            const b = $('.sp-play');
            b.querySelector('span').textContent = v ? 'pause' : 'play_arrow';
            b.setAttribute('aria-label', v ? 'Pause' : 'Play');
            $('[data-act="guided"]').checked = v;
            v ? $('.sp-svg').unpauseAnimations?.() : $('.sp-svg').pauseAnimations?.();
            schedule();
        }

        root.addEventListener('click', e => {
            const go = e.target.closest('[data-go]');
            if (go) { show(+go.dataset.go); return; }
            const b = e.target.closest('[data-act]');
            if (!b) return;
            const a = b.dataset.act;
            if (a === 'next') show(st.i === d.scenes.length - 1 ? 0 : st.i + 1);
            if (a === 'prev') show(st.i - 1);
            if (a === 'play') setPlaying(!st.playing);
            if (a === 'restart') show(0);
            if (a === 'cc') { st.cc = !st.cc; b.classList.toggle('is-on', st.cc); show(st.i, false); }
            if (a === 'speed') { st.speed = st.speed === 1 ? 1.5 : st.speed === 1.5 ? 2 : 1; b.textContent = st.speed + '×'; show(st.i, false); }
            if (a === 'full') { document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.(); }
        });
        root.addEventListener('change', e => { if (e.target.dataset.act === 'guided') setPlaying(e.target.checked); });

        // Keyboard: only while the player is on screen and the user isn't typing
        const onKey = e => {
            if (e.target.closest('input, textarea, select, [contenteditable]') || !root.isConnected || !root.offsetParent && !document.fullscreenElement) return;
            const r = root.getBoundingClientRect();
            if (!document.fullscreenElement && (r.bottom < 0 || r.top > innerHeight)) return;
            if (e.key === ' ') { e.preventDefault(); setPlaying(!st.playing); }
            else if (e.key === 'ArrowRight') show(st.i + 1);
            else if (e.key === 'ArrowLeft') show(st.i - 1);
        };
        document.addEventListener('keydown', onKey);
        activePlayer = { destroy() { clearTimeout(st.timer); document.removeEventListener('keydown', onKey); activePlayer = null; } };

        // Guided by default: auto-play starts the first time the diagram is mostly on screen
        // (not on page load, so nobody misses scene 1). Reduced-motion users start paused.
        show(0, false);
        if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
            const io = new IntersectionObserver(([en]) => { if (en.isIntersecting) { io.disconnect(); setPlaying(true); } }, { threshold: 0.6 });
            io.observe($('.sp-stage'));
            const prevDestroy = activePlayer.destroy;
            activePlayer.destroy = () => { io.disconnect(); prevDestroy(); };
        }
    }

    window.LessonUI = { split, render, parseYaml };
})();
