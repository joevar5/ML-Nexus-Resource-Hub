// Project Arena: a project played as a game.
// Data: animations/<track>/<project>.arena.json, linked from a project page's `arena:` header.
// Eight challenge types (command, spot, pipeline, dockerfile, conveyor, pack, tune, incident) share one HUD:
// service health (mistakes cost health, 0 = outage), stars (hints and outages cost stars), XP, rank and badges.
// The pure rules at the top are also run by scripts/check-animations.js to prove every challenge is solvable.
(function (root) {
    'use strict';

    // ---------- pure rules (no DOM) ----------
    const logic = {
        stars: (hints, outages) => Math.max(1, 3 - hints - outages),
        levelXp: (stars, flawless) => stars * 50 + (flawless ? 25 : 0),
        rank(xp, ranks) {
            let r = ranks[0], next = null;
            for (const k of ranks) { if (xp >= k.xp) r = k; else { next = k; break; } }
            return { name: r.name, at: r.xp, next };
        },
        slots: ch => ch.lines.flat().filter(p => typeof p === 'object'),
        // first chosen option (in reading order) that breaks the command, or null when it works
        commandFail(ch, picks) {
            for (const s of logic.slots(ch)) { const o = s.options[picks[s.id] ?? 0]; if (o.fail) return { slot: s, option: o }; }
            return null;
        },
        pipelineCheck(ch, placed) {
            for (let i = 0; i < ch.answer.length; i++) {
                if (placed[i] === ch.answer[i]) continue;
                const b = ch.blocks.find(x => x.id === placed[i]);
                if (!b) return { ok: false, at: i, msg: 'Every step needs a block.', metric: ch.metric.fail };
                return { ok: false, at: i, msg: b.fail || b.need, metric: b.metric || ch.metric.fail };
            }
            return { ok: true, metric: ch.metric.ok };
        },
        // Builds once, then again after editing ch.edit. A layer re-runs when it, or any layer above it, reads the edited file.
        dockerBuild(ch, order) {
            const L = order.map(id => ch.lines.find(l => l.id === id));
            for (let i = 0; i < L.length; i++) {
                const l = L[i];
                if (l.first && i !== 0) return { error: { at: 0, msg: 'ERROR: no build stage in current context (the Dockerfile must start with FROM)' } };
                if (l.last && i !== L.length - 1) return { error: { at: i, msg: `${l.text.split(' ')[0]} must be the last instruction: anything after it never reaches the container's start command.` } };
                for (const need of l.needs || []) if (L.findIndex(x => x.id === need) > i) return { error: { at: i, msg: l.error } };
            }
            const over = ch.overhead ?? 2;
            const dirty = L.findIndex(l => (l.reads || []).includes(ch.edit));
            const steps = L.map((l, i) => ({ id: l.id, text: l.text, t: l.t, cached: dirty < 0 || i < dirty }));
            const first = over + L.reduce((s, l) => s + l.t, 0);
            const rebuild = over + steps.filter(s => !s.cached).reduce((s, x) => s + x.t, 0);
            const slow = steps.filter(s => !s.cached && s.t >= 5);
            return { steps, first, rebuild, slow, ok: rebuild <= ch.target };
        },
        packSize(ch, st) {
            const g = ch.groups.reduce((s, gr) => s + gr.options[st.groups[gr.id]].size, 0);
            return (ch.base || 0) + g + ch.items.filter(it => st.zones[it.id] === 'image').reduce((s, it) => s + it.size, 0);
        },
        packCheck(ch, st) {
            const size = logic.packSize(ch, st);
            for (const gr of ch.groups) { const o = gr.options[st.groups[gr.id]]; if (o.fail) return { ok: false, size, msg: o.fail }; }
            for (const it of ch.items) if (it.zone === 'image' && st.zones[it.id] !== 'image') return { ok: false, size, msg: it.need };
            for (const it of ch.items) if (it.secret && st.zones[it.id] === 'image') return { ok: false, size, msg: it.why, secret: true };
            for (const it of ch.items) if (it.zone === 'ignore' && st.zones[it.id] === 'image') return { ok: false, size, msg: it.why };
            if (size > ch.target) {
                const parts = ch.groups.map(gr => ({ label: `${gr.label}: ${gr.options[st.groups[gr.id]].v}`, size: gr.options[st.groups[gr.id]].size, note: gr.options[st.groups[gr.id]].note }));
                const big = parts.sort((a, b) => b.size - a.size)[0];
                return { ok: false, size, msg: `Still ${size.toFixed(2)} GB, over the ${ch.target} GB budget. Biggest piece: ${big.label} (${big.size} GB). ${big.note || ''}`.trim() };
            }
            return { ok: true, size };
        },
        // A small queueing model: threads speed one request up (sublinearly), and workers × threads above the vCPUs slow everything down.
        tuneModel(ch, p, rps) {
            const m = ch.model, w = p.workers, t = p.threads;
            const mem = m.baseMem + w * m.memPerWorker;
            const contention = Math.max(1, (w * t) / ch.vcpu) ** m.contentionExp;
            const service = (m.serviceMs / t ** m.threadExp) * contention;
            const cap = (w * 1000) / service;
            const u = rps / cap;
            const p95 = u >= 0.97 ? 9999 : service / (1 - u);
            return { mem, p95, cap, oom: mem > ch.ram };
        },
        tunePasses(ch, p) { const r = logic.tuneModel(ch, p, ch.traffic.to); return !r.oom && r.p95 <= ch.slo.p95; },
    };

    if (typeof module !== 'undefined' && module.exports) { module.exports = logic; return; }

    // ---------- helpers ----------
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const icon = (n, cls = '') => `<span class="material-symbols-outlined ${cls}" aria-hidden="true">${n}</span>`;
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const fmtTime = s => s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
    const starRow = (n, of = 3) => Array.from({ length: of }, (_, i) => `<i class="${i < n ? 'on' : ''}">★</i>`).join('');
    const shuffle = (a, bad) => { // shuffled copy that is not already solved
        for (let tries = 0; tries < 50; tries++) {
            const c = [...a];
            for (let i = c.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [c[i], c[j]] = [c[j], c[i]]; }
            if (!bad(c)) return c;
        }
        return [...a].reverse();
    };
    const store = {
        get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } },
        set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode: progress lives for this visit only */ } },
    };
    const TYPES = {
        command: ['Command builder', 'terminal'], spot: ['Spot the bug', 'bug_report'], pipeline: ['Pipeline puzzle', 'account_tree'],
        dockerfile: ['Dockerfile stack', 'layers'], conveyor: ['Upload conveyor', 'conveyor_belt'], pack: ['Pack the image', 'inventory_2'],
        tune: ['Tune under load', 'tune'], incident: ['Incident', 'crisis_alert'],
    };

    // Pointer drag that works for mouse, pen and touch. A press without movement stays a normal click.
    function dragSort(container, itemSel, onDrop) {
        container.addEventListener('pointerdown', e => {
            const item = e.target.closest(itemSel);
            if (!item || e.button > 0 || e.target.closest('button:not(' + itemSel + '), select, input')) return;
            const x0 = e.clientX, y0 = e.clientY;
            let ghost = null, over = null;
            const move = ev => {
                if (!ghost && Math.hypot(ev.clientX - x0, ev.clientY - y0) < 6) return;
                ev.preventDefault();
                if (!ghost) {
                    const r = item.getBoundingClientRect();
                    ghost = item.cloneNode(true);
                    ghost.classList.add('ar-ghost');
                    Object.assign(ghost.style, { width: r.width + 'px', left: r.left + 'px', top: r.top + 'px' });
                    ghost.dx = x0 - r.left; ghost.dy = y0 - r.top;
                    document.body.append(ghost);
                    item.classList.add('is-dragging');
                }
                ghost.style.left = ev.clientX - ghost.dx + 'px';
                ghost.style.top = ev.clientY - ghost.dy + 'px';
                ghost.hidden = true;
                const t = document.elementFromPoint(ev.clientX, ev.clientY)?.closest('[data-drop]');
                ghost.hidden = false;
                if (t !== over) { over?.classList.remove('is-over'); over = t; over?.classList.add('is-over'); }
            };
            const up = () => {
                window.removeEventListener('pointermove', move);
                window.removeEventListener('pointerup', up);
                window.removeEventListener('pointercancel', up);
                if (!ghost) return;
                ghost.remove(); item.classList.remove('is-dragging'); over?.classList.remove('is-over');
                container.dataset.dragged = '1'; // swallow the click that follows a drag
                setTimeout(() => delete container.dataset.dragged, 0);
                if (over) onDrop(item, over);
            };
            window.addEventListener('pointermove', move, { passive: false });
            window.addEventListener('pointerup', up);
            window.addEventListener('pointercancel', up);
        });
    }

    // ---------- isometric "your service" diagram ----------
    const SHADES = { sky: ['#e0f2fe', '#7dd3fc', '#38bdf8'], violet: ['#ede9fe', '#c4b5fd', '#a78bfa'], lime: ['#ecfccb', '#bef264', '#84cc16'], peach: ['#ffedd5', '#fdba74', '#fb923c'], teal: ['#ccfbf1', '#5eead4', '#14b8a6'], slate: ['#f1f5f9', '#cbd5e1', '#94a3b8'] };
    function cube(p, built) {
        const s = 26, [top, left, right] = built ? (SHADES[p.color] || SHADES.slate) : ['transparent', 'transparent', 'transparent'];
        const { x, y } = p;
        const T = `${x},${y - s} ${x + s * 1.3},${y - s * 0.4} ${x},${y + s * 0.2} ${x - s * 1.3},${y - s * 0.4}`;
        const Lf = `${x - s * 1.3},${y - s * 0.4} ${x},${y + s * 0.2} ${x},${y + s * 1.1} ${x - s * 1.3},${y + s * 0.5}`;
        const Rf = `${x + s * 1.3},${y - s * 0.4} ${x},${y + s * 0.2} ${x},${y + s * 1.1} ${x + s * 1.3},${y + s * 0.5}`;
        return `<g class="ar-cube ${built ? 'is-built' : 'is-ghost'}"><polygon points="${Lf}" fill="${left}"/><polygon points="${Rf}" fill="${right}"/><polygon points="${T}" fill="${top}"/>
            <text class="material-symbols-outlined ar-cube-ico" x="${x}" y="${y - s * 0.3}">${esc(p.icon)}</text>
            <text class="ar-cube-label" x="${x}" y="${y + s * 1.85}">${esc(p.label)}</text></g>`;
    }
    function serviceSvg(svc, doneLevel, fresh = []) {
        const pos = Object.fromEntries(svc.parts.map(p => [p.id, p]));
        const lines = svc.links.map(([a, b]) => { const A = pos[a], B = pos[b], on = doneLevel(A.level) && doneLevel(B.level);
            return `<line class="${on ? 'on' : ''}" x1="${A.x}" y1="${A.y + 8}" x2="${B.x}" y2="${B.y + 8}"/>`; }).join('');
        return `<svg class="ar-service" viewBox="${svc.viewBox || '0 0 640 400'}" role="img" aria-label="Your service so far">${lines}
            ${svc.parts.map(p => `<g class="${fresh.includes(p.id) ? 'is-fresh' : ''}">${cube(p, doneLevel(p.level))}</g>`).join('')}</svg>`;
    }

    // ---------- the game ----------
    async function mount(slot, url) {
        let d;
        try { const r = await fetch(url); if (!r.ok) throw new Error(r.status); d = await r.json(); }
        catch (e) { slot.remove(); console.warn('Arena: could not load', url, e); return; }
        if (slot.isConnected) game(slot, d, url);
    }

    function game(slot, d, url) {
        const KEY = 'arena:' + url;
        let prog = store.get(KEY, null);
        if (!prog || typeof prog !== 'object' || !prog.levels) prog = { levels: {}, xp: 0, badges: [], relaxed: false };
        const save = () => store.set(KEY, prog);
        const levelDone = id => !!prog.levels[id]?.stars;
        const totalStars = () => Object.values(prog.levels).reduce((s, l) => s + (l.stars || 0), 0);
        const unlocked = i => i === 0 || levelDone(d.levels[i - 1].id) || levelDone(d.levels[i].id);
        const badge = id => d.badges.find(b => b.id === id);

        slot.innerHTML = `<section class="ar" aria-label="${esc(d.title)}">
            <div class="ar-teaser"></div>
            <div class="ar-game" role="dialog" aria-modal="true" aria-label="${esc(d.title)}" tabindex="-1" hidden>
                <header class="ar-hud"></header>
                <main class="ar-body"></main>
                <div class="ar-layer"></div>
            </div></section>`;
        const ar = slot.querySelector('.ar'), gameEl = ar.querySelector('.ar-game'), body = ar.querySelector('.ar-body'), hud = ar.querySelector('.ar-hud'), layer = ar.querySelector('.ar-layer');
        const $ = s => ar.querySelector(s);
        let open = false, run = null, screenCleanup = [];
        const live = () => ar.isConnected;
        const paused = () => !open || !live();

        // everything a screen starts (intervals, key handlers) is stopped when the next screen replaces it
        function screen(html) { screenCleanup.forEach(f => f()); screenCleanup = []; layer.innerHTML = ''; body.innerHTML = html; body.scrollTop = 0; }
        const every = (ms, fn) => { const id = setInterval(() => { if (!live()) return clearInterval(id); if (!paused()) fn(); }, ms); screenCleanup.push(() => clearInterval(id)); };
        const onKey = fn => { const h = e => { if (!live()) return document.removeEventListener('keydown', h); if (open) fn(e); }; document.addEventListener('keydown', h); screenCleanup.push(() => document.removeEventListener('keydown', h)); };

        // ----- open / close -----
        function setOpen(on) {
            open = on;
            gameEl.hidden = !on;
            ar.classList.toggle('is-open', on);
            document.body.classList.toggle('arena-lock', on);
            if (on) gameEl.focus(); else { teaser(); $('.ar-teaser .ar-btn')?.focus(); }
        }
        document.addEventListener('keydown', function esc(e) {
            if (!live()) return document.removeEventListener('keydown', esc);
            if (e.key === 'Escape' && open && !layer.querySelector('.ar-modal')) { e.preventDefault(); setOpen(false); }
        });
        ar.addEventListener('click', e => {
            if (e.target.classList?.contains('ar-drawer')) { layer.innerHTML = ''; return; }
            const b = e.target.closest('[data-ar]');
            if (!b) return;
            const a = b.dataset.ar;
            if (a === 'open') { setOpen(true); if (!run) splash(); }
            if (a === 'exit') setOpen(false);
            if (a === 'map') { run = null; map(); }
            if (a === 'start') map();
            if (a === 'level') intro(+b.dataset.i);
            if (a === 'files') filesDrawer();
            if (a === 'close-layer') layer.innerHTML = '';
            if (a === 'relaxed') { prog.relaxed = !prog.relaxed; save(); hudDraw(); toast(prog.relaxed ? 'Relaxed mode: no timers, slow incidents.' : 'Timers are back on.'); }
            if (a === 'hint') hint();
        });

        function teaser() {
            const r = logic.rank(prog.xp, d.ranks);
            const done = d.levels.filter(l => levelDone(l.id)).length;
            $('.ar-teaser').innerHTML = `<div class="ar-teaser-in"><div><p class="ar-eyebrow">${icon('sports_esports')}Project Arena</p>
                <h3>${esc(d.title)}</h3><p>${md(d.tagline)}</p>
                <p class="ar-teaser-stats"><span>${done} / ${d.levels.length} levels</span><span>★ ${totalStars()} / ${d.levels.length * 3}</span><span>${esc(r.name)}</span></p></div>
                <button type="button" class="ar-btn primary big" data-ar="open">${done ? 'Continue' : 'Enter the arena'} ${icon('arrow_forward')}</button></div>`;
        }

        // ----- HUD -----
        function hudDraw() {
            const inLevel = !!run;
            const stars = inLevel ? logic.stars(run.hints, run.outages) : 0;
            const ch = inLevel && run.ch != null ? run.level.challenges[run.ch] : null;
            const hintsLeft = ch && !run.solved ? (ch.hints || []).length - run.shownHints : 0;
            const nFiles = Object.keys(currentFiles()).length;
            hud.innerHTML = `<div class="ar-hud-l"><span class="ar-tag">Arena</span><b class="ar-where">${inLevel ? `L${run.li + 1} · ${esc(run.level.name)}${ch ? ` <em>${run.ch + 1}/${run.level.challenges.length}</em>` : ''}` : esc(d.title)}</b></div>
                ${inLevel ? `<div class="ar-hud-c"><div class="ar-health ${run.health <= 30 ? 'low' : ''}" role="meter" aria-label="Service health" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(run.health)}">
                    ${icon('favorite')}<span class="ar-health-bar"><i style="transform:scaleX(${Math.max(0, run.health) / 100})"></i></span><b>${Math.max(0, Math.round(run.health))}</b></div>
                    <span class="ar-stars" aria-label="${stars} of 3 stars">${starRow(stars)}</span></div>` : `<div class="ar-hud-c"><span class="ar-xp">${icon('military_tech')}${esc(logic.rank(prog.xp, d.ranks).name)} · ${prog.xp} XP</span></div>`}
                <div class="ar-hud-r">
                    ${ch ? `<button type="button" class="ar-chip" data-ar="hint" ${hintsLeft ? '' : 'disabled'}>${icon('lightbulb')}Hint${hintsLeft ? ' <small>−1★</small>' : ''}</button>` : ''}
                    ${inLevel ? `<button type="button" class="ar-chip" data-ar="map">${icon('map')}<span class="ar-hide-s">Map</span></button>` : ''}
                    <button type="button" class="ar-chip" data-ar="files">${icon('description')}<span class="ar-hide-s">Files</span> <small>${nFiles}</small></button>
                    <button type="button" class="ar-chip ${prog.relaxed ? 'is-on' : ''}" data-ar="relaxed" aria-pressed="${prog.relaxed}" title="Relaxed mode: no timers">${icon(prog.relaxed ? 'timer_off' : 'timer')}<span class="ar-hide-s">Relaxed</span></button>
                    <button type="button" class="ar-chip" data-ar="exit" title="Exit (Esc)">${icon('close')}<span class="ar-hide-s">Exit</span></button></div>`;
        }
        function toast(text, kind = '') {
            const t = document.createElement('div');
            t.className = `ar-toast ${kind}`; t.setAttribute('role', 'status'); t.innerHTML = md(text);
            gameEl.append(t);
            setTimeout(() => t.remove(), 2600);
        }

        // ----- files the learner has built -----
        function filesBefore(li) { const f = {}; d.levels.slice(0, li).forEach(l => l.challenges.forEach(c => Object.assign(f, c.files || {}))); return f; }
        function currentFiles() {
            if (!run) { const all = d.levels.findIndex(l => !levelDone(l.id)); return filesBefore(all < 0 ? d.levels.length : all); }
            const f = filesBefore(run.li);
            run.level.challenges.slice(0, run.solvedCount).forEach(c => Object.assign(f, c.files || {}));
            return f;
        }
        const codeView = (text, prev = '') => { const old = new Set(prev.split('\n'));
            return `<pre class="ar-code">${text.split('\n').map(l => `<span class="${prev && !old.has(l) ? 'new' : ''}">${esc(l) || ' '}</span>`).join('\n')}</pre>`; };
        function filesDrawer() {
            const f = currentFiles(), names = Object.keys(f);
            layer.innerHTML = `<div class="ar-modal ar-drawer" role="dialog" aria-label="Your files"><div class="ar-drawer-in"><header><b>${icon('folder_open')}Your files</b><button type="button" class="ar-chip" data-ar="close-layer">${icon('close')}Close</button></header>
                ${names.length ? names.map(n => `<details open><summary>${icon('description')}${esc(n)}</summary>${codeView(f[n])}</details>`).join('') : '<p class="ar-muted">Files appear here as you solve challenges.</p>'}</div></div>`;
            layer.querySelector('.ar-chip').focus();
            onLayerEsc();
        }
        function onLayerEsc() {
            const h = e => {
                if (e.key !== 'Escape') return;
                document.removeEventListener('keydown', h);
                if (layer.querySelector('.ar-drawer')) { e.preventDefault(); e.stopImmediatePropagation(); layer.innerHTML = ''; }
            };
            document.addEventListener('keydown', h);
        }

        // ----- splash and map -----
        function splash() {
            hudDraw();
            const done = d.levels.filter(l => levelDone(l.id)).length;
            screen(`<div class="ar-splash"><div class="ar-splash-in">
                <p class="ar-eyebrow">${icon('sports_esports')}${d.levels.length} levels · ${d.levels.reduce((s, l) => s + l.challenges.length, 0)} challenges · 1 launch day</p>
                <h2>${esc(d.title.split(': ')[0])}</h2>${d.title.includes(': ') ? `<p class="ar-sub">${esc(d.title.split(': ').slice(1).join(': '))}</p>` : ''}<p class="ar-lead">${md(d.tagline)}</p>
                <div class="ar-types">${[...new Set(d.levels.flatMap(l => l.challenges.map(c => c.type)))].map(t => `<span>${icon(TYPES[t][1])}${TYPES[t][0]}</span>`).join('')}</div>
                <button type="button" class="ar-btn primary big pulse" data-ar="start">${done ? 'Continue' : 'Enter the arena'} ${icon('arrow_forward')}</button>
                <button type="button" class="ar-link" data-ar="exit">Read the page instead</button></div></div>`);
            $('.ar-splash .ar-btn').focus({ preventScroll: true });
        }

        function map(fresh = []) {
            run = null; hudDraw();
            const r = logic.rank(prog.xp, d.ranks);
            const pct = r.next ? Math.round(((prog.xp - r.at) / (r.next.xp - r.at)) * 100) : 100;
            screen(`<div class="ar-map">
                <section class="ar-levels" aria-label="Levels"><h3>Levels</h3><ol>${d.levels.map((l, i) => {
                    const p = prog.levels[l.id], open_ = unlocked(i);
                    return `<li><button type="button" class="ar-level c-${l.color} ${p?.stars ? 'is-done' : ''} ${open_ ? '' : 'is-locked'}" data-ar="level" data-i="${i}" ${open_ ? '' : 'aria-disabled="true"'}>
                        <span class="ar-level-n">${open_ ? icon(l.icon) : icon('lock')}</span>
                        <span class="ar-level-t"><small>Level ${i + 1}${l.boss ? ' · boss' : ''}</small><b>${esc(l.name)}</b><em>${md(l.goal)}</em>
                        <span class="ar-level-types">${l.challenges.map(c => `<i title="${TYPES[c.type][0]}">${icon(TYPES[c.type][1])}</i>`).join('')}</span></span>
                        <span class="ar-level-s" aria-label="${p?.stars || 0} stars">${starRow(p?.stars || 0)}</span></button></li>`; }).join('')}</ol></section>
                <aside class="ar-side">
                    <section class="ar-card"><h3>Your service</h3>${serviceSvg(d.service, lv => levelDone(lv), fresh)}<p class="ar-muted">Every level you clear adds its parts.</p></section>
                    <section class="ar-card"><h3>${icon('military_tech')}${esc(r.name)}</h3>
                        <div class="ar-xpbar"><i style="width:${pct}%"></i></div>
                        <p class="ar-muted">${prog.xp} XP${r.next ? ` · ${r.next.xp - prog.xp} to ${esc(r.next.name)}` : ' · top rank'} · ★ ${totalStars()} / ${d.levels.length * 3}</p>
                        <div class="ar-badges">${d.badges.map(b => { const has = prog.badges.includes(b.id);
                            return `<span class="ar-badge ${has ? 'has' : ''}" title="${esc(b.name)}: ${esc(b.desc)}">${icon(has ? b.icon : 'lock')}<b>${esc(b.name)}</b></span>`; }).join('')}</div></section>
                </aside></div>`);
            const next = d.levels.findIndex((l, i) => unlocked(i) && !levelDone(l.id));
            body.querySelectorAll('.ar-level')[next < 0 ? 0 : next]?.focus();
            body.querySelectorAll('.ar-level.is-locked').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); b.classList.remove('shake'); void b.offsetWidth; b.classList.add('shake'); toast(`Clear level ${+b.dataset.i} first.`); }, true));
        }

        // ----- a level -----
        function intro(li) {
            if (!unlocked(li)) return;
            const l = d.levels[li];
            run = { li, level: l, ch: null, health: 100, hints: 0, outages: 0, mistakes: 0, levelMistakes: 0, shownHints: 0, solvedCount: 0, solved: false, newBadges: [] };
            hudDraw();
            screen(`<div class="ar-intro c-${l.color}"><div class="ar-intro-in">
                <p class="ar-eyebrow">${icon(l.icon)}Level ${li + 1} of ${d.levels.length}${l.boss ? ' · boss level' : ''}</p>
                <h2>${esc(l.name)}</h2><p class="ar-lead">${md(l.story)}</p>
                <ol class="ar-chlist">${l.challenges.map((c, i) => `<li><span>${icon(TYPES[c.type][1])}</span><div><small>${TYPES[c.type][0]}</small><b>${esc(c.title)}</b></div></li>`).join('')}</ol>
                <p class="ar-rules">${icon('favorite')}Mistakes cost health. At 0 the service goes down. ${icon('lightbulb')}Each hint costs a star.</p>
                <button type="button" class="ar-btn primary big" id="ar-go">Start level ${li + 1} ${icon('play_arrow')}</button></div></div>`);
            const go = $('#ar-go'); go.focus({ preventScroll: true });
            go.onclick = () => challenge(0);
        }

        function challenge(ci) {
            const ch = run.level.challenges[ci];
            Object.assign(run, { ch: ci, mistakes: 0, shownHints: 0, solved: false });
            hudDraw();
            screen(`<div class="ar-ch">
                <header class="ar-ch-head"><p class="ar-eyebrow">${icon(TYPES[ch.type][1])}${TYPES[ch.type][0]} · challenge ${ci + 1} of ${run.level.challenges.length}</p>
                    <h2 tabindex="-1">${esc(ch.title)}</h2><p class="ar-ask">${md(ch.ask)}</p></header>
                <div class="ar-hints" aria-live="polite"></div>
                <div class="ar-play"></div>
                <div class="ar-feedback" aria-live="assertive"></div>
                <div class="ar-debrief"></div></div>`);
            const A = {
                el: $('.ar-play'),
                alive: () => live() && run && run.ch === ci && !run.solved && !run.down,
                damage(n, why) {
                    if (!A.alive()) return false;
                    run.mistakes++; run.levelMistakes++;
                    if (why) feedback(why, 'bad');
                    return hurt(n);
                },
                drain(n) { return A.alive() ? hurt(n, true) : false; },
                say: feedback,
                solved: () => solved(ch),
                relaxed: () => prog.relaxed,
                every, onKey, paused,
            };
            RENDER[ch.type](ch, A);
            $('.ar-ch h2').focus({ preventScroll: true });
        }
        function feedback(text, kind = '') {
            const f = $('.ar-feedback');
            if (!f) return;
            f.className = `ar-feedback ${kind}`;
            f.innerHTML = text ? `${icon(kind === 'bad' ? 'error' : kind === 'good' ? 'check_circle' : 'info')}<p>${md(text)}</p>` : '';
            if (kind === 'bad' && !reduced()) { f.classList.remove('shake'); void f.offsetWidth; f.classList.add('shake'); }
        }
        function hurt(n, quiet = false) {
            run.health = Math.max(0, run.health - n);
            const bar = hud.querySelector('.ar-health');
            if (bar) {
                bar.querySelector('i').style.transform = `scaleX(${run.health / 100})`;
                bar.querySelector('b').textContent = Math.round(run.health);
                bar.setAttribute('aria-valuenow', Math.round(run.health));
                bar.classList.toggle('low', run.health <= 30);
                if (!quiet) { bar.classList.remove('hit'); void bar.offsetWidth; bar.classList.add('hit'); gameEl.classList.remove('flash'); void gameEl.offsetWidth; gameEl.classList.add('flash'); }
            }
            if (run.health <= 0) { outage(); return false; }
            return true;
        }
        function outage() {
            run.down = true;
            layer.innerHTML = `<div class="ar-modal ar-outage" role="alertdialog" aria-label="Service down"><div>${icon('power_off', 'big')}
                <h2>Service down</h2><p>Health hit 0: users are getting errors. Retry this challenge with full health. It costs one star.</p>
                <button type="button" class="ar-btn primary" id="ar-retry">${icon('restart_alt')}Retry challenge</button>
                <button type="button" class="ar-link" data-ar="map">Back to the map</button></div></div>`;
            const b = $('#ar-retry'); b.focus();
            b.onclick = () => { run.down = false; run.outages++; run.health = 100; challenge(run.ch); };
        }
        function hint() {
            const ch = run?.level.challenges[run.ch];
            if (!ch || run.solved || run.shownHints >= (ch.hints || []).length) return;
            run.shownHints++; run.hints++;
            $('.ar-hints').innerHTML = ch.hints.slice(0, run.shownHints).map(h => `<p>${icon('lightbulb')}${md(h)}</p>`).join('');
            hudDraw();
        }

        function solved(ch) {
            if (run.solved) return;
            run.solved = true; run.solvedCount = run.ch + 1;
            const flawless = run.mistakes === 0;
            if (flawless && ch.badge && !prog.badges.includes(ch.badge)) { prog.badges.push(ch.badge); run.newBadges.push(ch.badge); save(); }
            hudDraw();
            feedback('', '');
            const before = Object.assign(filesBefore(run.li), ...run.level.challenges.slice(0, run.ch).map(c => c.files || {}));
            const changed = Object.keys(ch.files || {});
            const last = run.ch === run.level.challenges.length - 1;
            const db = $('.ar-debrief');
            db.innerHTML = `<div class="ar-solved"><p class="ar-solved-h">${icon('check_circle')}Solved${flawless ? ' <span class="ar-pill">flawless</span>' : ''}${flawless && ch.badge ? ` <span class="ar-pill gold">${icon(badge(ch.badge).icon)}${esc(badge(ch.badge).name)}</span>` : ''}</p>
                <p>${md(ch.learn)}</p>
                ${changed.length ? `<p class="ar-label">${icon('edit_document')}Files changed</p>${changed.map(n => `<details ${changed.length < 3 ? 'open' : ''}><summary>${esc(n)}</summary>${codeView(ch.files[n], before[n] || '')}</details>`).join('')}` : ''}
                <button type="button" class="ar-btn primary big" id="ar-next">${last ? 'Finish level' : 'Next challenge'} ${icon('arrow_forward')}</button></div>`;
            db.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
            const next = $('#ar-next');
            next.focus({ preventScroll: true });
            next.onclick = () => last ? complete() : challenge(run.ch + 1);
        }

        function complete() {
            const l = run.level, stars = logic.stars(run.hints, run.outages), flawless = run.levelMistakes === 0 && run.hints === 0 && run.outages === 0;
            const xp = logic.levelXp(stars, flawless), old = prog.levels[l.id] || { stars: 0, xp: 0 };
            const gained = Math.max(0, xp - (old.xp || 0));
            const firstClear = !old.stars;
            prog.levels[l.id] = { stars: Math.max(stars, old.stars || 0), xp: Math.max(xp, old.xp || 0) };
            prog.xp += gained;
            const champ = d.badges.find(b => b.auto === 'all3');
            if (champ && !prog.badges.includes(champ.id) && d.levels.every(x => prog.levels[x.id]?.stars === 3)) { prog.badges.push(champ.id); run.newBadges.push(champ.id); }
            save();
            const last = run.li === d.levels.length - 1, li = run.li, newBadges = run.newBadges;
            const fresh = firstClear ? d.service.parts.filter(p => p.level === l.id).map(p => p.id) : [];
            run = null; hudDraw();
            screen(`<div class="ar-done"><div class="ar-done-in">
                <p class="ar-eyebrow">${icon('flag')}Level ${li + 1} cleared</p>
                <div class="ar-bigstars" aria-label="${stars} of 3 stars">${starRow(stars)}</div>
                <h2>${esc(l.done || l.name)}</h2>
                <p class="ar-xpgain">+${gained} XP${flawless ? ' · flawless bonus' : ''}${gained === 0 ? ' · beat your best stars to earn more' : ''}</p>
                ${newBadges.length ? `<div class="ar-newbadges">${newBadges.map(id => `<span class="ar-badge has pop">${icon(badge(id).icon)}<b>${esc(badge(id).name)}</b><small>${esc(badge(id).desc)}</small></span>`).join('')}</div>` : ''}
                ${fresh.length ? `<p class="ar-label">${icon('add_box')}Added to your service</p>${serviceSvg(d.service, lv => levelDone(lv), fresh)}` : ''}
                <div class="ar-btns">${last ? `<button type="button" class="ar-btn primary big" data-ar="start">${icon('map')}Back to the map</button>`
                    : `<button type="button" class="ar-btn primary big" data-ar="level" data-i="${li + 1}">Level ${li + 2}: ${esc(d.levels[li + 1].name)} ${icon('arrow_forward')}</button>`}
                    <button type="button" class="ar-btn" data-ar="level" data-i="${li}">${icon('replay')}Replay for ${stars < 3 ? 'more stars' : 'fun'}</button>
                    ${last ? '' : `<button type="button" class="ar-link" data-ar="start">Back to the map</button>`}</div>
                ${last ? `<p class="ar-lead">${md(d.outro)}</p>` : ''}</div></div>`);
            body.querySelector('.ar-btn').focus({ preventScroll: true });
            celebrate(last ? 'Arena clear' : stars === 3 ? 'Perfect' : 'Level clear');
        }
        function celebrate(text) {
            if (reduced()) return toast(text);
            const c = document.createElement('div');
            c.className = 'ar-confetti'; c.setAttribute('aria-hidden', 'true');
            const colors = ['#a3e635', '#c4b5fd', '#7dd3fc', '#fdba74', '#5eead4'];
            c.innerHTML = `<b>${esc(text)}</b>` + Array.from({ length: 48 }, (_, i) =>
                `<i style="--x:${(Math.random() * 100).toFixed(1)}%;--d:${(Math.random() * 0.5).toFixed(2)}s;--r:${Math.round(Math.random() * 720 - 360)}deg;--c:${colors[i % 5]}"></i>`).join('');
            gameEl.append(c);
            setTimeout(() => c.remove(), 2700);
        }

        // ---------- the eight challenge types ----------
        const RENDER = {
            command(ch, A) {
                const picks = {};
                logic.slots(ch).forEach(s => { picks[s.id] = 0; });
                A.el.innerHTML = `<div class="ar-term"><div class="ar-term-bar"><i></i><i></i><i></i><span>${esc(ch.shell || 'zsh — ~/project')}</span></div>
                    <div class="ar-term-cmd">${ch.lines.map(line => `<div class="ar-cmdline"><span class="ar-prompt">$</span><span class="ar-cmdtext">${line.map(p => typeof p === 'string' ? `<span>${esc(p)}</span>`
                        : `<label class="ar-slot"><span class="sr-only">${esc(p.label || p.id)}</span><select data-slot="${esc(p.id)}">${p.options.map((o, i) => `<option value="${i}">${esc(o.label || o.v)}</option>`).join('')}</select>${icon('unfold_more')}</label>`).join('')}</span></div>`).join('')}</div>
                    <div class="ar-term-out" aria-live="polite"></div></div>
                    <div class="ar-actions"><span class="ar-muted">${icon('touch_app')}Pick each highlighted part, then run it.</span><button type="button" class="ar-btn primary" id="ar-run">${icon('play_arrow')}Run</button></div>`;
                A.el.querySelectorAll('select').forEach(s => s.addEventListener('change', () => { picks[s.dataset.slot] = +s.value; s.closest('.ar-slot').classList.remove('bad'); }));
                const out = A.el.querySelector('.ar-term-out'), btn = A.el.querySelector('#ar-run');
                btn.onclick = async () => {
                    btn.disabled = true; out.innerHTML = '';
                    const fail = logic.commandFail(ch, picks);
                    const lines = fail ? (fail.option.out || ['error']) : ch.success;
                    for (const [i, line] of lines.entries()) {
                        if (!A.alive()) return;
                        out.insertAdjacentHTML('beforeend', `<div class="${fail && i === lines.length - 1 ? 'err' : !fail && i === lines.length - 1 ? 'ok' : ''}">${esc(line)}</div>`);
                        await sleep(reduced() ? 0 : 260);
                    }
                    if (fail) {
                        A.el.querySelector(`select[data-slot="${CSS.escape(fail.slot.id)}"]`).closest('.ar-slot').classList.add('bad');
                        A.damage(ch.damage ?? 15, fail.option.fail);
                        btn.disabled = false;
                    } else { A.say('It works.', 'good'); A.el.querySelectorAll('select').forEach(s => { s.disabled = true; }); A.solved(); }
                };
            },

            spot(ch, A) {
                const lines = ch.code.split('\n'), found = new Set();
                A.el.innerHTML = `<div class="ar-editor"><div class="ar-term-bar"><i></i><i></i><i></i><span>${esc(ch.file)}</span><em class="ar-count">0 / ${ch.bugs.length} found</em></div>
                    <ol class="ar-lines">${lines.map((l, i) => `<li><button type="button" class="ar-line" data-n="${i + 1}"><span class="ar-ln">${i + 1}</span><code>${esc(l) || ' '}</code></button><div class="ar-line-note" hidden></div></li>`).join('')}</ol></div>
                    <p class="ar-muted">${icon('ads_click')}Click the line${ch.bugs.length > 1 ? 's' : ''} that cause${ch.bugs.length > 1 ? '' : 's'} the problem.</p>`;
                A.el.querySelector('.ar-lines').addEventListener('click', e => {
                    const b = e.target.closest('.ar-line');
                    if (!b || b.disabled || !A.alive()) return;
                    const n = +b.dataset.n, bug = ch.bugs.find(x => x.line === n), note = b.nextElementSibling;
                    if (bug) {
                        found.add(n); b.classList.add('is-bug'); b.disabled = true;
                        note.hidden = false; note.className = 'ar-line-note good'; note.innerHTML = md(bug.why);
                        A.el.querySelector('.ar-count').textContent = `${found.size} / ${ch.bugs.length} found`;
                        A.say(found.size < ch.bugs.length ? `Found one. ${ch.bugs.length - found.size} to go.` : 'All found.', 'good');
                        if (found.size === ch.bugs.length) { A.el.querySelectorAll('.ar-line').forEach(x => { x.disabled = true; }); A.solved(); }
                    } else {
                        b.classList.add('is-fine'); b.disabled = true;
                        note.hidden = false; note.className = 'ar-line-note'; note.innerHTML = md(ch.notes?.[n] || 'This line is fine.');
                        A.damage(ch.damage ?? 10, ch.notes?.[n] || `Line ${n} is fine. Keep looking.`);
                    }
                });
            },

            pipeline(ch, A) {
                const n = ch.answer.length, slots = Array(n).fill(null);
                let pool = shuffle(ch.blocks.map(b => b.id), () => false);
                const B = id => ch.blocks.find(b => b.id === id);
                const chip = (id, where) => { const b = B(id); return `<button type="button" class="ar-block" data-id="${esc(id)}" data-from="${where}">${icon(b.icon || 'widgets')}<span><b>${esc(b.label)}</b>${b.sub ? `<small>${esc(b.sub)}</small>` : ''}</span></button>`; };
                const draw = () => {
                    A.el.innerHTML = `<p class="ar-label">${icon('inventory')}Blocks <span class="ar-muted">· click to add, or drag onto a step</span></p>
                        <div class="ar-pool" data-drop="pool">${pool.map(id => chip(id, 'pool')).join('') || '<span class="ar-muted">All placed.</span>'}</div>
                        <p class="ar-label">${icon('account_tree')}Your pipeline <span class="ar-muted">· photo in → labels out</span></p>
                        <ol class="ar-pipe">${slots.map((id, i) => `<li class="ar-pslot ${id ? 'full' : ''}" data-drop="slot" data-i="${i}"><span class="ar-pn">${i + 1}</span>${id ? chip(id, 'slot') : '<span class="ar-empty">empty</span>'}</li>`).join('')}</ol>
                        <div class="ar-result"></div>
                        <div class="ar-actions"><button type="button" class="ar-btn" id="ar-clear">${icon('restart_alt')}Clear</button><button type="button" class="ar-btn primary" id="ar-run" ${slots.every(Boolean) ? '' : 'disabled'}>${icon('play_arrow')}Run ${ch.photos || 20} test photos</button></div>`;
                    A.el.querySelector('#ar-clear').onclick = () => { pool = [...pool, ...slots.filter(Boolean)]; slots.fill(null); draw(); };
                    A.el.querySelector('#ar-run').onclick = runIt;
                };
                const place = (id, i) => { // into slot i (or first empty); a block already there goes back to the pool
                    const from = slots.indexOf(id);
                    if (i == null) i = slots.indexOf(null);
                    if (i < 0) return;
                    if (from >= 0) { slots[from] = slots[i]; slots[i] = id; }
                    else { if (slots[i]) pool.push(slots[i]); slots[i] = id; pool = pool.filter(x => x !== id); }
                };
                const unplace = id => { const i = slots.indexOf(id); if (i >= 0) { slots[i] = null; pool.push(id); } };
                A.el.addEventListener('click', e => {
                    if (A.el.dataset.dragged || !A.alive()) return;
                    const b = e.target.closest('.ar-block');
                    if (!b) return;
                    b.dataset.from === 'pool' ? place(b.dataset.id) : unplace(b.dataset.id);
                    draw();
                });
                dragSort(A.el, '.ar-block', (item, target) => {
                    if (!A.alive()) return;
                    if (target.dataset.drop === 'pool') unplace(item.dataset.id); else place(item.dataset.id, +target.dataset.i);
                    draw();
                });
                async function runIt() {
                    const btn = A.el.querySelector('#ar-run'); btn.disabled = true;
                    const res = logic.pipelineCheck(ch, slots), stop = res.ok ? n : res.at;
                    const steps = A.el.querySelectorAll('.ar-pslot');
                    for (let i = 0; i <= Math.min(stop, n - 1); i++) { if (!A.alive()) return; steps[i].classList.add(i === stop ? 'bad' : 'pass'); await sleep(reduced() ? 0 : 170); }
                    const out = A.el.querySelector('.ar-result');
                    const good = res.ok ? Math.round((parseFloat(ch.metric.ok) / 100) * (ch.photos || 20)) : Math.round(((parseFloat(res.metric) || 0) / 100) * (ch.photos || 20));
                    out.innerHTML = `<div class="ar-metric ${res.ok ? 'ok' : 'bad'}"><span>${esc(ch.metric.label)}</span><b>${esc(res.metric)}</b></div>
                        <div class="ar-photos" aria-hidden="true">${Array.from({ length: ch.photos || 20 }, (_, i) => `<i class="${i < good ? 'ok' : 'bad'}" style="--i:${i}"></i>`).join('')}</div>`;
                    if (res.ok) { A.say('Same answers as the notebook.', 'good'); A.el.querySelectorAll('.ar-block').forEach(x => { x.disabled = true; }); A.solved(); }
                    else { A.damage(ch.damage ?? 12, `Step ${res.at + 1}: ${res.msg}`); setTimeout(() => { if (A.alive()) steps.forEach(s => s.classList.remove('pass', 'bad')); btn.disabled = false; }, 1400); }
                }
                draw();
            },

            dockerfile(ch, A) {
                const ids = ch.lines.map(l => l.id);
                let order = shuffle(ids, o => o.join() === ids.join() || logic.dockerBuild(ch, o).ok);
                const L = id => ch.lines.find(l => l.id === id);
                const draw = () => {
                    A.el.innerHTML = `<div class="ar-editor"><div class="ar-term-bar"><i></i><i></i><i></i><span>Dockerfile</span><em class="ar-count">drag or use ▲▼</em></div>
                        <ol class="ar-dlines">${order.map((id, i) => `<li class="ar-dline" data-drop="line" data-id="${esc(id)}"><span class="ar-grip" aria-hidden="true">${icon('drag_indicator')}</span><span class="ar-ln">${i + 1}</span><code>${esc(L(id).text)}</code>
                            <span class="ar-move"><button type="button" data-mv="-1" aria-label="Move line ${i + 1} up" ${i ? '' : 'disabled'}>${icon('keyboard_arrow_up')}</button><button type="button" data-mv="1" aria-label="Move line ${i + 1} down" ${i < order.length - 1 ? '' : 'disabled'}>${icon('keyboard_arrow_down')}</button></span></li>`).join('')}</ol></div>
                        <div class="ar-build" aria-live="polite"></div>
                        <div class="ar-actions"><span class="ar-muted">${icon('timer')}Goal: rebuild in under <b>${ch.target} s</b> after editing <code>${esc(ch.edit)}</code></span><button type="button" class="ar-btn primary" id="ar-run">${icon('construction')}docker build</button></div>`;
                    A.el.querySelector('#ar-run').onclick = build;
                };
                A.el.addEventListener('click', e => {
                    const mv = e.target.closest('[data-mv]');
                    if (!mv || !A.alive()) return;
                    const i = order.indexOf(mv.closest('.ar-dline').dataset.id), j = i + +mv.dataset.mv;
                    [order[i], order[j]] = [order[j], order[i]];
                    draw();
                    A.el.querySelectorAll('.ar-dline')[j]?.querySelector(`[data-mv="${mv.dataset.mv}"]`)?.focus();
                });
                dragSort(A.el, '.ar-dline', (item, target) => {
                    if (!A.alive() || item === target) return;
                    const from = order.indexOf(item.dataset.id), to = order.indexOf(target.dataset.id);
                    order.splice(from, 1); order.splice(to, 0, item.dataset.id);
                    draw();
                });
                async function build() {
                    const btn = A.el.querySelector('#ar-run'); btn.disabled = true;
                    const r = logic.dockerBuild(ch, order), out = A.el.querySelector('.ar-build');
                    const row = html => { out.insertAdjacentHTML('beforeend', html); out.scrollTop = out.scrollHeight; };
                    const wait = () => sleep(reduced() ? 0 : 150);
                    out.innerHTML = '';
                    if (r.error) {
                        for (let i = 0; i <= r.error.at; i++) { row(`<div>Step ${i + 1}/${order.length} : ${esc(L(order[i]).text)}</div>`); await wait(); }
                        row(`<div class="err">${esc(r.error.msg)}</div>`);
                        A.damage(ch.damage ?? 12, `The build failed at step ${r.error.at + 1}. ${r.error.msg}`);
                        btn.disabled = false; return;
                    }
                    row(`<div class="hd">${icon('construction')}Build 1 · fresh <b>${fmtTime(r.first)}</b></div>`);
                    for (const [i, s] of r.steps.entries()) { if (!A.alive()) return; row(`<div>Step ${i + 1}/${r.steps.length} : ${esc(s.text)} <span class="t">${s.t ? fmtTime(s.t) : ''}</span></div>`); await wait(); }
                    row(`<div class="hd">${icon('edit')}You edit <code>${esc(ch.edit)}</code> and rebuild</div>`);
                    for (const [i, s] of r.steps.entries()) { if (!A.alive()) return; row(`<div class="${s.cached ? 'cache' : s.t >= 5 ? 'slow' : 'run'}">Step ${i + 1}/${r.steps.length} : ${s.cached ? '---> Using cache' : `---> Running ${s.t ? fmtTime(s.t) : ''}`} <span class="t">${esc(s.text.slice(0, 34))}${s.text.length > 34 ? '…' : ''}</span></div>`); await wait(); }
                    row(`<div class="total ${r.ok ? 'ok' : 'bad'}">Rebuild: <b>${fmtTime(r.rebuild)}</b> · goal under ${ch.target} s</div>`);
                    if (r.ok) { A.say(`Code edits now rebuild in ${fmtTime(r.rebuild)}.`, 'good'); A.el.querySelectorAll('.ar-move button').forEach(x => { x.disabled = true; }); A.solved(); }
                    else { A.damage(ch.damage ?? 12, `${fmtTime(r.rebuild)} per edit: editing \`${ch.edit}\` re-ran ${r.slow.map(s => `\`${s.text.slice(0, 28)}…\``).join(' and ')}. Steps that rarely change belong above the line that copies your code.`); btn.disabled = false; }
                }
                draw();
            },

            conveyor(ch, A) {
                let i = 0, right = 0, left = 0, busy = false, started = false;
                const picks = [], total = ch.items.length, secs = ch.seconds || 8;
                A.el.innerHTML = `<div class="ar-belt-wrap"><div class="ar-belt-top"><span>${icon('inbox')}<b class="ar-left">${total}</b> in the queue</span><span>${icon('check')}<b class="ar-right">0</b> correct</span></div>
                    <div class="ar-belt"><div class="ar-belt-track" aria-hidden="true"></div><div class="ar-item-slot" aria-live="polite"></div></div>
                    <div class="ar-timer"><i></i></div>
                    <div class="ar-stamps">${ch.stamps.map((s, k) => `<button type="button" class="ar-stamp" data-v="${esc(s.v)}" disabled><kbd>${k + 1}</kbd><b>${esc(s.label)}</b><small>${esc(s.sub || '')}</small></button>`).join('')}</div>
                    <div class="ar-actions"><span class="ar-muted">${icon('keyboard')}Keys 1–${ch.stamps.length} work too. ${prog.relaxed ? 'Relaxed mode: no timer.' : `${secs} s per upload.`}</span><button type="button" class="ar-btn primary" id="ar-run">${icon('play_arrow')}Start the belt</button></div></div>`;
                const slotEl = A.el.querySelector('.ar-item-slot'), bar = A.el.querySelector('.ar-timer i'), stamps = [...A.el.querySelectorAll('.ar-stamp')];
                const show = () => {
                    const it = ch.items[i];
                    slotEl.innerHTML = `<div class="ar-item">${icon(it.icon || 'image')}<div><b>${esc(it.name)}</b><span>${esc(it.meta)}</span></div><em>${i + 1}/${total}</em></div>`;
                    left = secs; busy = false; stamps.forEach(s => { s.disabled = false; });
                    bar.style.transform = 'scaleX(1)';
                };
                const decide = v => {
                    if (busy || !started || !A.alive()) return;
                    busy = true; stamps.forEach(s => { s.disabled = true; });
                    const it = ch.items[i], ok = v === it.answer;
                    picks.push({ it, v });
                    const card = slotEl.querySelector('.ar-item');
                    card.insertAdjacentHTML('beforeend', `<span class="ar-stamped ${ok ? 'ok' : 'bad'}">${esc(v || 'timeout')}</span>`);
                    if (ok) { right++; A.el.querySelector('.ar-right').textContent = right; A.say(`${it.name}: ${it.answer}. ${it.why}`, 'good'); }
                    else if (!A.damage(ch.damage ?? 8, `${it.name} should get **${it.answer}**${v ? `, not ${v}` : ' (time ran out)'}. ${it.why}`)) return;
                    A.el.querySelector('.ar-left').textContent = total - i - 1;
                    setTimeout(() => {
                        if (!A.alive()) return;
                        card.classList.add('away');
                        setTimeout(() => { if (!A.alive()) return; i++; i < total ? show() : finish(); }, reduced() ? 0 : 260);
                    }, ok ? 650 : (prog.relaxed ? 2600 : 1900));
                };
                const finish = () => {
                    started = false;
                    const need = Math.ceil((ch.pass ?? 0.75) * total);
                    slotEl.innerHTML = `<table class="ar-sum"><thead><tr><th>Upload</th><th>You</th><th>Right</th></tr></thead><tbody>${picks.map(p => `<tr class="${p.v === p.it.answer ? 'ok' : 'bad'}"><td>${esc(p.it.name)}</td><td>${esc(p.v || '—')}</td><td>${esc(p.it.answer)}</td></tr>`).join('')}</tbody></table>`;
                    if (right >= need) { A.say(`${right} of ${total} stamped right.`, 'good'); A.solved(); }
                    else {
                        A.say(`${right} of ${total}: the belt jams below ${need}. Read the reasons above and run it again.`, 'bad');
                        const b = A.el.querySelector('#ar-run'); b.hidden = false; b.innerHTML = `${icon('restart_alt')}Run the belt again`;
                        b.onclick = () => { i = 0; right = 0; picks.length = 0; A.el.querySelector('.ar-right').textContent = 0; A.el.querySelector('.ar-left').textContent = total; b.hidden = true; started = true; show(); };
                    }
                };
                stamps.forEach(s => s.addEventListener('click', () => decide(s.dataset.v)));
                A.onKey(e => { const k = +e.key; if (k >= 1 && k <= ch.stamps.length && !e.metaKey && !e.ctrlKey) { e.preventDefault(); decide(ch.stamps[k - 1].v); } });
                A.el.querySelector('#ar-run').onclick = e => { e.currentTarget.hidden = true; started = true; show(); };
                A.every(100, () => {
                    if (!started || busy || prog.relaxed || !A.alive()) { if (prog.relaxed) bar.style.transform = 'scaleX(1)'; return; }
                    left -= 0.1;
                    bar.style.transform = `scaleX(${Math.max(0, left / secs)})`;
                    bar.parentElement.classList.toggle('low', left < secs * 0.3);
                    if (left <= 0) decide('');
                });
            },

            pack(ch, A) {
                const st = { groups: Object.fromEntries(ch.groups.map(g => [g.id, 0])), zones: Object.fromEntries(ch.items.map(it => [it.id, 'image'])) };
                const gb = v => v >= 1 ? `${v.toFixed(2)} GB` : v >= 0.001 ? `${Math.round(v * 1000)} MB` : '< 1 MB';
                const item = it => `<button type="button" class="ar-pitem ${it.secret ? 'secret' : ''}" data-id="${esc(it.id)}">${icon(it.icon || 'folder')}<span><b>${esc(it.label)}</b><small>${it.size ? gb(it.size) : 'tiny'}</small></span>${icon('swap_horiz', 'ar-swap')}</button>`;
                const draw = () => {
                    const size = logic.packSize(ch, st), max = Math.max(size, ch.target) * 1.08;
                    const secret = ch.items.some(it => it.secret && st.zones[it.id] === 'image');
                    A.el.innerHTML = `<div class="ar-groups">${ch.groups.map(g => `<div class="ar-group" role="radiogroup" aria-label="${esc(g.label)}"><p class="ar-label">${esc(g.label)}</p><div class="ar-seg">${g.options.map((o, k) =>
                            `<button type="button" role="radio" aria-checked="${st.groups[g.id] === k}" data-g="${esc(g.id)}" data-k="${k}"><b>${esc(o.v)}</b><small>${o.size ? gb(o.size) : 'no size change'}</small></button>`).join('')}</div></div>`).join('')}</div>
                        <div class="ar-meter ${size > ch.target ? 'over' : 'ok'}"><div class="ar-meter-top"><span>Image size</span><b>${gb(size)}</b><span class="ar-muted">budget ${ch.target} GB</span>${secret ? `<span class="ar-alarm">${icon('key')}secret inside</span>` : ''}</div>
                            <div class="ar-meter-bar"><i style="transform:scaleX(${size / max})"></i><em style="left:${(ch.target / max) * 100}%"></em></div></div>
                        <div class="ar-zones"><div class="ar-zone" data-drop="image"><p class="ar-label">${icon('deployed_code')}In the image</p>${ch.items.filter(it => st.zones[it.id] === 'image').map(item).join('') || '<span class="ar-muted">empty</span>'}</div>
                            <div class="ar-zone ignore" data-drop="ignore"><p class="ar-label">${icon('block')}.dockerignore</p>${ch.items.filter(it => st.zones[it.id] === 'ignore').map(item).join('') || '<span class="ar-muted">Drag or click files here to keep them out.</span>'}</div></div>
                        <div class="ar-actions"><span class="ar-muted">${icon('touch_app')}Click a file to move it. Pick one option per row.</span><button type="button" class="ar-btn primary" id="ar-run">${icon('rocket_launch')}Ship the image</button></div>`;
                    A.el.querySelector('#ar-run').onclick = ship;
                };
                A.el.addEventListener('click', e => {
                    if (A.el.dataset.dragged || !A.alive()) return;
                    const g = e.target.closest('[data-g]'), it = e.target.closest('.ar-pitem');
                    if (g) { st.groups[g.dataset.g] = +g.dataset.k; draw(); A.el.querySelector(`[data-g="${CSS.escape(g.dataset.g)}"][data-k="${g.dataset.k}"]`).focus(); }
                    if (it) { const id = it.dataset.id; st.zones[id] = st.zones[id] === 'image' ? 'ignore' : 'image'; draw(); A.el.querySelector(`.ar-pitem[data-id="${CSS.escape(id)}"]`)?.focus(); }
                });
                dragSort(A.el, '.ar-pitem', (it, zone) => { if (A.alive() && zone.dataset.drop !== 'slot') { st.zones[it.dataset.id] = zone.dataset.drop; draw(); } });
                function ship() {
                    const r = logic.packCheck(ch, st);
                    if (r.ok) { A.say(`Shipped: ${gb(r.size)}, no secrets, not root.`, 'good'); A.el.querySelectorAll('button').forEach(x => { x.disabled = true; }); A.solved(); }
                    else A.damage(ch.damage ?? 12, r.msg);
                }
                draw();
            },

            tune(ch, A) {
                const p = Object.fromEntries(ch.params.map(x => [x.id, x.value]));
                const hist = [];
                let t = 0, running = false, green = 0, red = 0;
                A.el.innerHTML = `<div class="ar-tune"><div class="ar-knobs">${ch.params.map(x => `<label class="ar-knob"><span>${esc(x.label)}</span>
                        <input type="range" min="${x.min}" max="${x.max}" step="1" value="${x.value}" data-p="${esc(x.id)}"><b data-v="${esc(x.id)}">${x.value}</b></label>`).join('')}
                        <p class="ar-muted">${icon('dns')}VM: ${ch.vcpu} vCPU · ${ch.ram} GB RAM · traffic ramps to ${ch.traffic.to} req/s</p></div>
                    <div class="ar-charts">
                        <div class="ar-chart"><div class="ar-chart-h"><span>p95 latency</span><b class="ar-p95">—</b><em>SLO ${ch.slo.p95} ms</em></div><svg viewBox="0 0 300 80" preserveAspectRatio="none"><line class="lim" x1="0" x2="300"/><polyline class="ln p95"/></svg></div>
                        <div class="ar-chart"><div class="ar-chart-h"><span>Memory</span><b class="ar-mem">—</b><em>RAM ${ch.ram} GB</em></div><svg viewBox="0 0 300 80" preserveAspectRatio="none"><line class="lim" x1="0" x2="300"/><polyline class="ln mem"/></svg></div>
                        <div class="ar-hold"><span>${icon('verified')}Stable</span><div class="ar-meter-bar"><i style="transform:scaleX(0)"></i></div><b class="ar-hold-n">0 / ${ch.hold} s</b></div>
                    </div></div>
                    <div class="ar-actions"><span class="ar-muted ar-rps">${icon('speed')}idle</span><button type="button" class="ar-btn primary" id="ar-run">${icon('play_arrow')}Start load test</button></div>`;
                const yP = v => 80 - Math.min(1, v / (ch.slo.p95 * 2.2)) * 76, yM = v => 80 - Math.min(1, v / (ch.ram * 1.3)) * 76;
                A.el.querySelector('.ar-chart svg .lim').setAttribute('y1', yP(ch.slo.p95)); A.el.querySelector('.ar-chart svg .lim').setAttribute('y2', yP(ch.slo.p95));
                const memLim = A.el.querySelectorAll('.ar-chart svg .lim')[1]; memLim.setAttribute('y1', yM(ch.ram)); memLim.setAttribute('y2', yM(ch.ram));
                A.el.querySelectorAll('input[type=range]').forEach(r => r.addEventListener('input', () => {
                    p[r.dataset.p] = +r.value; A.el.querySelector(`[data-v="${CSS.escape(r.dataset.p)}"]`).textContent = r.value;
                    green = 0;
                    if (running && logic.tuneModel(ch, p, 1).oom) crash();
                }));
                const btn = A.el.querySelector('#ar-run');
                function crash() {
                    running = false;
                    const r = logic.tuneModel(ch, p, 1);
                    btn.disabled = false; btn.innerHTML = `${icon('restart_alt')}Restart load test`;
                    A.el.querySelector('.ar-mem').textContent = `${r.mem.toFixed(1)} GB`;
                    A.damage(ch.damage ?? 15, `**OOM-killed.** ${p.workers} workers × ${ch.model.memPerWorker} GB + ${ch.model.baseMem} GB = ${r.mem.toFixed(1)} GB, more than the VM's ${ch.ram} GB. Each worker loads its own copy of the model.`);
                }
                btn.onclick = () => {
                    hist.length = 0; t = 0; green = 0; red = 0;
                    if (logic.tuneModel(ch, p, 1).oom) return crash();
                    running = true; btn.disabled = true; btn.innerHTML = `${icon('hourglass_top')}Running…`; A.say('');
                };
                A.every(250, () => {
                    if (!running || !A.alive()) return;
                    t += 0.25;
                    const rps = ch.traffic.from + (ch.traffic.to - ch.traffic.from) * Math.min(1, t / ch.traffic.rampSec);
                    const r = logic.tuneModel(ch, p, rps);
                    const p95 = Math.min(9999, r.p95 * (0.94 + Math.random() * 0.12));
                    hist.push({ p95, mem: r.mem }); if (hist.length > 60) hist.shift();
                    const pts = key => hist.map((h, k) => `${(k / 59) * 300},${(key === 'p95' ? yP(h.p95) : yM(h.mem)).toFixed(1)}`).join(' ');
                    A.el.querySelector('.ln.p95').setAttribute('points', pts('p95'));
                    A.el.querySelector('.ln.mem').setAttribute('points', pts('mem'));
                    const pe = A.el.querySelector('.ar-p95'); pe.textContent = p95 >= 9999 ? 'timeouts' : `${Math.round(p95)} ms`; pe.classList.toggle('bad', p95 > ch.slo.p95);
                    A.el.querySelector('.ar-mem').textContent = `${r.mem.toFixed(1)} GB`;
                    A.el.querySelector('.ar-rps').innerHTML = `${icon('speed')}${rps.toFixed(1)} req/s${t < ch.traffic.rampSec ? ' · ramping' : ' · peak'}`;
                    const ok = p95 <= ch.slo.p95;
                    if (t >= ch.traffic.rampSec && ok) green += 0.25; else if (t >= ch.traffic.rampSec) green = 0;
                    red = ok ? 0 : red + 0.25;
                    if (red >= 6) { red = 0; if (!A.damage(5, `Users are waiting: p95 is ${p95 >= 9999 ? 'timing out' : Math.round(p95) + ' ms'}. Requests queue when there aren't enough workers, or when workers × threads is more than the ${ch.vcpu} vCPUs.`)) return; }
                    A.el.querySelector('.ar-hold i').style.transform = `scaleX(${Math.min(1, green / ch.hold)})`;
                    A.el.querySelector('.ar-hold-n').textContent = `${Math.floor(green)} / ${ch.hold} s`;
                    if (green >= ch.hold) { running = false; btn.innerHTML = `${icon('check')}Stable`; A.say(`Stable at peak: ${p.workers} worker${p.workers > 1 ? 's' : ''} × ${p.threads} thread${p.threads > 1 ? 's' : ''}.`, 'good'); A.el.querySelectorAll('input').forEach(x => { x.disabled = true; }); A.solved(); }
                });
            },

            incident(ch, A) {
                let k = -1, active = false, started = false, calm = 0;
                const cool = {};
                A.el.innerHTML = `<div class="ar-ops">
                    <div class="ar-alert" aria-live="assertive"><div>${icon('nights_stay')}<p><b>Before the day starts</b>Read each alert and the logs, then pick a fix from the toolbox. The longer an incident runs, the more health it drains.</p></div></div>
                    <div class="ar-opsgrid"><div class="ar-dash">${['ok', 'p95', 'mem'].map(m => `<div class="ar-metric"><span>${{ ok: 'Requests OK', p95: 'p95 latency', mem: 'Memory' }[m]}</span><b data-m="${m}">—</b></div>`).join('')}
                        <div class="ar-logs" aria-label="Logs" aria-live="polite"></div></div>
                        <div class="ar-tools"><p class="ar-label">${icon('construction')}Toolbox</p><div class="ar-toolgrid">${ch.actions.map(a => `<button type="button" class="ar-tool" data-a="${esc(a.id)}" disabled>${icon(a.icon)}<b>${esc(a.label)}</b><i class="ar-cd"></i></button>`).join('')}</div></div></div>
                    <div class="ar-actions"><span class="ar-muted ar-inc-n">${icon('event')}${ch.incidents.length} incidents today</span><button type="button" class="ar-btn primary" id="ar-run">${icon('wb_sunny')}Start the day</button></div></div>`;
                const logs = A.el.querySelector('.ar-logs'), alert = A.el.querySelector('.ar-alert');
                const log = (text, cls = '') => { logs.insertAdjacentHTML('beforeend', `<div class="${cls}">${esc(text)}</div>`); while (logs.children.length > 40) logs.firstChild.remove(); logs.scrollTop = logs.scrollHeight; };
                const metrics = (m, bad = []) => Object.entries(m || {}).forEach(([key, v]) => { const el = A.el.querySelector(`[data-m="${key}"]`); if (el) { el.textContent = v; el.classList.toggle('bad', bad.includes(key)); } });
                const tools = on => A.el.querySelectorAll('.ar-tool').forEach(b => { b.disabled = !on || (cool[b.dataset.a] || 0) > 0; });
                async function next() {
                    k++;
                    if (k >= ch.incidents.length) {
                        active = false; tools(false);
                        alert.className = 'ar-alert calm'; alert.innerHTML = `<div>${icon('bedtime')}<p><b>23:59 · Day over</b>${md(ch.end || 'Every incident handled. Nobody gets paged again tonight.')}</p></div>`;
                        A.say('You kept the service up all day.', 'good'); return A.solved();
                    }
                    const inc = ch.incidents[k];
                    A.el.querySelector('.ar-inc-n').innerHTML = `${icon('event')}Incident ${k + 1} of ${ch.incidents.length}`;
                    alert.className = 'ar-alert hot';
                    alert.innerHTML = `<div>${icon('crisis_alert')}<p><b>${esc(inc.time)} · ${esc(inc.title)}</b>${md(inc.alert)}</p></div>`;
                    metrics(inc.metrics, inc.bad);
                    for (const line of inc.logs) { if (!A.alive()) return; log(`${inc.time}  ${line}`, /error|5\d\d|timeout|kill|oom|fail/i.test(line) ? 'err' : ''); await sleep(reduced() ? 0 : 280); }
                    active = true; tools(true);
                }
                A.el.querySelector('#ar-run').onclick = e => { e.currentTarget.hidden = true; started = true; log('09:00  traffic starting · all checks green', 'ok'); metrics(ch.start); setTimeout(() => A.alive() && next(), reduced() ? 0 : 900); };
                A.el.querySelector('.ar-toolgrid').addEventListener('click', e => {
                    const b = e.target.closest('.ar-tool');
                    if (!b || b.disabled || !active || !A.alive()) return;
                    const inc = ch.incidents[k], a = ch.actions.find(x => x.id === b.dataset.a);
                    cool[a.id] = a.cooldown ?? 4; tools(true);
                    log(`${inc.time}  $ ${a.label.toLowerCase()}`, 'cmd');
                    if (a.id === inc.fix || inc.accept?.[a.id]) {
                        active = false; tools(false);
                        const msg = a.id === inc.fix ? inc.fixed : inc.accept[a.id];
                        A.say(msg, 'good'); metrics(inc.after || ch.start); log(`${inc.time}  resolved · ${inc.title}`, 'ok');
                        alert.className = 'ar-alert calm'; alert.innerHTML = `<div>${icon('check_circle')}<p><b>${esc(inc.time)} · resolved</b>${md(msg)}</p></div>`;
                        calm = prog.relaxed ? 3.2 : 2.6;
                    } else A.damage(ch.wrongCost ?? 8, inc.wrong?.[a.id] || ch.wrongDefault);
                });
                A.every(100, () => {
                    if (!started || !A.alive()) return;
                    for (const id in cool) if (cool[id] > 0) { cool[id] = Math.max(0, cool[id] - 0.1); const b = A.el.querySelector(`.ar-tool[data-a="${CSS.escape(id)}"]`); if (b) { b.style.setProperty('--cd', cool[id] / (ch.actions.find(x => x.id === id).cooldown ?? 4)); if (!cool[id] && active) b.disabled = false; } }
                    if (calm > 0) { calm -= 0.1; if (calm <= 0) next(); return; }
                    if (active) A.drain((ch.incidents[k].drain ?? 1) * (prog.relaxed ? 0.25 : 1) * 0.1 * (ch.drainScale ?? 1));
                });
            },
        };

        teaser();
        setOpen(true);
        splash();
    }

    root.InfraArena = { mount, logic };
})(typeof window !== 'undefined' ? window : globalThis);
