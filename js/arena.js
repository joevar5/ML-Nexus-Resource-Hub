// Project Arena: a project played as a game.
// Data: animations/<track>/<project>.arena.json, linked from a project page's `arena:` header.
// Nine challenge types (command, spot, pipeline, dockerfile, conveyor, pack, tune, incident, design) share one workspace:
// a top bar (health, stars, Hint, Run), a left rail (level steps, your service), the stage, and a right panel
// (live Checks, Brief, Files). Mistakes cost health (0 = outage), hints and outages cost stars; XP, ranks and badges persist.
// The pure rules at the top are also run by scripts/check-animations.js to prove every challenge is solvable.
(function (root) {
    'use strict';

    // ---------- pure rules (no DOM) ----------
    const reach = (from, to, edges, skip) => { // directed reachability, optionally without passing through `skip`
        const seen = new Set([from]), q = [from];
        while (q.length) { const n = q.shift(); if (n === to) return true; for (const [a, b] of edges) if (a === n && b !== skip && !seen.has(b)) { seen.add(b); q.push(b); } }
        return false;
    };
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
        packChecks(ch, st) {
            const size = logic.packSize(ch, st);
            return [
                ...ch.groups.map(g => { const o = g.options[st.groups[g.id]]; return { label: g.check, ok: !o.fail && !o.note, msg: o.fail || o.note }; }),
                { label: 'Code, requirements and weights inside', ok: ch.items.every(it => it.zone !== 'image' || st.zones[it.id] === 'image'), msg: ch.items.find(it => it.zone === 'image' && st.zones[it.id] !== 'image')?.need },
                { label: 'No secrets in any layer', ok: !ch.items.some(it => it.secret && st.zones[it.id] === 'image'), msg: ch.items.find(it => it.secret && st.zones[it.id] === 'image')?.why },
                { label: 'No local junk', ok: !ch.items.some(it => !it.secret && it.zone === 'ignore' && st.zones[it.id] === 'image'), msg: ch.items.find(it => !it.secret && it.zone === 'ignore' && st.zones[it.id] === 'image')?.why },
                { label: `Under ${ch.target} GB`, ok: size <= ch.target, msg: `Still ${size.toFixed(2)} GB, over the ${ch.target} GB budget.` },
            ];
        },
        packCheck(ch, st) {
            const size = logic.packSize(ch, st), bad = logic.packChecks(ch, st).find(c => !c.ok);
            return bad ? { ok: false, size, msg: bad.msg } : { ok: true, size };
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
        // Design canvas: nodes are palette ids (plus fixed ones), edges are [from, to].
        designChecks(ch, nodes, edges) {
            const has = id => nodes.includes(id);
            const cost = nodes.reduce((s, id) => s + (ch.palette.find(p => p.id === id)?.cost || 0), 0);
            return ch.rules.map(r => {
                if (r.kind === 'path') {
                    const ok = reach(r.from, r.to, edges) && (!r.via || !reach(r.from, r.to, edges, r.via));
                    return { label: r.label, ok, msg: r.msg };
                }
                if (r.kind === 'edge') return { label: r.label, ok: edges.some(([a, b]) => a === r.from && b === r.to), msg: r.msg };
                if (r.kind === 'none') { const extra = r.ids.find(has); return { label: r.label, ok: !extra, msg: extra ? ch.palette.find(p => p.id === extra).why : '' }; }
                if (r.kind === 'budget') return { label: r.label, ok: cost <= r.max, msg: `$${cost}/mo is over the $${r.max}/mo budget.` };
                return { label: r.label, ok: false, msg: 'Unknown rule' };
            });
        },
        designCost: (ch, nodes) => nodes.reduce((s, id) => s + (ch.palette.find(p => p.id === id)?.cost || 0), 0),
        // Arcade score for one solved challenge: 100 + a time bonus (120, minus 2 per second), times the combo.
        // `streak` is first-try solves in a row before this one; the multiplier is the new streak, 1 to 4.
        arcadeScore(secs, firstTry, streak) {
            const s = firstTry ? Math.min(4, streak + 1) : 0, mult = Math.max(1, s), bonus = Math.max(0, 120 - 2 * Math.floor(secs));
            return { points: (100 + bonus) * mult, bonus, mult, streak: s };
        },
        addHigh: (list, e) => [...list, e].sort((a, b) => b.s - a.s).slice(0, 5),
        isHigh: (list, s) => s > 0 && (list.length < 5 || s > list[list.length - 1].s),
    };

    if (typeof module !== 'undefined' && module.exports) { module.exports = logic; return; }

    // ---------- helpers ----------
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const icon = (n, cls = '') => `<span class="material-symbols-outlined ${cls}" aria-hidden="true">${n}</span>`;
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const fmtTime = s => s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
    const starRow = (n, of = 3) => Array.from({ length: of }, (_, i) => `<i class="${i < n ? 'on' : ''}" style="--i:${i}">★</i>`).join('');
    const shuffle = (a, bad) => { // shuffled copy that is not already solved
        for (let tries = 0; tries < 50; tries++) {
            const c = [...a];
            for (let i = c.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [c[i], c[j]] = [c[j], c[i]]; }
            if (!bad(c)) return c;
        }
        return [...a].reverse();
    };
    // Roll a number from its current value to `to` (tip: roll numbers, don't swap them)
    function roll(el, to, fmt = v => Math.round(v), ms = 600) {
        if (!el) return;
        const from = parseFloat(el.dataset.v ?? el.textContent) || 0;
        el.dataset.v = to;
        if (reduced() || from === to) { el.textContent = fmt(to); return; }
        const t0 = performance.now();
        // text node, not textContent: Tailwind's CDN rescans the page on every childList mutation
        if (el.childNodes.length !== 1 || el.firstChild.nodeType !== 3) el.textContent = ' ';
        const txt = el.firstChild;
        const step = t => { const k = Math.min(1, (t - t0) / ms), e = 1 - (1 - k) ** 3; txt.data = fmt(from + (to - from) * e); if (k < 1 && el.isConnected) requestAnimationFrame(step); };
        requestAnimationFrame(step);
    }
    const store = {
        get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } },
        set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode: progress lives for this visit only */ } },
    };
    const TYPES = {
        command: ['Command builder', 'terminal'], spot: ['Spot the bug', 'bug_report'], pipeline: ['Pipeline puzzle', 'account_tree'],
        dockerfile: ['Dockerfile stack', 'layers'], conveyor: ['Upload conveyor', 'conveyor_belt'], pack: ['Pack the image', 'inventory_2'],
        tune: ['Tune under load', 'tune'], incident: ['Incident', 'crisis_alert'], design: ['Design it', 'schema'],
    };
    const kindOf = c => c.kind || TYPES[c.type][0]; // a challenge may rename its type, e.g. a conveyor of alerts

    // Pointer drag that works for mouse, pen and touch. A press without movement stays a normal click.
    function dragSort(container, itemSel, onDrop, onMove) {
        container.addEventListener('pointerdown', e => {
            const item = e.target.closest(itemSel);
            if (!item || !container.contains(item) || e.button > 0 || e.target.closest(`button:not(${itemSel}), select, input`)) return;
            const x0 = e.clientX, y0 = e.clientY;
            let ghost = null, over = null;
            const move = ev => {
                if (!ghost && Math.hypot(ev.clientX - x0, ev.clientY - y0) < 6) return;
                ev.preventDefault();
                if (onMove) { ghost = ghost || true; onMove(item, ev, x0, y0); return; }
                if (ghost === null) {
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
                over && (over.lastPoint = { x: ev.clientX, y: ev.clientY });
            };
            const up = () => {
                window.removeEventListener('pointermove', move);
                window.removeEventListener('pointerup', up);
                window.removeEventListener('pointercancel', up);
                if (!ghost) return;
                if (ghost !== true) ghost.remove();
                item.classList.remove('is-dragging'); over?.classList.remove('is-over');
                container.dataset.dragged = '1'; // swallow the click that follows a drag
                setTimeout(() => delete container.dataset.dragged, 0);
                if (over && !onMove) onDrop(item, over, over.lastPoint);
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
            ${svc.parts.map((p, i) => `<g class="${fresh.includes(p.id) ? 'is-fresh' : ''}" style="--i:${fresh.indexOf(p.id)}">${cube(p, doneLevel(p.level))}</g>`).join('')}</svg>`;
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
        const arcade = () => true; // Arcade is the only mode; kept as a call so renderers can ask A.arcade()
        const SND = root.InfraSound;
        const sfx = n => { if (arcade()) SND?.play(n); };
        const HSKEY = 'arena-hs:' + url;

        slot.innerHTML = `<section class="ar" aria-label="${esc(d.title)}">
            <div class="ar-teaser"></div>
            <div class="ar-game" role="dialog" aria-modal="true" aria-label="${esc(d.title)}" tabindex="-1" hidden>
                <header class="ar-hud"></header>
                <main class="ar-body"></main>
                <div class="ar-layer"></div>
            </div></section>`;
        const ar = slot.querySelector('.ar'), gameEl = ar.querySelector('.ar-game'), body = ar.querySelector('.ar-body'), hud = ar.querySelector('.ar-hud'), layer = ar.querySelector('.ar-layer');
        const $ = s => ar.querySelector(s);
        let open = false, run = null, screenCleanup = [], titled = false;
        const live = () => ar.isConnected;
        const paused = () => !open || !live();

        // everything a screen starts (intervals, key handlers) is stopped when the next screen replaces it
        function screen(html) { screenCleanup.forEach(f => f()); screenCleanup = []; layer.innerHTML = ''; body.innerHTML = html; body.scrollTop = 0; }
        const every = (ms, fn) => { const id = setInterval(() => { if (!live()) return clearInterval(id); if (!paused()) fn(); }, ms); screenCleanup.push(() => clearInterval(id)); };
        const onKey = fn => { const h = e => { if (!live()) return document.removeEventListener('keydown', h); if (open && !layer.querySelector('.ar-modal')) fn(e); }; document.addEventListener('keydown', h); screenCleanup.push(() => document.removeEventListener('keydown', h)); };

        // ----- open / close -----
        function setOpen(on) {
            open = on;
            gameEl.hidden = !on;
            ar.classList.toggle('is-open', on);
            document.body.classList.toggle('arena-lock', on);
            if (on) gameEl.focus(); else { SND?.stopMusic(); teaser(); $('.ar-teaser .ar-btn')?.focus(); }
        }
        document.addEventListener('keydown', function onEsc(e) {
            if (!live()) return document.removeEventListener('keydown', onEsc);
            if (e.key !== 'Escape' || !open) return;
            if (layer.querySelector('.ar-ready')) { e.preventDefault(); layer.innerHTML = ''; if (run) run.t0 = performance.now(); setOpen(false); return; }
            if (layer.querySelector('.ar-drawer')) { e.preventDefault(); layer.innerHTML = ''; return; }
            if (layer.querySelector('.ar-modal')) return;
            if (body.querySelector('.ar-canvas.is-linking')) return; // the design canvas uses Esc to cancel a connection
            e.preventDefault(); setOpen(false);
        });
        ar.addEventListener('click', e => {
            if (e.target.classList?.contains('ar-drawer')) { layer.innerHTML = ''; return; }
            if (arcade()) { SND?.unlock(); if (e.target.closest('button:not(:disabled)')) sfx('click'); }
            const b = e.target.closest('[data-ar]');
            if (!b || b.disabled) return;
            const a = b.dataset.ar;
            if (a === 'open') { setOpen(true); if (!run) titled ? lobby(sel) : title(); }
            if (a === 'press') { SND?.unlock(); sfx('go'); lobby(sel); }
            if (a === 'mute') { SND?.setMuted(!SND.muted); hudDraw(); }
            if (a === 'music') { SND?.unlock(); SND?.setMusic(!SND.musicOn); if (SND?.musicOn && run) startMusic(); hudDraw(); }
            if (a === 'exit') setOpen(false);
            if (a === 'map') lobby(run ? run.li : undefined);
            if (a === 'pick') pick(b);
            if (a === 'go') startLevel(+b.dataset.i);
            if (a === 'resume') resumeLevel();
            if (a === 'files') body.querySelector('.ar-tabp[data-tab="files"]') ? tab('files') : filesDrawer();
            if (a === 'close-layer') layer.innerHTML = '';
            if (a === 'relaxed') { prog.relaxed = !prog.relaxed; save(); hudDraw(); toast(prog.relaxed ? 'Relaxed mode: no timers, slow incidents.' : 'Timers are back on.'); }
            if (a === 'hint') hint();
            if (a === 'run') run?.primary?.fn?.();
            if (a === 'tab') tab(b.dataset.tab);
        });
        hud.addEventListener('input', e => { if (e.target.matches('.ar-vol')) { SND?.setVolume(e.target.value); if (SND?.muted) SND.setMuted(false); } });
        const startMusic = () => { if (arcade() && run) SND?.music(true, run.li, !!run.level.boss); };

        function teaser() {
            const r = logic.rank(prog.xp, d.ranks);
            const done = d.levels.filter(l => levelDone(l.id)).length;
            $('.ar-teaser').innerHTML = `<div class="ar-teaser-in"><div><p class="ar-eyebrow">${icon('sports_esports')}Project Arena</p>
                <h3>${esc(d.title)}</h3><p>${md(d.tagline)}</p>
                <p class="ar-teaser-stats"><span>${done} / ${d.levels.length} levels</span><span>★ ${totalStars()} / ${d.levels.length * 3}</span><span>${esc(r.name)}</span></p></div>
                <button type="button" class="ar-btn primary big" data-ar="open">${done ? 'Continue' : 'Enter the arena'} ${icon('arrow_forward')}</button></div>`;
        }

        // ----- top bar -----
        const primaryHtml = p => p ? `${icon(p.icon || 'play_arrow')}${esc(p.label)}` : '';
        function hudDraw() {
            const inLevel = !!run, ch = inLevel && run.ch != null ? run.level.challenges[run.ch] : null;
            const stars = inLevel ? logic.stars(run.hints, run.outages) : 0;
            const hintsLeft = ch && !run.solved ? (ch.hints || []).length - run.shownHints : 0;
            const p = inLevel ? run.primary : null;
            hud.innerHTML = `<div class="ar-hud-l"><span class="ar-tag">Arena</span>
                    <div class="ar-crumb">${inLevel ? `<small>Level ${run.li + 1} · ${esc(run.level.name)}${ch ? ` / ${kindOf(ch)}` : ''}</small><b>${esc(ch ? ch.title : run.level.name)}</b>` : `<small>Project Arena</small><b>${esc(d.title)}</b>`}</div></div>
                ${inLevel ? `<div class="ar-hud-c"><div class="ar-health ${run.health <= 30 ? 'low' : ''}" role="meter" aria-label="Service health" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(run.health)}">
                        ${icon('favorite')}<span class="ar-health-bar"><i style="transform:scaleX(${Math.max(0, run.health) / 100})"></i></span><b data-v="${Math.round(run.health)}">${Math.max(0, Math.round(run.health))}</b></div>
                        <span class="ar-stars" aria-label="${stars} of 3 stars">${starRow(stars)}</span>
                        ${arcade() ? `<span class="ar-score" role="status" aria-label="Score"><small>Score</small><b data-v="${run.shown}">${run.shown}</b></span><span class="ar-combo ${run.streak > 1 ? 'on' : ''}" aria-label="Combo">×${Math.max(1, run.streak)}</span>` : ''}</div>`
                    : `<div class="ar-hud-c"><span class="ar-xp">${icon('military_tech')}${esc(logic.rank(prog.xp, d.ranks).name)} · ${prog.xp} XP</span></div>`}
                <div class="ar-hud-r">
                    ${ch ? `<button type="button" class="ar-chip" data-ar="hint" ${hintsLeft ? '' : 'disabled'}>${icon('lightbulb')}<span class="ar-hide-s">Hint</span>${hintsLeft ? ' <small>−1★</small>' : ''}</button>` : ''}
                    ${ch ? `<button type="button" class="ar-btn primary ar-run" data-ar="run" ${!p || p.disabled ? 'disabled' : ''} ${p ? '' : 'hidden'}>${primaryHtml(p)}</button>` : ''}
                    ${!inLevel && body.querySelector('.is-lobby') ? `<button type="button" class="ar-btn primary ar-run" data-ar="go" data-i="${sel}">${icon('play_arrow')}Start<span class="ar-hide-s">level ${sel + 1}</span></button>` : ''}
                    ${inLevel ? `<button type="button" class="ar-chip" data-ar="map" title="Back to the map">${icon('map')}<span class="ar-hide-m">Map</span></button>` : `<button type="button" class="ar-chip" data-ar="files">${icon('description')}<span class="ar-hide-s">Files</span></button>`}
                    ${arcade() && SND ? `<span class="ar-sound"><button type="button" class="ar-chip" data-ar="mute" aria-pressed="${SND.muted}" title="${SND.muted ? 'Unmute' : 'Mute'}">${icon(SND.muted ? 'volume_off' : 'volume_up')}</button><input type="range" class="ar-vol ar-hide-m" min="0" max="1" step="0.05" value="${SND.volume}" aria-label="Volume">
                        <button type="button" class="ar-chip ${SND.musicOn ? 'is-on' : ''}" data-ar="music" aria-pressed="${SND.musicOn}" title="Music">${icon(SND.musicOn ? 'music_note' : 'music_off')}</button></span>` : ''}
                    <button type="button" class="ar-chip ${prog.relaxed ? 'is-on' : ''}" data-ar="relaxed" aria-pressed="${prog.relaxed}" title="Relaxed mode: no timers">${icon(prog.relaxed ? 'timer_off' : 'timer')}<span class="ar-hide-m">Relaxed</span></button>
                    <button type="button" class="ar-chip" data-ar="exit" title="Exit (Esc)">${icon('close')}<span class="ar-hide-m">Exit</span></button></div>`;
        }
        // the one Run/Submit button: each challenge type sets its label, icon, action and state
        function setPrimary(p) {
            if (!run) return;
            run.primary = p ? { ...(run.primary || {}), ...p } : null;
            const b = hud.querySelector('.ar-run');
            if (!b) return;
            b.hidden = !run.primary || run.primary.hidden;
            b.disabled = !run.primary || !!run.primary.disabled;
            b.innerHTML = primaryHtml(run.primary);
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
        function filesHtml(highlightFrom) {
            const f = currentFiles(), names = Object.keys(f);
            return names.length ? '<p class="ar-muted">Numbers in these files are examples from the game, not measurements.</p>' + names.map(n => `<details ${names.length < 4 ? 'open' : ''}><summary>${icon('description')}${esc(n)}</summary>${codeView(f[n], highlightFrom ? highlightFrom[n] || '' : '')}</details>`).join('')
                : '<p class="ar-muted">Files appear here as you solve challenges.</p>';
        }
        function filesDrawer() {
            layer.innerHTML = `<div class="ar-modal ar-drawer" role="dialog" aria-label="Your files"><div class="ar-drawer-in"><header><b>${icon('folder_open')}Your files</b><button type="button" class="ar-chip" data-ar="close-layer">${icon('close')}Close</button></header>${filesHtml()}</div></div>`;
            layer.querySelector('.ar-chip').focus();
        }

        // ----- title: PRESS START -----
        function title() {
            run = null; titled = true; SND?.stopMusic();
            const [, name = d.title] = d.title.split(': ');
            screen(`<div class="ar-title"><div class="ar-title-in">
                <p class="ar-eyebrow">${icon('sports_esports')}Project Arena · ${d.levels.length} levels</p>
                <h2 class="ar-title-h">${esc(name)}</h2><p class="ar-lead">${md(d.tagline)}</p>
                <button type="button" class="ar-btn primary big ar-press" data-ar="press">Press start ${icon('play_arrow')}</button></div></div>`);
            hudDraw();
            $('.ar-press').focus({ preventScroll: true });
        }

        // ----- lobby: levels rail · selected level · overview panel -----
        let sel; // selected lobby level; undefined = the next one to play
        const nextLevel = () => { const n = d.levels.findIndex((l, i) => unlocked(i) && !levelDone(l.id)); return n < 0 ? 0 : n; };
        function lobby(li = prog.resume?.li ?? nextLevel(), focusRail = false) {
            run = null; sel = li; SND?.stopMusic();
            const l = d.levels[li], r = logic.rank(prog.xp, d.ranks), act = d.levels.slice(0, li + 1).findLast(x => x.act)?.act;
            const pct = r.next ? ((prog.xp - r.at) / (r.next.xp - r.at)) : 1;
            screen(`<div class="ar-ws is-lobby">
                <aside class="ar-rail" aria-label="Levels">
                    <p class="ar-label">${icon('stairs')}${d.levels.length} levels · ★ ${totalStars()} / ${d.levels.length * 3}</p>
                    <ol class="ar-lvls">${d.levels.map((x, i) => { const p = prog.levels[x.id], open_ = unlocked(i);
                        return `${x.act ? `<li class="ar-act">${esc(x.act)}</li>` : ''}<li><button type="button" class="ar-lvl c-${x.color} ${p?.stars ? 'is-done' : ''} ${open_ ? '' : 'is-locked'}" data-ar="pick" data-i="${i}" ${i === li ? 'aria-current="true"' : ''} ${open_ ? '' : 'aria-disabled="true"'}>
                            <span class="ar-lvl-n">${icon(open_ ? x.icon : 'lock')}</span><span class="ar-lvl-t"><small>Level ${i + 1}${x.boss ? ' · boss' : ''}</small><b>${esc(x.name)}</b></span>
                            <span class="ar-lvl-s" aria-label="${p?.stars || 0} stars">${starRow(p?.stars || 0)}</span></button></li>`; }).join('')}</ol>
                </aside>
                <section class="ar-stage c-${l.color}">
                    <header class="ar-ch-head"><p class="ar-eyebrow">${icon(l.icon)}${act ? esc(act) + ' · ' : ''}Level ${li + 1} of ${d.levels.length}${l.boss ? ' · boss level' : ''}${levelDone(l.id) ? ` · ${starRow(prog.levels[l.id].stars)}` : ''}</p>
                        <h2 class="ar-lobby-h" tabindex="-1">${esc(l.name)}</h2><p class="ar-ask">${md(l.story)}</p>
                        <p class="ar-goal">${icon('flag')}<span><b>Goal</b> ${md(l.goal)}</span></p></header>
                    <ol class="ar-chcards">${l.challenges.map((c, i) => `<li style="--i:${i}"><span class="ar-chcard-ico">${icon(TYPES[c.type][1])}</span><div><small>${i + 1} · ${kindOf(c)}</small><b>${esc(c.title)}</b>
                        ${c.targets?.length ? `<div class="ar-targets">${c.targets.map(t => `<span>${md(t)}</span>`).join('')}</div>` : ''}</div></li>`).join('')}</ol>
                    ${prog.resume?.li === li ? `<div class="ar-btns"><button type="button" class="ar-btn primary big" data-ar="resume">Continue · challenge ${prog.resume.ch + 1} of ${l.challenges.length} ${icon('play_arrow')}</button>
                        <button type="button" class="ar-btn" data-ar="go" data-i="${li}">${icon('replay')}Start over</button></div>`
                    : `<button type="button" class="ar-btn primary big" data-ar="go" data-i="${li}">Start level ${li + 1} ${icon('play_arrow')}</button>`}
                    <p class="ar-label">${icon('hub')}Your service</p>
                    <div class="ar-lobby-svc">${serviceSvg(d.service, lv => levelDone(lv))}<p class="ar-muted">Every level you clear adds its parts.</p></div>
                </section>
                <aside class="ar-panel">
                    <div class="ar-tabs" role="tablist">
                        <button type="button" role="tab" data-ar="tab" data-tab="overview" aria-selected="true">Overview</button>
                        <button type="button" role="tab" data-ar="tab" data-tab="badges" aria-selected="false">Badges <small class="ar-tabn">${prog.badges.length}/${d.badges.length}</small></button>
                        <button type="button" role="tab" data-ar="tab" data-tab="files" aria-selected="false">Files <small class="ar-tabn">${Object.keys(currentFiles()).length}</small></button></div>
                    <div class="ar-tabp" data-tab="overview">
                        <p class="ar-story">${md(d.tagline)}</p>
                        <p class="ar-label">${icon('sports_esports')}How it works</p>
                        <ul class="ar-how">
                            <li>${icon('favorite')}<span><b>Health</b> Mistakes cost health. At 0 the service goes down and you retry the challenge for one star.</span></li>
                            <li>${icon('lightbulb')}<span><b>Hints</b> Each hint costs a star.</span></li>
                            <li>${icon('star')}<span><b>Stars</b> Up to 3 per level. Replay a level to beat your best.</span></li>
                            <li>${icon('bolt')}<span><b>XP</b> Stars earn XP, with a bonus for a flawless level. XP raises your rank.</span></li>
                            <li>${icon('timer_off')}<span><b>Relaxed</b> No timers and slow incidents. Toggle it in the top bar.</span></li></ul>
                        <p class="ar-label">${icon('military_tech')}${esc(r.name)}</p>
                        <div class="ar-xpbar"><i style="transform:scaleX(${pct})"></i></div>
                        <p class="ar-muted">${prog.xp} XP${r.next ? ` · ${r.next.xp - prog.xp} to ${esc(r.next.name)}` : ' · top rank'}</p></div>
                    <div class="ar-tabp" data-tab="badges" hidden><div class="ar-badges">${d.badges.map(b => { const has = prog.badges.includes(b.id);
                        return `<span class="ar-badge ${has ? 'has' : ''}">${icon(has ? b.icon : 'lock')}<b>${esc(b.name)}</b><small>${esc(b.desc)}</small></span>`; }).join('')}</div></div>
                    <div class="ar-tabp" data-tab="files" hidden>${filesHtml()}</div>
                </aside></div>`);
            hudDraw();
            (focusRail ? body.querySelector(`.ar-lvl[data-i="${li}"]`) : $('.ar-lobby-h')).focus({ preventScroll: true });
        }
        function pick(b) {
            const i = +b.dataset.i;
            if (unlocked(i)) return lobby(i, true);
            b.classList.remove('shake'); void b.offsetWidth; b.classList.add('shake'); toast(`Clear level ${i} first.`);
        }

        // ----- a level -----
        function startLevel(li, from) {
            if (!unlocked(li)) return;
            const l = d.levels[li];
            run = { li, level: l, ch: null, health: 100, hints: 0, outages: 0, mistakes: 0, levelMistakes: 0, shownHints: 0, solvedCount: 0, solved: false, newBadges: [], primary: null, score: 0, shown: 0, streak: 0 };
            if (from) RESUME.forEach(k => { if (from[k] != null) run[k] = from[k]; });
            challenge(from?.ch ?? 0);
        }
        // pick up where a reload, closed tab or trip to the map left off
        const RESUME = ['health', 'hints', 'outages', 'levelMistakes', 'score', 'streak', 'newBadges'];
        function resumeLevel() {
            const r = prog.resume, l = d.levels[r?.li];
            if (!l?.challenges[r.ch] || !unlocked(r.li)) { delete prog.resume; save(); return lobby(); }
            startLevel(r.li, r);
        }

        // ----- the workspace: rail · stage · panel -----
        function challenge(ci) {
            const ch = run.level.challenges[ci];
            Object.assign(run, { ch: ci, mistakes: 0, shownHints: 0, solved: false, primary: null });
            prog.resume = { li: run.li, ch: ci, ...Object.fromEntries(RESUME.map(k => [k, run[k]])) }; save();
            hudDraw();
            screen(`<div class="ar-ws">
                <aside class="ar-rail" aria-label="Level progress">
                    <p class="ar-label">${icon(run.level.icon)}Level ${run.li + 1} · ${esc(run.level.name)}</p>
                    <ol class="ar-steps">${run.level.challenges.map((c, i) => `<li class="${i < ci ? 'done' : i === ci ? 'now' : ''}"><span>${icon(i < ci ? 'check' : TYPES[c.type][1])}</span><div><small>${kindOf(c)}</small><b>${esc(c.title)}</b></div></li>`).join('')}</ol>
                    <p class="ar-label">${icon('hub')}Your service</p>
                    <div class="ar-rail-svc">${serviceSvg(d.service, lv => levelDone(lv))}</div>
                </aside>
                <section class="ar-stage">
                    <header class="ar-ch-head"><p class="ar-eyebrow">${icon(TYPES[ch.type][1])}${kindOf(ch)} · ${ci + 1} of ${run.level.challenges.length}</p>
                        <p class="ar-ask" tabindex="-1">${md(ch.ask)}</p>
                        ${ch.targets?.length ? `<div class="ar-targets">${ch.targets.map(t => `<span>${md(t)}</span>`).join('')}</div>` : ''}</header>
                    <div class="ar-play"></div>
                    <div class="ar-feedback" aria-live="assertive"></div>
                    <div class="ar-debrief"></div>
                </section>
                <aside class="ar-panel">
                    <div class="ar-tabs" role="tablist">
                        <button type="button" role="tab" data-ar="tab" data-tab="checks" aria-selected="true">Checks <small class="ar-tabn" data-n="checks"></small></button>
                        <button type="button" role="tab" data-ar="tab" data-tab="brief" aria-selected="false">Brief</button>
                        <button type="button" role="tab" data-ar="tab" data-tab="files" aria-selected="false">Files <small class="ar-tabn" data-n="files">${Object.keys(currentFiles()).length}</small></button></div>
                    <div class="ar-tabp" data-tab="checks"><ul class="ar-checks"></ul><p class="ar-muted ar-checks-note"></p></div>
                    <div class="ar-tabp" data-tab="brief" hidden><p class="ar-label">${icon('menu_book')}The story</p><p class="ar-story">${md(run.level.story)}</p><p class="ar-label">${icon('flag')}This challenge</p><p class="ar-story">${md(ch.ask)}</p><div class="ar-hints"></div></div>
                    <div class="ar-tabp" data-tab="files" hidden>${filesHtml(filesBefore(run.li))}</div>
                </aside></div>`);
            const A = {
                el: $('.ar-play'),
                alive: () => live() && run && run.ch === ci && !run.solved && !run.down,
                damage(n, why) {
                    if (!A.alive()) return false;
                    run.mistakes++; run.levelMistakes++;
                    if (why) feedback(why, 'bad');
                    if (arcade()) { sfx('wrong'); run.streak = 0; scoreDraw(); replay(gameEl, 'shake'); }
                    return hurt(n);
                },
                good(el) { if (arcade()) { sfx('correct'); burst(el); } },
                sfx, arcade,
                drain(n) { return A.alive() ? hurt(n, true) : false; },
                say: feedback,
                solved: () => solved(ch),
                relaxed: () => prog.relaxed,
                primary: setPrimary,
                checks: (list, note) => setChecks(list, note),
                every, onKey, paused,
            };
            RENDER[ch.type](ch, A);
            $('.ar-ask').focus({ preventScroll: true });
            run.t0 = performance.now();
            if (arcade()) { if (SND?.musicOn && !SND.playing()) startMusic(); ready(ch); }
        }
        // Arcade: "LEVEL 3 · PREDICT · READY?" then 3-2-1 GO. The overlay is a modal, so challenge keys wait for it.
        function ready(ch) {
            layer.innerHTML = `<div class="ar-modal ar-ready" role="dialog" aria-label="Get ready"><div><p class="ar-ready-l">Level ${run.li + 1} · ${esc(run.level.name)}</p>
                <p class="ar-ready-c">${esc(ch.title)}</p><p class="ar-ready-n" aria-live="assertive">Ready?</p></div></div>`;
            const n = layer.querySelector('.ar-ready-n'), my = run, steps = ['3', '2', '1', 'GO!'];
            let k = -1;
            const t = setInterval(() => {
                if (!live() || run !== my || !layer.querySelector('.ar-ready')) return clearInterval(t);
                if (paused()) return;
                if (++k < steps.length) { n.textContent = steps[k]; replay(n, 'pop'); sfx(k < 3 ? 'beep' : 'go'); return; }
                clearInterval(t); layer.innerHTML = ''; run.t0 = performance.now(); $('.ar-ask')?.focus({ preventScroll: true });
            }, reduced() ? 450 : 700);
            screenCleanup.push(() => clearInterval(t));
        }
        const replay = (el, cls) => { if (!el || reduced()) return; el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };
        function scoreDraw() {
            if (!run) return;
            const b = hud.querySelector('.ar-score b'), c = hud.querySelector('.ar-combo');
            if (b) roll(b, run.score);
            run.shown = run.score;
            if (c) { const m = Math.max(1, run.streak); c.textContent = '×' + m; c.classList.toggle('on', m > 1); if (m > 1) replay(c, 'pop'); }
        }
        // a short burst of pixels from an element (Arcade, correct answers)
        function burst(el) {
            if (!arcade() || reduced() || !el?.isConnected) return;
            const r = el.getBoundingClientRect(), g = gameEl.getBoundingClientRect();
            const b = document.createElement('div');
            b.className = 'ar-burst'; b.setAttribute('aria-hidden', 'true');
            b.style.left = `${r.left + r.width / 2 - g.left}px`; b.style.top = `${r.top + r.height / 2 - g.top}px`;
            b.innerHTML = Array.from({ length: 20 }, (_, i) => { const a = (i / 20) * Math.PI * 2 + Math.random() * 0.3, dist = 46 + Math.random() * 54;
                return `<i style="--x:${(Math.cos(a) * dist).toFixed(0)}px;--y:${(Math.sin(a) * dist).toFixed(0)}px;--c:${['#a3e635', '#22d3ee', '#f0abfc'][i % 3]}"></i>`; }).join('');
            gameEl.append(b);
            setTimeout(() => b.remove(), 800);
        }
        function tab(name) {
            body.querySelectorAll('.ar-tabs [role=tab]').forEach(t => t.setAttribute('aria-selected', t.dataset.tab === name));
            body.querySelectorAll('.ar-tabp').forEach(p => { p.hidden = p.dataset.tab !== name; });
        }
        // live checklist in the right panel: ok true = passed, false = failed, null = not tested yet
        function setChecks(list, note = '') {
            const ul = body.querySelector('.ar-checks');
            if (!ul) return;
            const prev = [...ul.children].map(li => li.className);
            ul.innerHTML = list.map((c, i) => { const st = c.ok === true ? 'ok' : c.ok === false ? 'bad' : '';
                return `<li class="${st}${prev[i] !== undefined && prev[i] !== st && st ? ' flip' : ''}">${icon(c.ok === true ? 'check_circle' : c.ok === false ? 'cancel' : 'radio_button_unchecked')}<span>${md(c.label)}${c.ok === false && c.msg ? `<small>${md(c.msg)}</small>` : ''}</span></li>`; }).join('');
            const n = list.filter(c => c.ok === true).length;
            const tn = body.querySelector('[data-n="checks"]'); if (tn) tn.textContent = `${n}/${list.length}`;
            body.querySelector('.ar-checks-note').textContent = note;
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
                bar.classList.toggle('ticking', quiet);
                bar.querySelector('i').style.transform = `scaleX(${run.health / 100})`;
                quiet ? (bar.querySelector('b').textContent = Math.round(run.health), bar.querySelector('b').dataset.v = run.health) : roll(bar.querySelector('b'), Math.round(run.health));
                bar.setAttribute('aria-valuenow', Math.round(run.health));
                bar.classList.toggle('low', run.health <= 30);
                if (!quiet) { bar.classList.remove('hit'); void bar.offsetWidth; bar.classList.add('hit'); gameEl.classList.remove('flash'); void gameEl.offsetWidth; gameEl.classList.add('flash'); }
            }
            if (run.health <= 0) { outage(); return false; }
            return true;
        }
        function outage() {
            run.down = true;
            setPrimary({ disabled: true });
            if (arcade()) {
                SND?.stopMusic(); sfx('gameover');
                layer.innerHTML = `<div class="ar-modal ar-outage ar-gameover" role="alertdialog" aria-label="Game over"><div>
                    <h2>Game over</h2><p>Health hit 0: users are getting errors.</p>
                    <p class="ar-cont">Continue? <b aria-live="polite">10</b></p><p class="ar-muted">Continuing restarts this challenge with full health and costs one star.</p>
                    <button type="button" class="ar-btn primary" id="ar-retry">${icon('restart_alt')}Continue</button>
                    <button type="button" class="ar-link" data-ar="map">Back to the map</button></div></div>`;
                let left = 10; const my = run, cnt = layer.querySelector('.ar-cont b');
                const t = setInterval(() => {
                    if (!live() || run !== my || !layer.querySelector('.ar-gameover')) return clearInterval(t);
                    if (paused()) return;
                    cnt.textContent = --left; replay(cnt, 'pop');
                    if (left <= 0) { clearInterval(t); lobby(my.li); }
                }, 1000);
                screenCleanup.push(() => clearInterval(t));
            } else layer.innerHTML = `<div class="ar-modal ar-outage" role="alertdialog" aria-label="Service down"><div>${icon('power_off', 'big')}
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
            $('.ar-hints').innerHTML = `<p class="ar-label">${icon('lightbulb')}Hints</p>` + ch.hints.slice(0, run.shownHints).map(h => `<p class="ar-hint">${md(h)}</p>`).join('');
            hudDraw();
            tab('brief');
        }

        function solved(ch) {
            if (run.solved) return;
            const before = Object.assign(filesBefore(run.li), ...run.level.challenges.slice(0, run.ch).map(c => c.files || {}));
            run.solved = true; run.solvedCount = run.ch + 1;
            const flawless = run.mistakes === 0;
            if (flawless && ch.badge && !prog.badges.includes(ch.badge)) { prog.badges.push(ch.badge); run.newBadges.push(ch.badge); save(); }
            const last = run.ch === run.level.challenges.length - 1;
            const next = () => last ? complete() : challenge(run.ch + 1);
            const sc = arcade() ? logic.arcadeScore((performance.now() - run.t0) / 1000, flawless, run.streak) : null;
            if (sc) { run.score += sc.points; run.streak = sc.streak; }
            run.primary = { label: last ? 'Finish level' : 'Next challenge', icon: 'arrow_forward', fn: next };
            hudDraw();
            const fp = body.querySelector('.ar-tabp[data-tab="files"]'); if (fp) fp.innerHTML = filesHtml(filesBefore(run.li));
            const fn = body.querySelector('[data-n="files"]'); if (fn) { fn.textContent = Object.keys(currentFiles()).length; fn.classList.add('bump'); }
            body.querySelector('.ar-steps li.now')?.classList.add('done');
            const changed = Object.keys(ch.files || {});
            const db = $('.ar-debrief');
            if (sc) { scoreDraw(); sfx('correct'); if (sc.mult > 1) setTimeout(() => sfx('combo'), 260); burst(hud.querySelector('.ar-run')); }
            db.innerHTML = `<div class="ar-solved">${sc ? `<p class="ar-points">+${sc.points} <small>100 + ${sc.bonus} time bonus${sc.mult > 1 ? ` · combo ×${sc.mult}` : ''}</small></p>` : ''}<p class="ar-solved-h">${icon('check_circle')}Solved${flawless ? ' <span class="ar-pill">flawless</span>' : ''}${flawless && ch.badge ? ` <span class="ar-pill gold">${icon(badge(ch.badge).icon)}${esc(badge(ch.badge).name)}</span>` : ''}</p>
                <p>${md(ch.learn)}</p>
                ${changed.length ? `<p class="ar-label">${icon('edit_document')}Files changed</p>${changed.map(n => `<details ${changed.length < 3 ? 'open' : ''}><summary>${esc(n)}</summary>${codeView(ch.files[n], before[n] || '')}</details>`).join('')}` : ''}
                <button type="button" class="ar-btn primary big" id="ar-next">${last ? 'Finish level' : 'Next challenge'} ${icon('arrow_forward')}</button></div>`;
            db.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
            const nb = $('#ar-next');
            nb.focus({ preventScroll: true });
            nb.onclick = next;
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
            delete prog.resume;
            save();
            const last = run.li === d.levels.length - 1, li = run.li, newBadges = run.newBadges, score = arcade() ? run.score : null;
            const hs = store.get(HSKEY, {}), board = hs[l.id] || [], high = score != null && logic.isHigh(board, score);
            SND?.stopMusic();
            const fresh = firstClear ? d.service.parts.filter(p => p.level === l.id).map(p => p.id) : [];
            run = null; hudDraw();
            screen(`<div class="ar-done"><div class="ar-done-in">
                <p class="ar-eyebrow">${icon('flag')}Level ${li + 1} cleared</p>
                <div class="ar-bigstars" aria-label="${stars} of 3 stars">${starRow(stars)}</div>
                <h2>${esc(l.done || l.name)}</h2>
                <p class="ar-xpgain">+<b data-v="0">0</b> XP${flawless ? ' · flawless bonus' : ''}${gained === 0 ? ' · beat your best stars to earn more' : ''}</p>
                ${score != null ? `<section class="ar-hs" aria-label="High scores"><p class="ar-hs-score">Score <b data-v="0">0</b></p>
                    ${high ? `<form class="ar-hs-form"><label>New high score! Your initials <input maxlength="3" autocomplete="off" spellcheck="false" aria-label="Your initials" value="${esc(prog.initials || '')}"></label><button type="submit" class="ar-btn primary">Save</button></form>` : ''}
                    <ol class="ar-hs-list">${hsRows(board)}</ol></section>` : ''}
                ${newBadges.length ? `<div class="ar-newbadges">${newBadges.map((id, i) => `<span class="ar-badge has pop" style="--i:${i}">${icon(badge(id).icon)}<b>${esc(badge(id).name)}</b><small>${esc(badge(id).desc)}</small></span>`).join('')}</div>` : ''}
                ${fresh.length ? `<p class="ar-label">${icon('add_box')}Added to your service</p>${serviceSvg(d.service, lv => levelDone(lv), fresh)}` : ''}
                <div class="ar-btns">${last ? `<button type="button" class="ar-btn primary big" data-ar="map">${icon('map')}Back to the map</button>`
                    : `<button type="button" class="ar-btn primary big" data-ar="go" data-i="${li + 1}">Level ${li + 2}: ${esc(d.levels[li + 1].name)} ${icon('arrow_forward')}</button>`}
                    <button type="button" class="ar-btn" data-ar="go" data-i="${li}">${icon('replay')}Replay for ${stars < 3 ? 'more stars' : 'fun'}</button>
                    ${last ? '' : `<button type="button" class="ar-link" data-ar="map">Back to the map</button>`}</div>
                ${last ? `<p class="ar-lead">${md(d.outro)}</p>` : ''}
</div></div>`);
            (body.querySelector('.ar-hs-form input') || body.querySelector('.ar-btns .ar-btn')).focus({ preventScroll: true });
            if (score != null) {
                sfx('fanfare');
                setTimeout(() => roll(body.querySelector('.ar-hs-score b'), score, v => Math.round(v), 900), 450);
                const f = body.querySelector('.ar-hs-form');
                if (f) f.onsubmit = e => {
                    e.preventDefault();
                    const n = f.querySelector('input').value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 3) || 'YOU';
                    prog.initials = n; save();
                    const all = store.get(HSKEY, {}), entry = { n, s: score, t: Date.now() };
                    all[l.id] = logic.addHigh(all[l.id] || [], entry); store.set(HSKEY, all);
                    body.querySelector('.ar-hs-list').innerHTML = hsRows(all[l.id], entry.t);
                    f.remove(); toast('High score saved.');
                };
            }
            setTimeout(() => roll(body.querySelector('.ar-xpgain b'), gained, v => Math.round(v), 900), 450);
            celebrate(last ? 'Arena clear' : stars === 3 ? 'Perfect' : 'Level clear');
        }
        const hsRows = (list, mine) => list.length ? list.map((e, i) => `<li class="${e.t === mine ? 'me' : ''}"><span>${i + 1}</span><b>${esc(e.n)}</b><em>${e.s}</em></li>`).join('')
            : '<li class="ar-muted">No high scores yet.</li>';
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

        // ---------- the nine challenge types ----------
        const RENDER = {
            command(ch, A) {
                const picks = {}, slots = logic.slots(ch);
                slots.forEach(s => { picks[s.id] = 0; });
                const checks = tested => A.checks(slots.map(s => ({ label: s.check || s.label, ok: tested ? !s.options[picks[s.id]].fail : null })), tested ? '' : 'Checks run when you press Run.');
                A.el.innerHTML = `<div class="ar-term"><div class="ar-term-bar"><i></i><i></i><i></i><span>${esc(ch.shell || 'zsh — ~/project')}</span></div>
                    <div class="ar-term-cmd">${ch.lines.map(line => `<div class="ar-cmdline"><span class="ar-prompt">$</span><span class="ar-cmdtext">${line.map(p => typeof p === 'string' ? `<span>${esc(p)}</span>`
                        : `<label class="ar-slot"><span class="sr-only">${esc(p.label || p.id)}</span><select data-slot="${esc(p.id)}">${p.options.map((o, i) => `<option value="${i}">${esc(o.label || o.v)}</option>`).join('')}</select>${icon('unfold_more')}</label>`).join('')}</span></div>`).join('')}</div>
                    <div class="ar-term-out" aria-live="polite"><span class="ar-muted">Pick each highlighted part, then press Run.</span></div></div>`;
                checks(false);
                A.el.querySelectorAll('select').forEach(s => s.addEventListener('change', () => { picks[s.dataset.slot] = +s.value; s.closest('.ar-slot').classList.remove('bad'); }));
                const out = A.el.querySelector('.ar-term-out');
                A.primary({ label: 'Run', icon: 'play_arrow', fn: go });
                async function go() {
                    A.primary({ disabled: true }); out.innerHTML = '';
                    const fail = logic.commandFail(ch, picks);
                    const lines = fail ? (fail.option.out || ['error']) : ch.success;
                    for (const [i, line] of lines.entries()) {
                        if (!A.alive()) return;
                        out.insertAdjacentHTML('beforeend', `<div class="${fail && i === lines.length - 1 ? 'err' : !fail && i === lines.length - 1 ? 'ok' : ''}">${esc(line)}</div>`);
                        await sleep(reduced() ? 0 : 240);
                    }
                    checks(true);
                    if (fail) {
                        A.el.querySelector(`select[data-slot="${CSS.escape(fail.slot.id)}"]`).closest('.ar-slot').classList.add('bad');
                        if (A.damage(ch.damage ?? 15, fail.option.fail)) A.primary({ disabled: false });
                    } else { A.say('It works.', 'good'); A.el.querySelectorAll('select').forEach(s => { s.disabled = true; }); A.solved(); }
                }
            },

            spot(ch, A) {
                const lines = ch.code.split('\n'), found = new Set();
                const checks = () => A.checks(ch.bugs.map((b, i) => ({ label: found.has(b.line) ? `Line ${b.line}: found` : `Problem ${i + 1} of ${ch.bugs.length}`, ok: found.has(b.line) || null })), 'Click a line in the editor to flag it.');
                A.el.innerHTML = `<div class="ar-editor"><div class="ar-term-bar"><i></i><i></i><i></i><span>${esc(ch.file)}</span><em class="ar-count">0 / ${ch.bugs.length} found</em></div>
                    <ol class="ar-lines">${lines.map((l, i) => `<li><button type="button" class="ar-line" data-n="${i + 1}"><span class="ar-ln">${i + 1}</span><code>${esc(l) || ' '}</code></button><div class="ar-line-note" hidden></div></li>`).join('')}</ol></div>`;
                checks();
                A.primary(null);
                A.el.querySelector('.ar-lines').addEventListener('click', e => {
                    const b = e.target.closest('.ar-line');
                    if (!b || b.disabled || !A.alive()) return;
                    const n = +b.dataset.n, bug = ch.bugs.find(x => x.line === n), note = b.nextElementSibling;
                    if (bug) {
                        found.add(n); b.classList.add('is-bug'); b.disabled = true;
                        note.hidden = false; note.className = 'ar-line-note good'; note.innerHTML = md(bug.why);
                        A.el.querySelector('.ar-count').textContent = `${found.size} / ${ch.bugs.length} found`;
                        checks();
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
                const checks = tested => A.checks(ch.checks.map(c => ({ label: c.label, ok: tested ? c.steps.every(i => slots[i] === ch.answer[i]) : null })), tested ? '' : 'Checks run on the 20 test photos.');
                const chip = (id, where) => { const b = B(id); return `<button type="button" class="ar-block" data-id="${esc(id)}" data-from="${where}">${icon(b.icon || 'widgets')}<span><b>${esc(b.label)}</b>${b.sub ? `<small>${esc(b.sub)}</small>` : ''}</span></button>`; };
                const draw = () => {
                    A.el.innerHTML = `<p class="ar-label">${icon('inventory')}Building blocks <span class="ar-muted">· click to add, or drag onto a step</span></p>
                        <div class="ar-pool" data-drop="pool">${pool.map(id => chip(id, 'pool')).join('') || '<span class="ar-muted">All placed.</span>'}</div>
                        <p class="ar-label">${icon('account_tree')}Your pipeline <span class="ar-muted">· ${esc(ch.flow || 'photo in → labels out')} · click a block to take it out</span></p>
                        <ol class="ar-pipe">${slots.map((id, i) => `<li class="ar-pslot ${id ? 'full' : ''}" data-drop="slot" data-i="${i}"><span class="ar-pn">${i + 1}</span>${id ? chip(id, 'slot') : '<span class="ar-empty">empty</span>'}</li>`).join('')}</ol>
                        <div class="ar-result"></div>
                        <div class="ar-actions"><button type="button" class="ar-btn" id="ar-clear">${icon('restart_alt')}Clear</button></div>`;
                    A.el.querySelector('#ar-clear').onclick = () => { pool = [...pool, ...slots.filter(Boolean)]; slots.fill(null); draw(); };
                    A.primary({ disabled: !slots.every(Boolean) });
                };
                const place = (id, i) => { // into slot i (or the first empty one); a block already there goes back to the pool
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
                A.primary({ label: ch.runLabel || `Run ${ch.photos || 20} test photos`, icon: 'play_arrow', fn: runIt });
                checks(false);
                async function runIt() {
                    A.primary({ disabled: true });
                    const res = logic.pipelineCheck(ch, slots), stop = res.ok ? n : res.at;
                    const steps = A.el.querySelectorAll('.ar-pslot');
                    for (let i = 0; i <= Math.min(stop, n - 1); i++) { if (!A.alive()) return; steps[i].classList.add(i === stop ? 'bad' : 'pass'); await sleep(reduced() ? 0 : 150); }
                    const out = A.el.querySelector('.ar-result');
                    const good = Math.round(((parseFloat(res.ok ? ch.metric.ok : res.metric) || 0) / 100) * (ch.photos || 20));
                    out.innerHTML = `<div class="ar-metric ${res.ok ? 'ok' : 'bad'}"><span>${esc(ch.metric.label)}</span><b>${esc(res.metric)}</b></div>
                        <div class="ar-photos" aria-hidden="true">${Array.from({ length: ch.photos || 20 }, (_, i) => `<i class="${i < good ? 'ok' : 'bad'}" style="--i:${i}"></i>`).join('')}</div>`;
                    checks(true);
                    if (res.ok) { A.say('Same answers as the notebook.', 'good'); A.el.querySelectorAll('.ar-block, #ar-clear').forEach(x => { x.disabled = true; }); A.solved(); }
                    else if (A.damage(ch.damage ?? 12, `Step ${res.at + 1}: ${res.msg}`)) setTimeout(() => { if (A.alive()) { steps.forEach(s => s.classList.remove('pass', 'bad')); A.primary({ disabled: false }); } }, 1200);
                }
                draw();
            },

            dockerfile(ch, A) {
                const ids = ch.lines.map(l => l.id);
                let order = shuffle(ids, o => o.join() === ids.join() || logic.dockerBuild(ch, o).ok);
                const L = id => ch.lines.find(l => l.id === id);
                const checks = r => A.checks([
                    { label: 'It builds', ok: r ? !r.error : null, msg: r?.error?.msg },
                    { label: `Rebuild after editing \`${ch.edit}\` under ${ch.target} s`, ok: r ? (r.error ? false : r.ok) : null, msg: r && !r.error ? `${fmtTime(r.rebuild)} per edit.` : '' },
                ], r ? '' : 'Checks run when you build.');
                const draw = () => {
                    A.el.innerHTML = `<div class="ar-editor"><div class="ar-term-bar"><i></i><i></i><i></i><span>Dockerfile</span><em class="ar-count">drag a line, or use ▲▼</em></div>
                        <ol class="ar-dlines">${order.map((id, i) => `<li class="ar-dline" data-drop="line" data-id="${esc(id)}"><span class="ar-grip" aria-hidden="true">${icon('drag_indicator')}</span><span class="ar-ln">${i + 1}</span><code>${esc(L(id).text)}</code>
                            <span class="ar-move"><button type="button" data-mv="-1" aria-label="Move line ${i + 1} up" ${i ? '' : 'disabled'}>${icon('keyboard_arrow_up')}</button><button type="button" data-mv="1" aria-label="Move line ${i + 1} down" ${i < order.length - 1 ? '' : 'disabled'}>${icon('keyboard_arrow_down')}</button></span></li>`).join('')}</ol></div>
                        <div class="ar-build" aria-live="polite"></div>`;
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
                A.primary({ label: 'docker build', icon: 'construction', fn: build });
                checks(null);
                async function build() {
                    A.primary({ disabled: true });
                    const r = logic.dockerBuild(ch, order), out = A.el.querySelector('.ar-build');
                    const row = html => { out.insertAdjacentHTML('beforeend', html); out.scrollTop = out.scrollHeight; };
                    const wait = () => sleep(reduced() ? 0 : 120);
                    out.innerHTML = '';
                    if (r.error) {
                        for (let i = 0; i <= r.error.at; i++) { row(`<div>Step ${i + 1}/${order.length} : ${esc(L(order[i]).text)}</div>`); await wait(); }
                        row(`<div class="err">${esc(r.error.msg)}</div>`);
                        checks(r);
                        if (A.damage(ch.damage ?? 12, `The build failed at step ${r.error.at + 1}. ${r.error.msg}`)) A.primary({ disabled: false });
                        return;
                    }
                    row(`<div class="hd">${icon('construction')}Build 1 · fresh <b>${fmtTime(r.first)}</b></div>`);
                    for (const [i, s] of r.steps.entries()) { if (!A.alive()) return; row(`<div>Step ${i + 1}/${r.steps.length} : ${esc(s.text)} <span class="t">${s.t ? fmtTime(s.t) : ''}</span></div>`); await wait(); }
                    row(`<div class="hd">${icon('edit')}You edit <code>${esc(ch.edit)}</code> and rebuild</div>`);
                    for (const [i, s] of r.steps.entries()) { if (!A.alive()) return; row(`<div class="${s.cached ? 'cache' : s.t >= 5 ? 'slow' : 'run'}">Step ${i + 1}/${r.steps.length} : ${s.cached ? '---> Using cache' : `---> Running ${s.t ? fmtTime(s.t) : ''}`} <span class="t">${esc(s.text.slice(0, 34))}${s.text.length > 34 ? '…' : ''}</span></div>`); await wait(); }
                    row(`<div class="total ${r.ok ? 'ok' : 'bad'}">Rebuild: <b>${fmtTime(r.rebuild)}</b> · goal under ${ch.target} s</div>`);
                    checks(r);
                    if (r.ok) { A.say(`Code edits now rebuild in ${fmtTime(r.rebuild)}.`, 'good'); A.el.querySelectorAll('.ar-move button').forEach(x => { x.disabled = true; }); A.solved(); }
                    else if (A.damage(ch.damage ?? 12, `${fmtTime(r.rebuild)} per edit: editing \`${ch.edit}\` re-ran ${r.slow.map(s => `\`${s.text.slice(0, 28)}…\``).join(' and ')}. Steps that rarely change belong above the line that copies your code.`)) A.primary({ disabled: false });
                }
                draw();
            },

            conveyor(ch, A) {
                let i = 0, right = 0, left = 0, busy = false, started = false;
                const picks = [], total = ch.items.length, secs = ch.seconds || 8, need = Math.ceil((ch.pass ?? 0.75) * total);
                const checks = () => A.checks([
                    { label: `Stamp all ${total} uploads`, ok: picks.length === total ? true : null },
                    { label: `At least ${need} right`, ok: picks.length - right > total - need ? false : right >= need ? true : null, msg: 'Too many wrong stamps for this run.' },
                ], `${right} right so far · ${picks.length - right} wrong`);
                A.el.innerHTML = `<div class="ar-belt-wrap"><div class="ar-belt-top"><span>${icon('inbox')}<b class="ar-left">${total}</b> in the queue</span><span>${icon('check')}<b class="ar-right">0</b> correct</span></div>
                    <div class="ar-belt"><div class="ar-belt-track" aria-hidden="true"></div><div class="ar-item-slot" aria-live="polite"><p class="ar-muted">Press <b>Start the belt</b> in the top bar.</p></div></div>
                    <div class="ar-timer"><i></i></div>
                    <div class="ar-stamps">${ch.stamps.map((s, k) => `<button type="button" class="ar-stamp" data-v="${esc(s.v)}" disabled><kbd>${k + 1}</kbd><b>${esc(s.label)}</b><small>${esc(s.sub || '')}</small></button>`).join('')}</div>
                    <p class="ar-muted ar-note">${icon('keyboard')}Keys 1–${ch.stamps.length} work too. ${prog.relaxed ? 'Relaxed mode: no timer.' : `${secs} s per upload.`}</p></div>`;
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
                    picks.push({ it, v }); A.sfx('stamp');
                    const card = slotEl.querySelector('.ar-item');
                    card.insertAdjacentHTML('beforeend', `<span class="ar-stamped ${ok ? 'ok' : 'bad'}">${esc(v || 'timeout')}</span>`);
                    if (ok) { right++; roll(A.el.querySelector('.ar-right'), right); A.say(`${it.name}: ${it.answer}. ${it.why}`, 'good'); A.good(card); }
                    else if (!A.damage(ch.damage ?? 8, `${it.name} should get **${it.answer}**${v ? `, not ${v}` : ' (time ran out)'}. ${it.why}`)) return;
                    roll(A.el.querySelector('.ar-left'), total - i - 1);
                    checks();
                    setTimeout(() => {
                        if (!A.alive()) return;
                        card.classList.add('away');
                        setTimeout(() => { if (!A.alive()) return; i++; i < total ? show() : finish(); }, reduced() ? 0 : 220);
                    }, ok ? 650 : (prog.relaxed ? 2600 : 1900));
                };
                const finish = () => {
                    started = false;
                    slotEl.innerHTML = `<table class="ar-sum"><thead><tr><th>Upload</th><th>You</th><th>Right</th></tr></thead><tbody>${picks.map(p => `<tr class="${p.v === p.it.answer ? 'ok' : 'bad'}"><td>${esc(p.it.name)}</td><td>${esc(p.v || '—')}</td><td>${esc(p.it.answer)}</td></tr>`).join('')}</tbody></table>`;
                    checks();
                    if (right >= need) { A.say(`${right} of ${total} stamped right.`, 'good'); A.solved(); }
                    else { A.say(`${right} of ${total}: the belt jams below ${need}. Read the reasons, then run it again.`, 'bad'); A.primary({ label: 'Run the belt again', icon: 'restart_alt', hidden: false, disabled: false, fn: start }); }
                };
                function start() {
                    i = 0; right = 0; picks.length = 0;
                    A.el.querySelector('.ar-right').textContent = 0; A.el.querySelector('.ar-left').textContent = total;
                    A.primary({ hidden: true }); started = true; checks(); show();
                }
                stamps.forEach(s => s.addEventListener('click', () => decide(s.dataset.v)));
                A.onKey(e => { const k = +e.key; if (k >= 1 && k <= ch.stamps.length && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); decide(ch.stamps[k - 1].v); } });
                A.primary({ label: 'Start the belt', icon: 'play_arrow', fn: start });
                checks();
                A.every(100, () => {
                    if (!started || busy || !A.alive()) return;
                    if (prog.relaxed) { bar.style.transform = 'scaleX(1)'; return; }
                    left -= 0.1;
                    bar.style.transform = `scaleX(${Math.max(0, left / secs)})`;
                    bar.parentElement.classList.toggle('low', left < secs * 0.3);
                    if (left <= 0) decide('');
                });
            },

            pack(ch, A) {
                const st = { groups: Object.fromEntries(ch.groups.map(g => [g.id, 0])), zones: Object.fromEntries(ch.items.map(it => [it.id, 'image'])) };
                const gb = v => v >= 1 ? `${v.toFixed(2)} GB` : v >= 0.001 ? `${Math.round(v * 1000)} MB` : '< 1 MB';
                const item = it => `<button type="button" class="ar-pitem ${it.secret ? 'secret' : ''}" data-id="${esc(it.id)}">${icon(it.icon || 'folder')}<span><b>${esc(it.label)}</b><small>${gb(it.size)}</small></span>${icon('swap_horiz', 'ar-swap')}</button>`;
                const draw = () => {
                    const size = logic.packSize(ch, st), max = Math.max(size, ch.target) * 1.08;
                    const secret = ch.items.some(it => it.secret && st.zones[it.id] === 'image');
                    A.el.innerHTML = `<div class="ar-groups">${ch.groups.map(g => `<div class="ar-group" role="radiogroup" aria-label="${esc(g.label)}"><p class="ar-label">${esc(g.label)}</p><div class="ar-seg">${g.options.map((o, k) =>
                            `<button type="button" role="radio" aria-checked="${st.groups[g.id] === k}" data-g="${esc(g.id)}" data-k="${k}"><b>${esc(o.v)}</b><small>${o.size ? gb(o.size) : 'no size change'}</small></button>`).join('')}</div></div>`).join('')}</div>
                        <div class="ar-meter ${size > ch.target ? 'over' : 'ok'}"><div class="ar-meter-top"><span>Image size</span><b class="ar-size">${gb(size)}</b><span class="ar-muted">budget ${ch.target} GB</span>${secret ? `<span class="ar-alarm">${icon('key')}secret inside</span>` : ''}</div>
                            <div class="ar-meter-bar"><i style="transform:scaleX(${size / max})"></i><em style="left:${(ch.target / max) * 100}%"></em></div></div>
                        <div class="ar-zones"><div class="ar-zone" data-drop="image"><p class="ar-label">${icon('deployed_code')}In the image</p>${ch.items.filter(it => st.zones[it.id] === 'image').map(item).join('') || '<span class="ar-muted">empty</span>'}</div>
                            <div class="ar-zone ignore" data-drop="ignore"><p class="ar-label">${icon('block')}.dockerignore</p>${ch.items.filter(it => st.zones[it.id] === 'ignore').map(item).join('') || '<span class="ar-muted">Click or drag files here to keep them out.</span>'}</div></div>`;
                    A.checks(logic.packChecks(ch, st).map(c => ({ ...c, msg: '' })), 'Live: these update as you pack.');
                };
                A.el.addEventListener('click', e => {
                    if (A.el.dataset.dragged || !A.alive()) return;
                    const g = e.target.closest('[data-g]'), it = e.target.closest('.ar-pitem');
                    if (g) { st.groups[g.dataset.g] = +g.dataset.k; draw(); A.el.querySelector(`[data-g="${CSS.escape(g.dataset.g)}"][data-k="${g.dataset.k}"]`).focus(); }
                    if (it) { const id = it.dataset.id; st.zones[id] = st.zones[id] === 'image' ? 'ignore' : 'image'; draw(); A.el.querySelector(`.ar-pitem[data-id="${CSS.escape(id)}"]`)?.focus(); }
                });
                dragSort(A.el, '.ar-pitem', (it, zone) => { if (A.alive() && (zone.dataset.drop === 'image' || zone.dataset.drop === 'ignore')) { st.zones[it.dataset.id] = zone.dataset.drop; draw(); } });
                A.primary({ label: 'Ship the image', icon: 'rocket_launch', fn: () => {
                    const r = logic.packCheck(ch, st);
                    if (r.ok) { A.say(`Shipped: ${gb(r.size)}, no secrets, not root.`, 'good'); A.el.querySelectorAll('button').forEach(x => { x.disabled = true; }); A.solved(); }
                    else A.damage(ch.damage ?? 12, r.msg);
                } });
                draw();
            },

            tune(ch, A) {
                const p = Object.fromEntries(ch.params.map(x => [x.id, x.value]));
                const hist = [];
                let t = 0, running = false, green = 0, red = 0, lastP95 = null;
                const checks = () => { const r = logic.tuneModel(ch, p, 1); A.checks([
                    { label: `Memory under ${ch.ram} GB`, ok: !r.oom, msg: `${r.mem.toFixed(1)} GB with ${p.workers} workers.` },
                    { label: `p95 under ${ch.slo.p95} ms at peak`, ok: lastP95 == null ? null : lastP95 <= ch.slo.p95 },
                    { label: `Stable for ${ch.hold} s`, ok: green >= ch.hold ? true : null },
                ], 'Live: memory updates as you move the sliders.'); };
                A.el.innerHTML = `<div class="ar-tune"><div class="ar-knobs">${ch.params.map(x => `<label class="ar-knob"><span>${esc(x.label)}</span><b data-v="${esc(x.id)}">${x.value}</b>
                        <input type="range" min="${x.min}" max="${x.max}" step="1" value="${x.value}" data-p="${esc(x.id)}"></label>`).join('')}
                        <p class="ar-muted">${icon('dns')}VM: ${ch.vcpu} vCPU · ${ch.ram} GB RAM · traffic ramps to ${ch.traffic.to} req/s</p></div>
                    <div class="ar-charts">
                        <div class="ar-chart"><div class="ar-chart-h"><span>p95 latency</span><b class="ar-p95">—</b><em>SLO ${ch.slo.p95} ms</em></div><svg viewBox="0 0 300 80" preserveAspectRatio="none"><line class="lim" x1="0" x2="300"/><polyline class="ln p95"/></svg></div>
                        <div class="ar-chart"><div class="ar-chart-h"><span>Memory</span><b class="ar-mem">—</b><em>RAM ${ch.ram} GB</em></div><svg viewBox="0 0 300 80" preserveAspectRatio="none"><line class="lim" x1="0" x2="300"/><polyline class="ln mem"/></svg></div>
                        <div class="ar-hold"><span>${icon('verified')}Stable</span><div class="ar-meter-bar"><i style="transform:scaleX(0)"></i></div><b class="ar-hold-n">0 / ${ch.hold} s</b></div>
                        <p class="ar-muted ar-rps">${icon('speed')}idle</p>
                    </div></div>`;
                const yP = v => 80 - Math.min(1, v / (ch.slo.p95 * 2.2)) * 76, yM = v => 80 - Math.min(1, v / (ch.ram * 1.3)) * 76;
                const [limP, limM] = A.el.querySelectorAll('.ar-chart svg .lim');
                limP.setAttribute('y1', yP(ch.slo.p95)); limP.setAttribute('y2', yP(ch.slo.p95)); limM.setAttribute('y1', yM(ch.ram)); limM.setAttribute('y2', yM(ch.ram));
                A.el.querySelectorAll('input[type=range]').forEach(r => r.addEventListener('input', () => {
                    p[r.dataset.p] = +r.value; A.el.querySelector(`[data-v="${CSS.escape(r.dataset.p)}"]`).textContent = r.value;
                    green = 0; lastP95 = null; checks();
                    if (running && logic.tuneModel(ch, p, 1).oom) crash();
                }));
                function crash() {
                    running = false;
                    const r = logic.tuneModel(ch, p, 1);
                    A.primary({ label: 'Restart load test', icon: 'restart_alt', disabled: false });
                    A.el.querySelector('.ar-mem').textContent = `${r.mem.toFixed(1)} GB`;
                    A.damage(ch.damage ?? 15, `**OOM-killed.** ${p.workers} workers × ${ch.model.memPerWorker} GB + ${ch.model.baseMem} GB = ${r.mem.toFixed(1)} GB, more than the VM's ${ch.ram} GB. Each worker loads its own copy of the model.`);
                }
                A.primary({ label: 'Start load test', icon: 'play_arrow', fn: () => {
                    hist.length = 0; t = 0; green = 0; red = 0; lastP95 = null;
                    if (logic.tuneModel(ch, p, 1).oom) return crash();
                    running = true; A.primary({ label: 'Running…', icon: 'hourglass_top', disabled: true }); A.say('');
                } });
                checks();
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
                    const ok = p95 <= ch.slo.p95, peak = t >= ch.traffic.rampSec;
                    if (peak) lastP95 = p95;
                    if (peak && ok) green += 0.25; else if (peak) green = 0;
                    red = ok ? 0 : red + 0.25;
                    A.el.querySelector('.ar-hold i').style.transform = `scaleX(${Math.min(1, green / ch.hold)})`;
                    A.el.querySelector('.ar-hold-n').textContent = `${Math.floor(green)} / ${ch.hold} s`;
                    checks();
                    if (red >= 6) { red = 0; if (!A.damage(5, `Users are waiting: p95 is ${p95 >= 9999 ? 'timing out' : Math.round(p95) + ' ms'}. Requests queue when there aren't enough workers, or when workers × threads is more than the ${ch.vcpu} vCPUs.`)) return; }
                    if (green >= ch.hold) { running = false; A.primary({ label: 'Stable', icon: 'check' }); A.say(`Stable at peak: ${p.workers} worker${p.workers > 1 ? 's' : ''} × ${p.threads} thread${p.threads > 1 ? 's' : ''}.`, 'good'); A.el.querySelectorAll('input').forEach(x => { x.disabled = true; }); A.solved(); }
                });
            },

            incident(ch, A) {
                let k = -1, active = false, started = false, calm = 0;
                const cool = {}, done = new Set();
                const checks = () => A.checks(ch.incidents.map((inc, i) => ({ label: `${inc.time} · ${inc.title}`, ok: done.has(i) ? true : null })), active ? 'An incident is draining your health right now.' : '');
                A.el.innerHTML = `<div class="ar-ops">${A.arcade() ? `<div class="ar-boss" role="meter" aria-label="Incidents left" aria-valuemin="0" aria-valuemax="${ch.incidents.length}" aria-valuenow="${ch.incidents.length}">
                        <span>${icon('skull')}Boss · ${esc(ch.title)}</span><div class="ar-boss-bar"><i></i></div><b>${ch.incidents.length} left</b></div>` : ''}
                    <div class="ar-alert" aria-live="assertive"><div>${icon('nights_stay')}<p><b>${esc(ch.startTitle || 'Before the day starts')}</b>Read each alert and the logs, then pick a fix from the toolbox. The longer an incident runs, the more health it drains.</p></div></div>
                    <div class="ar-opsgrid"><div class="ar-dash">${['ok', 'p95', 'mem'].map(m => `<div class="ar-metric"><span>${esc((ch.dash || { ok: 'Requests OK', p95: 'p95 latency', mem: 'Memory' })[m])}</span><b data-m="${m}">—</b></div>`).join('')}
                        <div class="ar-logs" aria-label="Logs" aria-live="polite"></div></div>
                        <div class="ar-tools"><p class="ar-label">${icon('construction')}Toolbox</p><div class="ar-toolgrid">${ch.actions.map(a => `<button type="button" class="ar-tool" data-a="${esc(a.id)}" disabled>${icon(a.icon)}<b>${esc(a.label)}</b><i class="ar-cd"></i></button>`).join('')}</div></div></div></div>`;
                const logs = A.el.querySelector('.ar-logs'), alert = A.el.querySelector('.ar-alert');
                const log = (text, cls = '') => { logs.insertAdjacentHTML('beforeend', `<div class="${cls}">${esc(text)}</div>`); while (logs.children.length > 40) logs.firstChild.remove(); logs.scrollTop = logs.scrollHeight; };
                const metrics = (m, bad = []) => Object.entries(m || {}).forEach(([key, v]) => { const el = A.el.querySelector(`[data-m="${key}"]`); if (el) { el.textContent = v; el.classList.toggle('bad', bad.includes(key)); } });
                const tools = on => A.el.querySelectorAll('.ar-tool').forEach(b => { b.disabled = !on || (cool[b.dataset.a] || 0) > 0; });
                async function next() {
                    k++;
                    if (k >= ch.incidents.length) {
                        active = false; tools(false); checks();
                        alert.className = 'ar-alert calm'; alert.innerHTML = `<div>${icon('bedtime')}<p><b>${esc(ch.endTitle || '23:59 · Day over')}</b>${md(ch.end || 'Every incident handled.')}</p></div>`;
                        A.say(ch.endSay || 'You kept the service up all day.', 'good'); return A.solved();
                    }
                    const inc = ch.incidents[k];
                    alert.className = 'ar-alert hot';
                    alert.innerHTML = `<div>${icon('crisis_alert')}<p><b>${esc(inc.time)} · ${esc(inc.title)}</b>${md(inc.alert)}</p></div>`;
                    metrics(inc.metrics, inc.bad);
                    for (const line of inc.logs) { if (!A.alive()) return; log(`${inc.time}  ${line}`, /error|5\d\d|timeout|kill|oom|fail|wrong/i.test(line) ? 'err' : ''); await sleep(reduced() ? 0 : 260); }
                    active = true; tools(true); checks();
                }
                A.primary({ label: ch.startLabel || 'Start the day', icon: ch.startIcon || 'wb_sunny', fn: () => { A.primary({ hidden: true }); started = true; log(ch.startLog || '09:00  traffic starting · all checks green', 'ok'); metrics(ch.start); setTimeout(() => A.alive() && next(), reduced() ? 0 : 800); } });
                checks();
                A.el.querySelector('.ar-toolgrid').addEventListener('click', e => {
                    const b = e.target.closest('.ar-tool');
                    if (!b || b.disabled || !active || !A.alive()) return;
                    const inc = ch.incidents[k], a = ch.actions.find(x => x.id === b.dataset.a);
                    cool[a.id] = a.cooldown ?? 4; tools(true);
                    log(`${inc.time}  $ ${a.label.toLowerCase()}`, 'cmd');
                    if (a.id === inc.fix || inc.accept?.[a.id]) {
                        active = false; tools(false); done.add(k); checks(); A.good(alert);
                        const boss = A.el.querySelector('.ar-boss');
                        if (boss) { const n = ch.incidents.length - done.size; boss.querySelector('i').style.transform = `scaleX(${n / ch.incidents.length})`; boss.querySelector('b').textContent = n ? `${n} left` : 'defeated'; boss.setAttribute('aria-valuenow', n); }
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
                    if (active) A.drain((ch.incidents[k].drain ?? 1) * (prog.relaxed ? 0.25 : 1) * 0.1);
                });
            },

            // Free-form design: drag building blocks onto a canvas, wire them, run the tests.
            design(ch, A) {
                const NW = 168, NH = 62;
                const nodes = new Map(ch.fixed.map(f => [f.id, { x: f.x, y: f.y }]));
                const edges = [];
                let sel = null, linking = null;
                const P = id => ch.palette.find(p => p.id === id) || ch.fixed.find(f => f.id === id);
                const ids = () => [...nodes.keys()];
                A.el.innerHTML = `<div class="ar-design">
                    <div class="ar-palette"><p class="ar-label">${icon('widgets')}Building blocks</p><p class="ar-muted">Drag onto the canvas, or click to add.</p><div class="ar-pal"></div></div>
                    <div class="ar-canvas-wrap"><div class="ar-canvas" data-drop="canvas" tabindex="-1"><svg class="ar-edges" aria-hidden="true"><defs><marker id="ar-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs></svg><div class="ar-nodes"></div>
                        <p class="ar-canvas-tip"></p><p class="ar-estimate"></p></div>
                        <div class="ar-inspect" aria-live="polite"></div></div></div>`;
                const cv = A.el.querySelector('.ar-canvas'), svg = cv.querySelector('svg'), tip = cv.querySelector('.ar-canvas-tip');
                const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
                const checks = () => A.checks(logic.designChecks(ch, ids(), edges).map(c => ({ ...c, msg: '' })), 'Live: these update as you build.');
                function freeSpot() {
                    const w = cv.clientWidth || 600, h = cv.clientHeight || 480, gap = 24;
                    const cols = Math.max(1, Math.floor((w - 16) / (NW + gap))), rows = Math.max(1, Math.floor((h - 30 - 40) / (NH + gap)));
                    const stepX = cols > 1 ? (w - 24 - NW) / (cols - 1) : 0;
                    const free = (x, y) => ![...nodes.values()].some(n => Math.abs(n.x - x) < NW + 16 && Math.abs(n.y - y) < NH + 16);
                    for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) {
                        const x = Math.round(12 + col * stepX), y = 30 + row * (NH + gap); // rows stop 40px short of the bottom, clear of the estimate
                        if (free(x, y)) return { x, y };
                    }
                    // canvas full: stagger so blocks and their connection dots stay visible
                    const k = nodes.size;
                    return { x: 12 + (k * 36) % Math.max(1, w - NW - 24), y: 30 + (k * 26) % Math.max(1, h - NH - 70) };
                }
                function add(id, at) { if (nodes.has(id) || !A.alive()) return; nodes.set(id, at || freeSpot()); sel = id; draw(); }
                function draw() {
                    A.el.querySelector('.ar-pal').innerHTML = ch.palette.map(p => `<button type="button" class="ar-palitem" data-id="${esc(p.id)}" ${nodes.has(p.id) ? 'disabled' : ''}>${icon(p.icon)}<span><b>${esc(p.label)}</b><small>${p.cost ? `$${p.cost}/mo` : 'included'}${nodes.has(p.id) ? ' · on canvas' : ''}</small></span></button>`).join('');
                    cv.querySelector('.ar-nodes').innerHTML = ids().map(id => { const n = nodes.get(id), p = P(id), fixed = ch.fixed.some(f => f.id === id);
                        return `<div class="ar-node ${sel === id ? 'is-sel' : ''} ${linking === id ? 'is-src' : ''} ${fixed ? 'is-fixed' : ''}" data-id="${esc(id)}" tabindex="0" role="button" aria-label="${esc(p.label)}" style="left:${n.x}px;top:${n.y}px;width:${NW}px">
                            <span class="ar-node-ico">${icon(p.icon)}</span><span class="ar-node-t"><b>${esc(p.label)}</b><small>${esc(p.sub || (p.cost ? `$${p.cost}/mo` : ''))}</small></span>
                            <button type="button" class="ar-port" data-port="${esc(id)}" aria-label="Connect ${esc(p.label)} to another block"></button></div>`; }).join('');
                    const W = cv.clientWidth, H = cv.clientHeight;
                    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
                    svg.querySelectorAll('path.e').forEach(e => e.remove());
                    edges.forEach(([a, b]) => {
                        const A_ = nodes.get(a), B_ = nodes.get(b);
                        const x1 = A_.x + NW, y1 = A_.y + NH / 2, x2 = B_.x, y2 = B_.y + NH / 2;
                        const d_ = x2 > x1 + 20 ? `M${x1} ${y1} H${(x1 + x2) / 2} V${y2} H${x2 - 2}` : `M${x1} ${y1} C${x1 + 60} ${y1} ${x2 - 60} ${y2} ${x2 - 2} ${y2}`;
                        svg.insertAdjacentHTML('beforeend', `<path class="e" data-e="${esc(a)}>${esc(b)}" d="${d_}" marker-end="url(#ar-arrow)"/>`);
                    });
                    tip.textContent = linking ? `Click a block to connect ${P(linking).label} → … (Esc cancels)` : ids().length < 3 ? 'Add blocks, then drag from a block\'s right dot (or click it) to connect.' : '';
                    cv.classList.toggle('is-linking', !!linking);
                    const cost = logic.designCost(ch, ids());
                    cv.querySelector('.ar-estimate').innerHTML = `Estimate: <b>$${cost}/mo</b> · ${ids().length} blocks · ${edges.length} links`;
                    inspect();
                    checks();
                }
                function inspect() {
                    const box = A.el.querySelector('.ar-inspect');
                    if (!sel || !nodes.has(sel)) { box.innerHTML = `<p class="ar-muted">${icon('ads_click')}Select a block to see what it does and its connections.</p>`; return; }
                    const p = P(sel), fixed = ch.fixed.some(f => f.id === sel);
                    const conns = edges.map((e, i) => ({ e, i })).filter(({ e }) => e.includes(sel));
                    box.innerHTML = `<div class="ar-inspect-h">${icon(p.icon)}<b>${esc(p.label)}</b>${p.cost ? `<span class="ar-pill">$${p.cost}/mo</span>` : ''}</div><p>${md(p.desc || '')}</p>
                        ${conns.length ? `<p class="ar-label">Connections</p><ul class="ar-conns">${conns.map(({ e, i }) => `<li>${esc(P(e[0]).label)} → ${esc(P(e[1]).label)}<button type="button" class="ar-chip" data-unlink="${i}" aria-label="Remove this connection">${icon('close')}</button></li>`).join('')}</ul>` : ''}
                        <div class="ar-inspect-a"><button type="button" class="ar-chip" data-link="${esc(sel)}">${icon('arrow_right_alt')}Connect from here</button>${fixed ? '' : `<button type="button" class="ar-chip danger" data-remove="${esc(sel)}">${icon('delete')}Remove block</button>`}</div>`;
                }
                function link(a, b) {
                    linking = null;
                    if (a === b) return draw();
                    if (edges.some(([x, y]) => x === a && y === b)) { toast('Those two are already connected.'); return draw(); }
                    edges.push([a, b]); sel = b; draw();
                }
                A.el.addEventListener('click', e => {
                    if (!A.alive() || A.el.dataset.dragged) return;
                    const pal = e.target.closest('.ar-palitem'), port = e.target.closest('.ar-port'), node = e.target.closest('.ar-node');
                    const un = e.target.closest('[data-unlink]'), rm = e.target.closest('[data-remove]'), lk = e.target.closest('[data-link]');
                    if (pal) return add(pal.dataset.id);
                    if (un) { edges.splice(+un.dataset.unlink, 1); return draw(); }
                    if (rm) { const id = rm.dataset.remove; nodes.delete(id); for (let i = edges.length - 1; i >= 0; i--) if (edges[i].includes(id)) edges.splice(i, 1); sel = null; return draw(); }
                    if (lk) { linking = lk.dataset.link; return draw(); }
                    if (port) { linking = linking === port.dataset.port ? null : port.dataset.port; return draw(); }
                    if (node) { linking ? link(linking, node.dataset.id) : (sel = node.dataset.id, draw()); return; }
                    if (e.target.closest('.ar-canvas')) { linking = null; sel = null; draw(); }
                });
                A.onKey(e => { if (e.key === 'Escape' && linking) { e.preventDefault(); linking = null; draw(); } });
                A.el.addEventListener('keydown', e => {
                    const node = e.target.closest('.ar-node');
                    if (node && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); node.click(); A.el.querySelector(`.ar-node[data-id="${CSS.escape(node.dataset.id)}"]`)?.focus(); }
                });
                // palette → canvas drop
                dragSort(A.el.querySelector('.ar-palette'), '.ar-palitem', (item, target, pt) => {
                    if (target !== cv || !pt) return;
                    const r = cv.getBoundingClientRect();
                    add(item.dataset.id, { x: clamp(pt.x - r.left - NW / 2, 6, r.width - NW - 6), y: clamp(pt.y - r.top - NH / 2, 6, r.height - NH - 6) });
                });
                // move nodes; drag from a port to draw a connection
                cv.addEventListener('pointerdown', e => {
                    const node = e.target.closest('.ar-node');
                    if (!node || e.button > 0 || !A.alive()) return;
                    const id = node.dataset.id, port = e.target.closest('.ar-port'), start = { ...nodes.get(id) }, x0 = e.clientX, y0 = e.clientY;
                    let moved = false, line = null;
                    const r = cv.getBoundingClientRect();
                    const move = ev => {
                        if (!moved && Math.hypot(ev.clientX - x0, ev.clientY - y0) < 5) return;
                        moved = true; ev.preventDefault();
                        if (port) {
                            if (!line) { line = document.createElementNS('http://www.w3.org/2000/svg', 'line'); line.setAttribute('class', 'e ghost'); svg.append(line); }
                            line.setAttribute('x1', start.x + NW); line.setAttribute('y1', start.y + NH / 2); line.setAttribute('x2', ev.clientX - r.left); line.setAttribute('y2', ev.clientY - r.top);
                            return;
                        }
                        const n = nodes.get(id); n.x = clamp(start.x + ev.clientX - x0, 4, r.width - NW - 4); n.y = clamp(start.y + ev.clientY - y0, 4, r.height - NH - 4);
                        node.style.left = n.x + 'px'; node.style.top = n.y + 'px'; node.classList.add('is-moving');
                        redrawEdges();
                    };
                    const up = ev => {
                        window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); window.removeEventListener('pointercancel', up);
                        node.classList.remove('is-moving');
                        if (!moved) return;
                        A.el.dataset.dragged = '1'; setTimeout(() => delete A.el.dataset.dragged, 0);
                        line?.remove();
                        if (port) { const t = document.elementFromPoint(ev.clientX, ev.clientY)?.closest('.ar-node'); if (t) link(id, t.dataset.id); else draw(); }
                    };
                    window.addEventListener('pointermove', move, { passive: false }); window.addEventListener('pointerup', up); window.addEventListener('pointercancel', up);
                });
                function redrawEdges() { // cheap path update while dragging
                    svg.querySelectorAll('path.e').forEach(p_ => {
                        const [a, b] = p_.dataset.e.split('>'), A_ = nodes.get(a), B_ = nodes.get(b);
                        const x1 = A_.x + NW, y1 = A_.y + NH / 2, x2 = B_.x, y2 = B_.y + NH / 2;
                        p_.setAttribute('d', x2 > x1 + 20 ? `M${x1} ${y1} H${(x1 + x2) / 2} V${y2} H${x2 - 2}` : `M${x1} ${y1} C${x1 + 60} ${y1} ${x2 - 60} ${y2} ${x2 - 2} ${y2}`);
                    });
                }
                new ResizeObserver(() => { if (A.alive()) { for (const n of nodes.values()) { n.x = clamp(n.x, 4, Math.max(4, cv.clientWidth - NW - 4)); } draw(); } }).observe(cv);
                A.primary({ label: 'Run tests', icon: 'science', fn: async () => {
                    A.primary({ disabled: true });
                    const res = logic.designChecks(ch, ids(), edges);
                    A.checks(res, '');
                    svg.querySelectorAll('path.e').forEach(p_ => p_.classList.add('flow'));
                    await sleep(reduced() ? 0 : 1100);
                    if (!A.alive()) return;
                    svg.querySelectorAll('path.e').forEach(p_ => p_.classList.remove('flow'));
                    const bad = res.find(c => !c.ok);
                    if (!bad) { A.say(`All ${res.length} checks pass at $${logic.designCost(ch, ids())}/mo.`, 'good'); A.el.querySelectorAll('.ar-palitem, .ar-chip').forEach(x => { x.disabled = true; }); A.solved(); }
                    else if (A.damage(ch.damage ?? 10, `${bad.label}: ${bad.msg}`)) A.primary({ disabled: false });
                } });
                draw();
            },
        };

        teaser();
        ar.classList.add('is-arcade');
        setOpen(true);
        title();
    }

    root.InfraArena = { mount, logic };
})(typeof window !== 'undefined' ? window : globalThis);
