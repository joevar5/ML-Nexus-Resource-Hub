// "Break it" (#dissections): the team's system as boxes and arrows, with a load slider. Push the load and the part
// that broke first in the write-up turns red and holds the slider there; apply the team's fix to push on.
// Content: `breakit` in animations/<core>.core.json (checked by scripts/check-animations.js). Where each part breaks
// on the slider is illustrative; the problems and fixes are from the post. Reuses the .ps shell (paper-stories.css).
// Finished posts: localStorage `dissections_broke` = [<id>, ...].
(() => {
    const KEY = 'dissections_broke';
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const cache = new Map();
    const load = core => {
        if (!cache.has(core)) cache.set(core, fetch(`animations/${core}.core.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }));
        return cache.get(core);
    };
    const done = () => { try { return new Set(JSON.parse(localStorage.getItem(KEY)) || []); } catch (e) { return new Set(); } };
    const markDone = id => {
        const s = done();
        s.add(id);
        try { localStorage.setItem(KEY, JSON.stringify([...s])); } catch (e) { /* storage blocked: progress just won't persist */ }
        document.dispatchEvent(new CustomEvent('break-done', { detail: id }));
    };

    let el, st = null, lastFocus = null;
    function build() {
        el = document.createElement('div');
        el.className = 'ps dr bi';
        el.setAttribute('role', 'dialog');
        el.setAttribute('aria-modal', 'true');
        el.hidden = true;
        el.innerHTML = `<div class="ps-card" tabindex="-1">
            <div class="ps-top"><span class="ps-path"></span><span class="ps-pos"></span>
                <button type="button" class="ps-x" aria-label="Close">${ico('close')}</button></div>
            <div class="ps-slide"><div class="ps-in bi-body"></div></div></div>`;
        document.body.appendChild(el);
        el.addEventListener('click', e => {
            if (e.target === el || e.target.closest('.ps-x, [data-close]')) return close();
            if (e.target.closest('[data-core]')) return close(false); // core-panel.js opens the full lesson
            if (e.target.closest('[data-fix]')) return fix();
        });
        el.addEventListener('input', e => { if (e.target.matches('.bi-range')) push(+e.target.value); });
        document.addEventListener('keydown', e => { if (!el.hidden && e.key === 'Escape') close(); });
    }

    // the first break the team hadn't fixed yet, at or below the load: it holds the slider there
    const blocking = v => st.d.breakit.breaks.find(b => b.at <= v && !st.fixed.has(b.node));

    function push(v) {
        const b = blocking(v);
        if (b) v = b.at;
        st.v = v;
        if (!b) st.last = null; // a new push clears the last fix's note
        const fresh = b && b !== st.broken;
        st.broken = b || null;
        draw();
        if (fresh) el.querySelector('.bi-panel').scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); // phones: the panel is below the map
    }

    function fix() {
        st.fixed.add(st.broken.node);
        st.last = st.broken;
        st.broken = null;
        draw();
        el.querySelector('.bi-range').focus();
    }

    function draw() {
        const { d, v } = st, bk = d.breakit, stops = bk.load.stops, max = stops.length - 1;
        const fixedOf = id => bk.breaks.find(b => b.node === id && st.fixed.has(id));
        const finished = v === max && !st.broken && st.fixed.size === bk.breaks.length;
        el.querySelector('.ps-pos').textContent = `${st.fixed.size} / ${bk.breaks.length} fixed`;
        el.querySelector('.bi-val').textContent = stops[v];
        el.querySelector('.bi-range').value = v;
        el.querySelector('.bi-range').setAttribute('aria-valuetext', `${stops[v]} ${bk.load.label.toLowerCase()}`);
        el.querySelector('.bi-map').style.setProperty('--flow', `${(2.4 - 2 * v / max).toFixed(2)}s`); // arrows move faster as load rises
        el.querySelector('.bi-map').innerHTML = bk.nodes.map((n, i) => {
            const f = fixedOf(n.id), broken = st.broken?.node === n.id;
            return `${i ? '<span class="bi-arrow" aria-hidden="true"></span>' : ''}<div class="bi-node${broken ? ' is-broken' : f ? ' is-fixed' : ''}">
                ${broken ? `<span class="bi-tag">${ico('error')}Broken</span>` : f ? `<span class="bi-tag">${ico('check')}Fixed</span>` : ''}
                <b>${esc(f ? f.after : n.label)}</b><span>${esc(f ? f.afterSub : n.sub)}</span></div>`;
        }).join('');
        const panel = el.querySelector('.bi-panel');
        if (st.broken) panel.innerHTML = `<p class="ps-label bi-warn">${ico('error')}At ${esc(stops[v])}: ${esc(bk.nodes.find(n => n.id === st.broken.node).label)} breaks</p>
            <p class="dr-did">${md(st.broken.symptom)}</p>
            <div class="ps-actions"><button type="button" class="ps-btn" data-fix>${ico('build')}Apply their fix: ${esc(st.broken.fix)}</button></div>`;
        else if (finished) {
            panel.innerHTML = `<p class="ps-label">${ico('flag')}Held at ${esc(stops[max])}</p>
            ${st.last ? `<p class="dr-did">${md(st.last.did)}</p>` : ''}
            ${st.last?.proof ? `<p class="dr-proof"><b>${esc(st.last.proof[0])}</b><span>${md(st.last.proof[1])}</span></p>` : ''}
            ${d.takeaways?.[0] ? `<p class="ps-take">${md(d.takeaways[0])}</p>` : ''}
            <div class="ps-actions">
                <button type="button" class="ps-btn" data-core="${esc(st.p.core)}">${ico('school')}Full lesson</button>
                <a class="ps-btn ghost" href="${esc(st.p.link)}" target="_blank" rel="noopener noreferrer">${ico('article')}Read the post</a>
                <button type="button" class="ps-btn ghost" data-close>Close</button></div>`;
            if (!st.saved) { st.saved = true; markDone(st.id); }
        } else if (st.last) panel.innerHTML = `<p class="ps-label">${ico('check')}What they did</p>
            <p class="dr-did">${md(st.last.did)}</p>
            ${st.last.proof ? `<p class="dr-proof"><b>${esc(st.last.proof[0])}</b><span>${md(st.last.proof[1])}</span></p>` : ''}
            <p class="ps-sub">Keep pushing the load.</p>`;
        else panel.innerHTML = `<p class="ps-sub">${v ? 'Holding. Keep pushing.' : `Drag the slider to raise the load and find what breaks first. ${bk.breaks.length} parts fail before ${esc(stops[max])}.`}</p>`;
    }

    async function render() {
        const body = el.querySelector('.bi-body'), token = st.token = {};
        try { st.d = await load(st.p.core); } catch (e) { body.innerHTML = `<p class="ps-label">Could not load this write-up</p><p class="ps-sub">Check your connection and try again.</p>`; return; }
        if (st?.token !== token) return;
        const bk = st.d.breakit;
        body.innerHTML = `<p class="ps-eyebrow">${esc(st.d.team)} · ${esc(st.d.date)}</p>
            <h2 class="ps-title dr-title">${esc(st.p.title)}</h2>
            <div class="bi-load"><label for="bi-range">${esc(bk.load.label)}</label><b class="bi-val"></b></div>
            <input id="bi-range" class="bi-range" type="range" min="0" max="${bk.load.stops.length - 1}" step="1" value="0">
            <div class="bi-ticks" aria-hidden="true">${bk.load.stops.map(s => `<span>${esc(s)}</span>`).join('')}</div>
            <div class="bi-map"></div>
            <div class="bi-panel" aria-live="polite"></div>
            <p class="bi-note">Where each part breaks on the slider is illustrative. The problems and fixes are from the post.</p>`;
        draw();
        el.querySelector('.ps-card').focus();
    }

    // p: a dissection card ({ title, team, link, core })
    function open(p) {
        if (!el) build();
        lastFocus = document.activeElement;
        st = { p, id: p.core.split('/').pop(), v: 0, fixed: new Set(), broken: null, last: null, saved: false };
        el.querySelector('.ps-path').textContent = `Break it · ${p.team}`;
        el.setAttribute('aria-label', `Break it: ${p.title}`);
        el.querySelector('.bi-body').innerHTML = '';
        el.hidden = false;
        document.documentElement.classList.add('ps-open');
        render();
    }
    function close(restore = true) {
        if (!el || el.hidden) return;
        el.hidden = true;
        st = null;
        document.documentElement.classList.remove('ps-open');
        if (restore) lastFocus?.focus?.();
    }
    window.addEventListener('hashchange', () => close(false));

    window.BreakIt = { open, close, done };
})();
