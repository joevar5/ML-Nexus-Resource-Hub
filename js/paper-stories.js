// 60-second stories: six tap-through slides per item, built from its Learn the core file (animations/<core>.core.json).
// #papers: one story per reading path, the real paper is the optional last link (localStorage `papers_story_seen`).
// #dissections: one story per company, the last button jumps to the post's card (cfg DISSECTIONS, `dissections_story_seen`).
(() => {
    const SEEN_KEY = 'papers_story_seen';
    const ico0 = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    // Per-section settings: address base, seen key, what the items are called, the guess slide and the last link
    const PAPERS = { base: 'papers', seenKey: SEEN_KEY, noun: 'papers', guess: d => d.predict?.[0],
        read: p => `<button type="button" class="ps-btn ghost" data-pp-jump="${esc(p.id)}">${ico0('article')}Read the paper</button>` };
    const DISSECTIONS = { base: 'dissections', seenKey: 'dissections_story_seen', noun: 'write-ups',
        guess: d => { const x = d.decisions?.[0]; return x ? { q: x.situation, options: x.options.map(o => o.text), answer: x.pick, why: x.did } : d.quiz?.[0]; },
        read: p => `<button type="button" class="ps-btn ghost" data-dd-jump="${esc(p.core)}">${ico0('article')}Read the post</button>` };
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
    const paperSlug = p => p.core.split('/').pop();
    const cache = new Map();
    const load = core => {
        if (!cache.has(core)) cache.set(core, fetch(`animations/${core}.core.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }));
        return cache.get(core);
    };
    const seen = (key = SEEN_KEY) => { try { return new Set(JSON.parse(localStorage.getItem(key)) || []); } catch (e) { return new Set(); } };
    const markSeen = id => {
        const key = st.cfg.seenKey, s = seen(key);
        if (s.has(id)) return;
        s.add(id);
        try { localStorage.setItem(key, JSON.stringify([...s])); } catch (e) { /* storage blocked: progress just won't persist */ }
        document.dispatchEvent(new CustomEvent('story-seen', { detail: id }));
    };

    // The six slides of one paper, from its core file. The guess comes before the trick, so the first quiz/predict
    // question must not be answered by the hook or the problem slide.
    function slides(p, d) {
        const pn = d.problem?.numbers?.[0], q = st.cfg.guess(d), nums = (d.numbers || []).slice(0, 3);
        return [
            `<p class="ps-eyebrow">${esc(d.team)} · ${esc(d.date)}</p>
             <h2 class="ps-title">${esc(p.title)}</h2>
             <p class="ps-hook">${md(d.hook)}</p>
             <p class="ps-hint">${ico('touch_app')}Tap to start</p>`,
            `<p class="ps-label">${ico('report')}The problem</p>
             ${pn ? `<p class="ps-big">${esc(pn[0])}</p><p class="ps-sub">${md(pn[1])}</p>` : ''}
             <ul class="ps-list">${(d.problem?.text || []).slice(0, 2).map(t => `<li>${md(t)}</li>`).join('')}</ul>`,
            q ? `<p class="ps-label">${ico('psychology_alt')}Guess first</p>
             <p class="ps-q">${md(q.q)}</p>
             <div class="ps-opts">${q.options.map((o, i) => `<button type="button" class="ps-opt" data-opt="${i}" data-answer="${q.answer}">${md(o)}</button>`).join('')}</div>
             <p class="ps-why" hidden>${md(q.why)}</p>` : null,
            `<p class="ps-label">${ico('lightbulb')}The trick</p>
             <ol class="ps-steps">${(d.how?.steps || []).slice(0, 3).map((t, i) => `<li style="--i:${i}"><b>${i + 1}</b><span>${md(t)}</span></li>`).join('')}</ol>`,
            `<p class="ps-label">${ico('monitoring')}The result</p>
             <div class="ps-nums">${nums.map((n, i) => `<div style="--i:${i}"><b>${esc(n[0])}</b><span>${md(n[1])}</span></div>`).join('')}</div>`,
            `<p class="ps-label">${ico('factory')}In production today</p>
             <p class="ps-today">${md(d.production?.apply?.[0] || '')}</p>
             ${d.takeaways?.[0] ? `<p class="ps-take">${md(d.takeaways[0])}</p>` : ''}
             <div class="ps-actions">
                <button type="button" class="ps-btn" data-core="${esc(p.core)}">${ico('school')}Full lesson</button>
                ${st.cfg.read(p)}
             </div>`
        ].filter(Boolean);
    }

    let el, st = null, lastFocus = null;
    function build() {
        el = document.createElement('div');
        el.className = 'ps';
        el.setAttribute('role', 'dialog');
        el.setAttribute('aria-modal', 'true');
        el.hidden = true;
        el.innerHTML = `<div class="ps-card" tabindex="-1">
            <div class="ps-bars"></div>
            <div class="ps-top"><span class="ps-path"></span><span class="ps-pos"></span>
                <button type="button" class="ps-share" aria-label="Share this story">${ico('ios_share')}<span>Share</span></button>
                <button type="button" class="ps-x" aria-label="Close story">${ico('close')}</button></div>
            <p class="ps-toast" role="status" hidden></p>
            <div class="ps-slide" aria-live="polite"></div>
            <button type="button" class="ps-nav prev" aria-label="Previous">${ico('chevron_left')}</button>
            <button type="button" class="ps-nav next" aria-label="Next">${ico('chevron_right')}</button>
        </div>`;
        document.body.appendChild(el);
        const card = el.querySelector('.ps-card');
        el.addEventListener('click', e => {
            if (e.target === el || e.target.closest('.ps-x')) return close();
            if (e.target.closest('.ps-share')) return share();
            if (e.target.closest('[data-core]')) return close(false); // core-panel.js opens the full lesson
            if (e.target.closest('[data-pp-jump], [data-dd-jump]')) return close(false); // app.js scrolls to the paper's row / post's card and highlights it
            const opt = e.target.closest('.ps-opt');
            if (opt) return guess(opt);
            if (e.target.closest('a, button:not(.ps-nav), .ps-opts')) return;
            if (e.target.closest('.ps-nav.prev')) return step(-1);
            if (e.target.closest('.ps-nav.next')) return step(1);
            const r = card.getBoundingClientRect(); // tap the left third to go back, anywhere else to go on
            step(e.clientX < r.left + r.width / 3 ? -1 : 1);
        });
        let x0 = null;
        card.addEventListener('pointerdown', e => { x0 = e.clientX; });
        card.addEventListener('pointerup', e => {
            if (x0 != null && Math.abs(e.clientX - x0) > 50) { e.preventDefault(); step(e.clientX < x0 ? 1 : -1); swallow = true; }
            x0 = null;
        });
        let swallow = false; // a swipe ends in a click; skip it
        card.addEventListener('click', e => { if (swallow) { swallow = false; e.stopPropagation(); } }, true);
        document.addEventListener('keydown', e => {
            if (el.hidden) return;
            if (e.key === 'Escape') close();
            else if (e.key === 'ArrowRight') step(1);
            else if (e.key === 'ArrowLeft') step(-1);
            else if (e.key === 'Tab') { e.preventDefault(); card.focus(); } // keep focus inside the story
        });
    }

    function guess(btn) {
        const box = btn.closest('.ps-opts');
        if (box.classList.contains('done')) return;
        box.classList.add('done');
        const ans = +btn.dataset.answer;
        box.querySelectorAll('.ps-opt').forEach((b, i) => { b.classList.toggle('right', i === ans); b.disabled = true; });
        if (+btn.dataset.opt !== ans) btn.classList.add('wrong');
        box.nextElementSibling.hidden = false;
    }

    async function render() {
        const { paths, pi, ki, si } = st, path = paths[pi], p = path.papers[ki];
        el.style.setProperty('--c', path.color);
        el.setAttribute('aria-label', `${path.name} story`);
        el.querySelector('.ps-path').textContent = path.name;
        el.querySelector('.ps-pos').textContent = `${ki + 1} / ${path.papers.length}`;
        history.replaceState(null, '', `#${st.cfg.base}/${paperSlug(p)}`); // the address bar is always this paper's share link
        const slot = el.querySelector('.ps-slide'), token = st.token = {};
        let ss;
        try { ss = slides(p, await load(p.core)); } catch (e) { ss = [`<p class="ps-label">Could not load this story</p><p class="ps-sub">Check your connection and try again.</p>`]; }
        if (st?.token !== token) return; // a later tap already moved on
        st.n = ss.length;
        st.si = Math.min(si, ss.length - 1);
        el.querySelector('.ps-bars').innerHTML = ss.map((_, i) => `<i class="${i < st.si ? 'on' : i === st.si ? 'on now' : ''}"></i>`).join('');
        slot.innerHTML = `<div class="ps-in">${ss[st.si]}</div>`;
        el.querySelector('.ps-nav.prev').disabled = !pi && !ki && !st.si && !st.end;
        if (st.si === ss.length - 1) markSeen(p.id);
        load(path.papers[ki + 1]?.core || paths[pi + 1]?.papers[0].core || p.core).catch(() => {}); // warm the next paper
    }

    function endSlide() {
        const { paths, pi } = st, next = paths[pi + 1];
        el.querySelector('.ps-bars').innerHTML = '';
        el.querySelector('.ps-pos').textContent = 'Done';
        history.replaceState(null, '', `#${st.cfg.base}/${slug(paths[pi].name)}`);
        el.querySelector('.ps-slide').innerHTML = `<div class="ps-in ps-end">
            <p class="ps-done">${ico('check')}</p>
            <h2 class="ps-title">${esc(paths[pi].name)}: done</h2>
            <p class="ps-sub">${paths[pi].papers.length} ${st.cfg.noun} in about ${paths[pi].papers.length} minutes. Every full lesson and quiz is still a tap away.</p>
            <div class="ps-actions">${next ? `<button type="button" class="ps-btn" data-next-path>Next: ${esc(next.name)} ${ico('arrow_forward')}</button>` : ''}
                <button type="button" class="ps-btn ghost" data-close>Close</button></div></div>`;
        el.querySelector('[data-next-path]')?.addEventListener('click', () => { Object.assign(st, { pi: pi + 1, ki: 0, si: 0, end: false }); render(); });
        el.querySelector('[data-close]').addEventListener('click', () => close());
    }

    function step(d) {
        if (!st) return;
        const { paths } = st;
        if (st.end) { if (d < 0) { st.end = false; render(); } else close(); return; }
        if (d > 0) {
            if (st.si < st.n - 1) st.si++;
            else if (st.ki < paths[st.pi].papers.length - 1) { st.ki++; st.si = 0; }
            else { st.end = true; return endSlide(); }
        } else {
            if (st.si > 0) st.si--;
            else if (st.ki > 0) { st.ki--; st.si = 99; } // 99: clamp to the previous paper's last slide
            else return;
        }
        render();
    }

    // Share the current paper (or the whole path on its done screen): the phone share sheet, else copy the link
    async function share() {
        const path = st.paths[st.pi], p = path.papers[st.ki];
        const url = `${location.origin}${location.pathname}#${st.cfg.base}/${st.end ? slug(path.name) : paperSlug(p)}`;
        const title = st.end ? `${path.name}: ${path.papers.length} ${st.cfg.noun}, 60 seconds each` : `${p.title} in 60 seconds`;
        if (navigator.share && matchMedia('(pointer: coarse)').matches) {
            try { await navigator.share({ title, text: `${title} · InfraDojo`, url }); } catch (e) { /* closed the sheet */ }
            return;
        }
        let ok = false;
        try { await navigator.clipboard.writeText(url); ok = true; } catch (e) { /* clipboard blocked */ }
        const t = el.querySelector('.ps-toast');
        t.textContent = ok ? 'Link copied' : url;
        t.hidden = false;
        clearTimeout(t._h);
        t._h = setTimeout(() => { t.hidden = true; }, ok ? 1800 : 6000);
    }

    function open(paths, pi = 0, ki = 0, cfg = PAPERS) {
        if (!el) build();
        lastFocus = document.activeElement;
        st = { paths, pi, ki, si: 0, n: 1, end: false, cfg };
        el.hidden = false;
        document.documentElement.classList.add('ps-open');
        el.querySelector('.ps-card').focus();
        render();
    }
    function close(restore = true) {
        if (!el || el.hidden) return;
        el.hidden = true;
        const base = st.cfg.base;
        st = null;
        if (restore !== 'nav') history.replaceState(null, '', `#${base}`);
        document.documentElement.classList.remove('ps-open');
        if (restore) lastFocus?.focus?.();
    }

    // The story only rewrites the address with replaceState, so any hashchange is real navigation (Back, a link):
    // close and leave the new address alone; app.js reopens a story if the new address is a story link.
    window.addEventListener('hashchange', () => close('nav'));

    window.PaperStories = { open, close, seen, slug, DISSECTIONS };
})();
