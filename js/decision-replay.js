// "Your call" (#dissections): replay the decisions behind an engineering write-up. For each decision you see the
// situation, pick one of three options a real team could choose, write one line on why, then see what the team did
// and what each other option would have cost. Content: `decisions` in animations/<core>.core.json (checked by
// scripts/check-animations.js). Reuses the story viewer shell from css/paper-stories.css (.ps*).
// Results: localStorage `dissections_calls` = { <id>: [matched, total] }.
(() => {
    const KEY = 'dissections_calls';
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const cache = new Map();
    const load = core => {
        if (!cache.has(core)) cache.set(core, fetch(`animations/${core}.core.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }));
        return cache.get(core);
    };
    const results = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; } };
    const save = (id, matched, total) => {
        const r = results();
        r[id] = [matched, total];
        try { localStorage.setItem(KEY, JSON.stringify(r)); } catch (e) { /* storage blocked: result just won't persist */ }
        document.dispatchEvent(new CustomEvent('call-done', { detail: id }));
    };

    let el, st = null, lastFocus = null;
    function build() {
        el = document.createElement('div');
        el.className = 'ps dr';
        el.setAttribute('role', 'dialog');
        el.setAttribute('aria-modal', 'true');
        el.hidden = true;
        el.innerHTML = `<div class="ps-card" tabindex="-1">
            <div class="ps-bars"></div>
            <div class="ps-top"><span class="ps-path"></span><span class="ps-pos"></span>
                <button type="button" class="ps-x" aria-label="Close">${ico('close')}</button></div>
            <div class="ps-slide" aria-live="polite"></div></div>`;
        document.body.appendChild(el);
        el.addEventListener('click', e => {
            if (e.target === el || e.target.closest('.ps-x, [data-close]')) return close();
            if (e.target.closest('[data-core]')) return close(false); // core-panel.js opens the full lesson
            const opt = e.target.closest('.dr-opt');
            if (opt && !st.locked) return choose(+opt.dataset.i);
            if (e.target.closest('[data-lock]')) return lock();
            if (e.target.closest('[data-next]')) { st.step++; st.locked = false; st.choice = null; return render(); }
        });
        el.addEventListener('input', e => { if (e.target.matches('.dr-why')) ready(); });
        document.addEventListener('keydown', e => { if (!el.hidden && e.key === 'Escape') close(); });
    }

    const ready = () => {
        const btn = el.querySelector('[data-lock]');
        if (btn) btn.disabled = st.choice == null || el.querySelector('.dr-why').value.trim().length < 8;
    };
    function choose(i) {
        st.choice = i;
        el.querySelectorAll('.dr-opt').forEach((b, k) => b.setAttribute('aria-pressed', k === i));
        ready();
        el.querySelector('.dr-why').focus();
    }

    function lock() {
        const dec = st.d.decisions[st.step - 1], reason = el.querySelector('.dr-why').value.trim();
        st.locked = true;
        if (st.choice === dec.pick) st.matched++;
        el.querySelectorAll('.dr-opt').forEach((b, k) => {
            b.disabled = true;
            b.classList.toggle('is-team', k === dec.pick);
            b.classList.toggle('is-you', k === st.choice);
            const tag = [k === st.choice && 'Your call', k === dec.pick && 'What they did'].filter(Boolean).join(' · ');
            if (tag) b.insertAdjacentHTML('afterbegin', `<span class="dr-tag">${tag}</span>`);
            if (k !== dec.pick && dec.options[k].why) b.insertAdjacentHTML('beforeend', `<span class="dr-cost">${md(dec.options[k].why)}</span>`);
        });
        const last = st.step === st.d.decisions.length;
        el.querySelector('.dr-form').outerHTML = `<div class="dr-reveal">
            <p class="ps-label">${ico('fact_check')}Why they did it</p>
            <p class="dr-did">${md(dec.did)}</p>
            ${dec.proof ? `<p class="dr-proof"><b>${esc(dec.proof[0])}</b><span>${md(dec.proof[1])}</span></p>` : ''}
            <p class="dr-you"><span>You said</span>${esc(reason)}</p>
            <div class="ps-actions"><button type="button" class="ps-btn" data-next>${last ? 'See how you did' : 'Next decision'} ${ico('arrow_forward')}</button></div></div>`;
        if (last) save(st.id, st.matched, st.d.decisions.length);
        el.querySelector('[data-next]').focus();
    }

    function slide() {
        const { d, step, p } = st, n = d.decisions.length;
        if (step === 0) return `<p class="ps-eyebrow">${esc(d.team)} · ${esc(d.date)}</p>
            <h2 class="ps-title dr-title">${esc(p.title)}</h2>
            <p class="ps-hook">${md(d.hook)}</p>
            ${d.problem?.numbers?.length ? `<div class="dr-stats">${d.problem.numbers.map(x => `<div><b>${esc(x[0])}</b><span>${md(x[1])}</span></div>`).join('')}</div>` : ''}
            <p class="ps-sub">${n} decisions, in the order the team faced them. Pick what you would do and say why in one line, then see what they did.</p>
            <div class="ps-actions"><button type="button" class="ps-btn" data-next>Start ${ico('arrow_forward')}</button></div>`;
        if (step > n) {
            const take = d.takeaways?.[0], apply = d.production?.apply?.[0];
            return `<p class="ps-label">${ico('flag')}Done</p>
            <p class="dr-score"><b>${st.matched} of ${n}</b><span>of your calls matched the team's</span></p>
            ${take ? `<p class="ps-take">${md(take)}</p>` : ''}
            ${apply ? `<p class="ps-label">${ico('factory')}Reuse this when</p><p class="ps-sub">${md(apply)}</p>` : ''}
            <div class="ps-actions">
                <button type="button" class="ps-btn" data-core="${esc(p.core)}">${ico('school')}Full lesson</button>
                <a class="ps-btn ghost" href="${esc(p.link)}" target="_blank" rel="noopener noreferrer">${ico('article')}Read the post</a>
                <button type="button" class="ps-btn ghost" data-close>Close</button></div>`;
        }
        const dec = d.decisions[step - 1];
        return `<p class="ps-label">${ico('alt_route')}Decision ${step} of ${n} · ${esc(dec.label)}</p>
            <p class="dr-sit">${md(dec.situation)}</p>
            <div class="dr-opts">${dec.options.map((o, i) => `<button type="button" class="dr-opt" data-i="${i}" aria-pressed="false"><span class="dr-text"><b>${'ABC'[i]}</b><span>${md(o.text)}</span></span></button>`).join('')}</div>
            <div class="dr-form">
                <label class="dr-label" for="dr-why">Why? One line</label>
                <textarea id="dr-why" class="dr-why" rows="2" maxlength="240" placeholder="The constraint that decides it for me is…"></textarea>
                <div class="ps-actions"><button type="button" class="ps-btn" data-lock disabled>Lock in my call</button></div>
            </div>`;
    }

    async function render() {
        const token = st.token = {};
        let html;
        try { st.d = await load(st.p.core); html = slide(); } catch (e) { html = `<p class="ps-label">Could not load this write-up</p><p class="ps-sub">Check your connection and try again.</p>`; }
        if (st?.token !== token) return;
        const n = st.d?.decisions?.length || 0;
        el.querySelector('.ps-pos').textContent = st.step === 0 ? `${n} decisions` : st.step > n ? 'Done' : `${st.step} / ${n}`;
        el.querySelector('.ps-bars').innerHTML = Array.from({ length: n }, (_, i) => `<i class="${i < st.step - 1 || st.step > n ? 'on' : i === st.step - 1 ? 'on now' : ''}"></i>`).join('');
        el.querySelector('.ps-slide').innerHTML = `<div class="ps-in">${html}</div>`;
        el.querySelector('.ps-card').focus();
    }

    // p: a dissection card ({ title, team, link, core })
    function open(p) {
        if (!el) build();
        lastFocus = document.activeElement;
        st = { p, id: p.core.split('/').pop(), step: 0, matched: 0, choice: null, locked: false };
        el.querySelector('.ps-path').textContent = `Your call · ${p.team}`;
        el.setAttribute('aria-label', `Your call: ${p.title}`);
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

    window.DecisionReplay = { open, close, results };
})();
