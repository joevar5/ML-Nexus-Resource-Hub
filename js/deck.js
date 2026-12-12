// Cheat Deck: a cheat sheet you look things up in (Sheet) and memorise (Practice).
// Data: animations/<track>/*.deck.json, linked by `deck:` in a page's YAML header; lesson-ui.js mounts it.
// Note: the Tailwind CDN rescans the page on class/childList changes, so state lives in data-* attributes and text nodes.
(function () {
    // Practice queue (Leitner-style): box 0 new, 1 missed, 2 learned. Pure, so check-animations can test it.
    const logic = {
        LEARNED: 2,
        // Missed cards first, then new ones in a shuffled order.
        queue(cards, boxes, rand = Math.random) {
            const open = cards.filter(c => (boxes[c.cmd] || 0) < 2).map(c => [rand(), c]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
            return [...open.filter(c => boxes[c.cmd] === 1), ...open.filter(c => !boxes[c.cmd])];
        },
        // "Got it" retires the card; "Again" puts it back three cards later.
        answer(queue, ok) {
            const [card, ...rest] = queue;
            if (!ok) rest.splice(Math.min(3, rest.length), 0, card);
            return rest;
        },
        box: ok => ok ? 2 : 1,
    };
    if (typeof module !== 'undefined') { module.exports = logic; return; }

    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) || d; } catch (e) { return d; } };
    const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode: progress just isn't kept */ } };
    const setText = (el, s) => { if (el.firstChild) el.firstChild.data = s; else el.textContent = s; };

    function sheetHtml(d) {
        const zones = d.zones.map((z, i) => {
            const rows = d.cards.filter(c => c.zone === z.id).map((c, j) => `
                <li style="--j:${j}" data-k="${esc(c.cmd)}">
                    <button type="button" class="dk-row" aria-expanded="false"><code>${esc(c.cmd)}</code><span>${esc(c.meaning)}</span></button>
                    <button type="button" class="dk-tick" aria-pressed="false" aria-label="Mark ${esc(c.cmd)} as learned" title="Mark as learned">${ico('check')}</button>
                    <div class="dk-more" hidden>
                        <p>${ico('lightbulb')}${esc(c.hook)}</p>
                        <button type="button" class="dk-copy">${ico('content_copy')}Copy</button>
                    </div>
                </li>`).join('');
            return `<section class="dk-zone" style="--z:${esc(z.color)};--i:${i}" data-zone="${esc(z.id)}">
                <header><span class="dk-zico">${ico(z.icon)}</span><div><p class="dk-zname">${esc(z.name)}</p><p class="dk-zhook">${esc(z.hook)}</p></div><span class="dk-ring" title="Learned in Practice"><b>0</b></span></header>
                <ul>${rows}</ul></section>`;
        }).join('');
        const color = id => esc(d.zones.find(z => z.id === id)?.color || '#e5e7eb');
        const strips = (d.strips || []).map(s => {
            let body = '';
            if (s.kind === 'flow') body = `<div class="dk-path" style="--n:${s.steps.length}">${s.steps.map((st, i) =>
                (st.via ? `<span class="dk-via"><code>${esc(st.via)}</code><i></i></span>` : '') + `<span class="dk-state" style="--i:${i}">${esc(st.state)}</span>`).join('')}</div>`;
            if (s.kind === 'stack') body = `<p class="dk-ask">${esc(s.ask)}</p><ol class="dk-cake">${s.layers.map((l, i) => `<li data-i="${i}" data-st="cached" style="--i:${i}"><button type="button"><code>${esc(l.line)}</code><span>changes ${esc(l.changes)}</span><b></b></button></li>`).reverse().join('')}</ol>
                <p class="dk-time">${ico('timer')}<span>Rebuild time: <b>0 s</b></span></p>`;
            if (s.kind === 'decode') body = `<dl class="dk-codes">${s.rows.map(r => `<div><dt>${esc(r.key)}</dt><dd>${esc(r.value)}</dd></div>`).join('')}</dl>`;
            return `<figure class="dk-strip dk-${s.kind}" style="--z:${color(s.zone)}"><figcaption>${esc(s.title)}</figcaption>${body}<p class="dk-note">${ico('lightbulb')}${esc(s.hook)}</p></figure>`;
        }).join('');
        const pairs = (d.pairs || []).map((p, i) => `<div class="dk-pair" style="--i:${i}">
            <div class="dk-side"><code>${esc(p.a.cmd)}</code><p>${esc(p.a.says)}</p></div><span class="dk-vs">vs</span>
            <div class="dk-side"><code>${esc(p.b.cmd)}</code><p>${esc(p.b.says)}</p></div>
            <p class="dk-rule">${ico('lightbulb')}${esc(p.rule)}</p></div>`).join('');
        return `<div class="dk-zones">${zones}</div><p class="dk-none" hidden>No command matches. Try another word, like logs, port or volume.</p>
            ${strips ? `<p class="dk-h" role="heading" aria-level="2">Pictures to remember</p><div class="dk-strips">${strips}</div>` : ''}
            ${pairs ? `<p class="dk-h" role="heading" aria-level="2">Don't mix these up</p><div class="dk-pairs">${pairs}</div>` : ''}`;
    }

    async function mount(slot, url) {
        let d;
        try { d = await (await fetch(url)).json(); } catch (e) { slot.innerHTML = '<p class="dk-err">The cheat deck did not load. Use the full reference below.</p>'; return; }
        const key = 'deck:' + url, st = load(key, {});
        st.boxes = st.boxes || {};
        const zoneOf = id => d.zones.find(z => z.id === id);

        slot.className = 'dk';
        slot.dataset.view = st.view || 'sheet';
        slot.innerHTML = `
            <div class="dk-bar">
                <div class="dk-tabs" role="tablist">
                    <button type="button" role="tab" data-view="sheet">${ico('grid_view')}Sheet</button>
                    <button type="button" role="tab" data-view="practice">${ico('style')}Practice</button>
                </div>
                <label class="dk-search">${ico('search')}<input type="search" placeholder="${esc(d.search || "Find a command… try “logs”")}" aria-label="Find a command"></label>
                <span class="dk-score"><b>0</b> / ${d.cards.length} learned</span>
            </div>
            <p class="dk-tagline">${esc(d.tagline || '')}</p>
            <div class="dk-sheet">${sheetHtml(d)}</div>
            <div class="dk-practice">
                <div class="dk-filter" role="group" aria-label="Practice set">
                    <button type="button" data-z="" aria-pressed="true">All</button>
                    ${d.zones.map(z => `<button type="button" data-z="${esc(z.id)}" aria-pressed="false" style="--z:${esc(z.color)}"><i></i>${esc(z.name)}</button>`).join('')}
                </div>
                <div class="dk-trays">
                    <span data-t="new">${ico('fiber_new')}New <b>0</b></span>
                    <span data-t="missed">${ico('replay')}Again <b>0</b></span>
                    <span data-t="learned">${ico('check_circle')}Learned <b>0</b></span>
                </div>
                <div class="dk-stage" tabindex="0" aria-label="Flash card: press Space to flip, 1 for again, 2 for got it">
                    <div class="dk-card" data-flipped="0"><div class="dk-face dk-front"></div><div class="dk-face dk-back"></div></div>
                </div>
                <div class="dk-answer">
                    <button type="button" class="dk-again" disabled>${ico('replay')}Again <kbd>1</kbd></button>
                    <button type="button" class="dk-got" disabled>${ico('check')}Got it <kbd>2</kbd></button>
                </div>
                <p class="dk-keys">Space flips the card · <button type="button" class="dk-reset">Reset this set</button></p>
            </div>
            <p class="dk-toast" role="status" aria-live="polite"> </p>`;

        const $ = s => slot.querySelector(s), $$ = s => [...slot.querySelectorAll(s)];
        const toast = $('.dk-toast');
        let toastT;
        const say = msg => { setText(toast, msg); toast.dataset.show = '1'; clearTimeout(toastT); toastT = setTimeout(() => delete toast.dataset.show, 1600); };
        const persist = () => save(key, st);

        // ---- progress: score, zone rings, trays ----
        const learned = c => st.boxes[c.cmd] === logic.LEARNED;
        function progress() {
            setText($('.dk-score b'), String(d.cards.filter(learned).length));
            $$('.dk-zone li').forEach(li => li.querySelector('.dk-tick').setAttribute('aria-pressed', String(st.boxes[li.dataset.k] === logic.LEARNED)));
            $$('.dk-zone').forEach(z => {
                const cards = d.cards.filter(c => c.zone === z.dataset.zone), n = cards.filter(learned).length;
                const ring = z.querySelector('.dk-ring');
                ring.style.setProperty('--p', n / cards.length);
                setText(ring.firstChild, String(n));
                ring.title = `${n} of ${cards.length} learned in Practice`;
            });
            const set = filtered();
            setText($('[data-t="new"] b'), String(set.filter(c => !st.boxes[c.cmd]).length));
            setText($('[data-t="missed"] b'), String(set.filter(c => st.boxes[c.cmd] === 1).length));
            setText($('[data-t="learned"] b'), String(set.filter(learned).length));
        }

        // ---- tabs ----
        const show = v => {
            slot.dataset.view = v; st.view = v; persist();
            $$('.dk-tabs button').forEach(b => b.setAttribute('aria-selected', String(b.dataset.view === v)));
            if (v === 'practice') deal(); // re-deal so ticks made on the Sheet count
        };
        $$('.dk-tabs button').forEach(b => b.onclick = () => { show(b.dataset.view); if (b.dataset.view === 'practice') $('.dk-stage').focus({ preventScroll: true }); });

        // ---- sheet: expand a row, copy, search ----
        $('.dk-sheet').addEventListener('click', e => {
            const tick = e.target.closest('.dk-tick');
            if (tick) {
                const cmd = tick.closest('li').dataset.k, on = st.boxes[cmd] !== logic.LEARNED;
                if (on) st.boxes[cmd] = logic.LEARNED; else delete st.boxes[cmd];
                persist(); progress();
                const left = d.cards.length - d.cards.filter(learned).length;
                say(on ? (left ? `Learned: ${cmd} · ${left} to go` : 'All commands learned 🎉') : 'Unmarked: ' + cmd);
                return;
            }
            const row = e.target.closest('.dk-row'), copy = e.target.closest('.dk-copy');
            if (row) {
                const open = row.getAttribute('aria-expanded') !== 'true';
                row.setAttribute('aria-expanded', String(open));
                row.nextElementSibling.hidden = !open;
            }
            if (copy) {
                const cmd = copy.closest('li').dataset.k;
                navigator.clipboard?.writeText(cmd).then(() => say('Copied: ' + cmd), () => say('Copy blocked by the browser'));
            }
            const layer = e.target.closest('.dk-cake li');
            if (layer) {
                const cake = layer.closest('.dk-strip'), at = +layer.dataset.i, s = d.strips.find(s => s.kind === 'stack');
                cake.querySelectorAll('li').forEach(li => li.dataset.st = +li.dataset.i >= at ? 'rebuild' : 'cached');
                const secs = s.layers.slice(at).reduce((t, l) => t + l.secs, 0);
                setText(cake.querySelector('.dk-time b'), `${secs} s`);
            }
        });
        const text = c => `${c.cmd} ${c.meaning} ${c.hook} ${c.task}`.toLowerCase();
        $('.dk-search input').addEventListener('input', e => {
            const words = e.target.value.toLowerCase().split(/\s+/).filter(Boolean);
            let any = false;
            $$('.dk-zone').forEach(z => {
                let hits = 0;
                z.querySelectorAll('li').forEach(li => {
                    const c = d.cards.find(c => c.cmd === li.dataset.k);
                    const hit = words.every(w => text(c).includes(w));
                    if (hit) { hits++; delete li.dataset.miss; } else li.dataset.miss = '1';
                });
                if (hits) delete z.dataset.miss; else z.dataset.miss = '1';
                any = any || hits > 0;
            });
            $('.dk-none').hidden = any;
            if (words.length) slot.dataset.searching = '1'; else delete slot.dataset.searching;
        });

        // ---- practice: flip cards ----
        let zone = '', queue = [], flipped = false;
        const filtered = () => d.cards.filter(c => !zone || c.zone === zone);
        const card = $('.dk-card'), front = $('.dk-front'), back = $('.dk-back');
        function render() {
            card.dataset.snap = '1'; card.dataset.flipped = '0'; flipped = false; // turn back without showing the next answer
            $('.dk-again').disabled = $('.dk-got').disabled = true;
            const c = queue[0];
            if (!c) {
                const z = zoneOf(zone);
                front.style.setProperty('--z', z?.color || '#d9f99d');
                front.innerHTML = `<p class="dk-done">${ico('celebration')}</p><p class="dk-task">All ${filtered().length} cards${z ? ' in ' + esc(z.name) : ''} learned.</p><p class="dk-hint">Look them up any time in the Sheet, or reset this set to go again.</p>`;
                back.innerHTML = '';
            } else {
                const z = zoneOf(c.zone);
                front.style.setProperty('--z', z.color); back.style.setProperty('--z', z.color);
                front.innerHTML = `<p class="dk-tag">${ico(z.icon)}${esc(z.name)}${st.boxes[c.cmd] === 1 ? ' · again' : ''}</p><p class="dk-q">How do you…</p><p class="dk-task">${esc(c.task)}?</p><p class="dk-hint">${ico('touch_app')}Say it out loud, then flip</p>`;
                back.innerHTML = `<p class="dk-tag">${ico(z.icon)}${esc(z.name)}</p><code class="dk-cmd">${esc(c.cmd)}</code><p class="dk-mean">${esc(c.meaning)}</p><p class="dk-hook">${ico('lightbulb')}${esc(c.hook)}</p>`;
            }
            const stage = $('.dk-stage'); stage.style.animation = 'none'; void stage.offsetWidth; stage.style.animation = '';
            requestAnimationFrame(() => delete card.dataset.snap);
            progress();
        }
        function deal() { queue = logic.queue(filtered(), st.boxes); render(); }
        function flip() {
            if (!queue.length) return;
            flipped = !flipped; card.dataset.flipped = flipped ? '1' : '0';
            $('.dk-again').disabled = $('.dk-got').disabled = false;
        }
        function answer(ok) {
            if (!queue.length || $('.dk-got').disabled) return;
            st.boxes[queue[0].cmd] = logic.box(ok); persist();
            queue = logic.answer(queue, ok);
            render();
        }
        $('.dk-stage').addEventListener('click', flip);
        $('.dk-stage').addEventListener('keydown', e => {
            if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); flip(); }
            else if (e.key === '1') answer(false);
            else if (e.key === '2') answer(true);
        });
        $('.dk-again').onclick = () => answer(false);
        $('.dk-got').onclick = () => answer(true);
        $$('.dk-filter button').forEach(b => b.onclick = () => {
            zone = b.dataset.z;
            $$('.dk-filter button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
            deal();
        });
        $('.dk-reset').onclick = () => { filtered().forEach(c => delete st.boxes[c.cmd]); persist(); deal(); say('Progress reset for this set'); };

        show(slot.dataset.view);
        progress();
    }

    window.InfraDeck = { mount, logic };
})();
