// Interview Room: a mock interview played one question at a time (rounds → question → self-check → follow-up → rating).
// Data: animations/<track>/*.interview.json, linked by `interview:` in a page's YAML header; lesson-ui.js mounts it.
// Note: the Tailwind CDN rescans the page on class changes, so state lives in data-* attributes and text nodes.
(function () {
    const RATES = [['nailed', 'Nailed it', 'sentiment_very_satisfied'], ['partly', 'Partly', 'sentiment_neutral'], ['missed', 'Missed it', 'sentiment_dissatisfied']];
    // Pure helpers, tested by check-animations.
    const logic = {
        // Suggested rating from how many key points you ticked.
        suggest: (ticked, total) => ticked >= total ? 'nailed' : ticked >= Math.ceil(total / 2) ? 'partly' : 'missed',
        // Where "Continue" goes: the first unrated question, else the first one not nailed, else the first.
        next: (qs, r) => qs.find(q => !r[q.n]) || qs.find(q => r[q.n] !== 'nailed') || qs[0],
        clock: s => `${s < 0 ? '-' : ''}${Math.floor(Math.abs(s) / 60)}:${String(Math.abs(s) % 60).padStart(2, '0')}`,
    };
    if (typeof module !== 'undefined') { module.exports = logic; return; }

    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const fmt = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) || d; } catch (e) { return d; } };
    const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode: progress just isn't kept */ } };
    const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
    const link = p => '#' + encodeURIComponent(p);

    async function mount(slot, url) {
        let d;
        try { d = await (await fetch(url)).json(); } catch (e) { slot.innerHTML = '<p class="iv-err">The interview room did not load. Use the written version below.</p>'; return; }
        const key = 'interview:' + url, st = load(key, {});
        st.r = st.r || {}; st.notes = st.notes || {}; st.checks = st.checks || {};
        const persist = () => save(key, st);
        const qs = d.questions, rounds = d.rounds, secs = (d.minutes || 2) * 60;
        const inRound = id => qs.filter(q => q.round === id);
        const roundOf = q => rounds.find(r => r.id === q.round);
        let timer = null, typing = null, cur = null;
        const stopClocks = () => { clearInterval(timer); clearInterval(typing); timer = typing = null; };
        slot.className = 'iv';
        const $ = s => slot.querySelector(s), $$ = s => [...slot.querySelectorAll(s)];
        const top = () => { const y = slot.getBoundingClientRect().top; if (y < 70 || y > innerHeight * .6) slot.scrollIntoView({ behavior: calm() ? 'auto' : 'smooth', block: 'start' }); };

        // ---------- lobby ----------
        function lobby() {
            stopClocks(); cur = null; slot.dataset.view = 'lobby';
            const count = k => qs.filter(q => st.r[q.n] === k).length, rated = qs.filter(q => st.r[q.n]).length;
            slot.innerHTML = `
                <div class="iv-hero">
                    <div>
                        <p class="iv-eyebrow">${ico('mic')}Interview room</p>
                        <h2 class="iv-title">${esc(d.title)}</h2>
                        <p class="iv-tag">${esc(d.tagline)}</p>
                        <div class="iv-row">
                            <button type="button" class="iv-btn iv-primary" data-go="continue">${ico('play_arrow')}${rated ? 'Continue' : 'Start the interview'}</button>
                            <button type="button" class="iv-btn" data-go="random">${ico('shuffle')}Random question</button>
                        </div>
                    </div>
                    <div class="iv-meter" style="--p:${count('nailed') / qs.length}">
                        <div class="iv-ring"><b>${count('nailed')}</b><span>of ${qs.length} nailed</span></div>
                        <ul class="iv-legend">${RATES.map(([k, l]) => `<li data-r="${k}"><i></i>${l}<b>${count(k)}</b></li>`).join('')}</ul>
                    </div>
                </div>
                <ol class="iv-shape" aria-label="The shape of a strong answer">${(d.shape || []).map((s, i) => `<li style="--i:${i}"><b>${i + 1}</b>${esc(s)}</li>`).join('')}</ol>
                <div class="iv-rounds">${rounds.map((r, i) => {
                    const list = inRound(r.id), n = list.filter(q => st.r[q.n] === 'nailed').length;
                    return `<section class="iv-round" style="--z:${esc(r.color)};--i:${i}">
                        <header><span class="iv-zico">${ico(r.icon)}</span><div><p class="iv-rno">Round ${i + 1}</p><p class="iv-rname">${esc(r.name)}</p></div></header>
                        <p class="iv-rhook">${esc(r.hook)}</p>
                        <div class="iv-rdots">${list.map(q => `<button type="button" data-q="${q.n}" data-r="${st.r[q.n] || ''}" title="${esc(q.topic)}"><span>${esc(q.topic)}</span></button>`).join('')}</div>
                        <footer><span>${list.length} questions · ${n} nailed</span><button type="button" class="iv-btn iv-small" data-round="${esc(r.id)}">${list.some(q => st.r[q.n]) ? 'Resume' : 'Start'}${ico('arrow_forward')}</button></footer>
                    </section>`;
                }).join('')}</div>
                ${rated ? '<p class="iv-reset"><button type="button" data-go="reset">Reset my answers and ratings</button></p>' : ''}`;
        }

        // ---------- one question ----------
        function room(q, stage) {
            stopClocks(); cur = q;
            const r = roundOf(q), list = inRound(r.id), i = list.indexOf(q), checks = st.checks[q.n] || [];
            slot.dataset.view = 'room';
            slot.dataset.stage = stage || (st.r[q.n] ? 'review' : 'ask');
            slot.style.setProperty('--z', r.color);
            slot.innerHTML = `
                <div class="iv-top">
                    <button type="button" class="iv-ghost" data-go="lobby">${ico('grid_view')}All rounds</button>
                    <span class="iv-chip">${ico(r.icon)}Round ${rounds.indexOf(r) + 1} · ${esc(r.name)}</span>
                    <div class="iv-dots" role="group" aria-label="Questions in this round">${list.map((x, j) => `<button type="button" data-q="${x.n}" data-r="${st.r[x.n] || ''}" ${x === q ? 'aria-current="true"' : ''} aria-label="Question ${j + 1}: ${esc(x.topic)}"></button>`).join('')}</div>
                    <button type="button" class="iv-timer" data-t="idle" title="Answer out loud in ${d.minutes || 2} minutes">${ico('timer')}<b>${logic.clock(secs)}</b></button>
                </div>
                <div class="iv-msg iv-them"><span class="iv-ava">${ico('support_agent')}</span>
                    <div class="iv-bubble"><p class="iv-who">Interviewer · question ${i + 1} of ${list.length} · ${esc(q.topic)}</p><p class="iv-say">${stage === 'review' || st.r[q.n] ? esc(q.ask) : ''}</p></div></div>
                <div class="iv-turn">
                    <label class="iv-label" for="iv-note">Your turn <span>Answer out loud, then jot the key points. Saved in this browser.</span></label>
                    <textarea id="iv-note" class="iv-note" rows="4" placeholder="${esc((d.shape || []).join(' → '))}">${esc(st.notes[q.n] || '')}</textarea>
                    <p class="iv-hint" hidden>${ico('psychology')}<span><b>They're testing:</b> ${fmt(q.test)}</span></p>
                    <div class="iv-row">
                        <button type="button" class="iv-btn" data-act="hint">${ico('lightbulb')}Hint</button>
                        <button type="button" class="iv-btn iv-primary" data-act="reveal">${ico('visibility')}Show the strong answer</button>
                    </div>
                </div>
                <div class="iv-answer">
                    <p class="iv-test">${ico('psychology')}<span><b>They're testing:</b> ${fmt(q.test)}</span></p>
                    <div class="iv-pair">
                        <section class="iv-card iv-plain"><h4>${ico('lightbulb')}In plain words</h4><p>${fmt(q.plain)}</p></section>
                        <section class="iv-card iv-short"><h4>${ico('bolt')}The short answer</h4><p>${fmt(q.short)}</p><p class="iv-num">${ico('tag')}<span>${fmt(q.remember)}</span></p></section>
                    </div>
                    <section class="iv-card iv-check">
                        <h4>${ico('checklist')}Did you cover these? <span class="iv-count"><b>${checks.length}</b> / ${q.points.length}</span></h4>
                        <ul>${q.points.map((p, j) => `<li><button type="button" class="iv-pt" data-j="${j}" aria-pressed="${checks.includes(j)}"><span class="iv-box">${ico('check')}</span><span>${p.label ? `<b>${fmt(p.label)}</b> ` : ''}${fmt(p.text)}</span></button></li>`).join('')}</ul>
                    </section>
                    <section class="iv-follow" data-shown="${st.r[q.n] ? 1 : 0}">
                        <p class="iv-h">${ico('forum')}Then they push one level deeper</p>
                        <div class="iv-msg iv-them"><span class="iv-ava">${ico('support_agent')}</span><div class="iv-bubble"><p class="iv-who">Interviewer</p><p>${fmt(q.follow.q)}</p></div></div>
                        <button type="button" class="iv-btn" data-act="follow">${ico('chat')}Show a strong reply</button>
                        <div class="iv-msg iv-you"><div class="iv-bubble"><p class="iv-who">A strong reply</p><p>${fmt(q.follow.a)}</p></div><span class="iv-ava">${ico('person')}</span></div>
                    </section>
                    <section class="iv-card iv-red"><h4>${ico('flag')}Red flag: the answer that loses points</h4><p>${fmt(q.red)}</p></section>
                    <div class="iv-links">
                        <a href="${link(q.learn.path)}">${ico('menu_book')}<span><small>Learn it</small>${esc(q.learn.label)}</span></a>
                        <a href="${link(q.practice.path)}">${ico('sports_esports')}<span><small>Practise it</small>${esc(q.practice.label)}</span></a>
                    </div>
                    <div class="iv-rate"><p>How did you do?</p>${RATES.map(([k, l, ic], j) => `<button type="button" data-rate="${k}" aria-pressed="${st.r[q.n] === k}">${ico(ic)}${l}<kbd>${j + 1}</kbd></button>`).join('')}</div>
                </div>
                <div class="iv-nav">
                    <button type="button" class="iv-ghost" data-go="prev" ${i === 0 ? 'disabled' : ''}>${ico('chevron_left')}Previous</button>
                    <button type="button" class="iv-ghost" data-go="next">${i === list.length - 1 ? 'Round summary' : 'Next question'}${ico('chevron_right')}</button>
                </div>`;
            suggest();
            if (slot.dataset.stage === 'ask') say(q.ask);
            top();
        }
        function say(text) { // the interviewer "speaks": a quick typewriter
            const p = $('.iv-say');
            if (calm()) { p.textContent = text; return; }
            p.textContent = ''; const node = p.appendChild(document.createTextNode('')); let k = 0;
            typing = setInterval(() => { k += 2; node.data = text.slice(0, k); if (k >= text.length) { clearInterval(typing); typing = null; } }, 14);
        }
        function reveal() {
            clearInterval(typing); typing = null; $('.iv-say').textContent = cur.ask;
            slot.dataset.stage = 'review';
            const a = $('.iv-answer'); if (a) a.scrollIntoView({ behavior: calm() ? 'auto' : 'smooth', block: 'start' });
        }
        function suggest() {
            const n = (st.checks[cur.n] || []).length, s = logic.suggest(n, cur.points.length);
            $$('.iv-rate button').forEach(b => b.dataset.suggest = b.dataset.rate === s ? '1' : '');
            const c = $('.iv-count b'); if (c) c.firstChild ? c.firstChild.data = String(n) : (c.textContent = String(n));
        }
        function rate(k) {
            st.r[cur.n] = k; persist();
            const list = inRound(cur.round), nxt = list.slice(list.indexOf(cur) + 1).find(q => !st.r[q.n]) || list.find(q => !st.r[q.n]);
            nxt ? room(nxt) : summary(roundOf(cur));
        }

        // ---------- round summary ----------
        function summary(r) {
            stopClocks(); cur = null; slot.dataset.view = 'done';
            const list = inRound(r.id), ri = rounds.indexOf(r), next = rounds[ri + 1], weak = list.filter(q => st.r[q.n] !== 'nailed');
            slot.style.setProperty('--z', r.color);
            slot.innerHTML = `
                <div class="iv-done">
                    <p class="iv-eyebrow">${ico('emoji_events')}Round ${ri + 1} complete</p>
                    <h2 class="iv-title">${esc(r.name)}</h2>
                    <ul class="iv-score">${list.map(q => `<li><button type="button" data-q="${q.n}"><span>${esc(q.topic)}</span><em data-r="${st.r[q.n] || ''}">${esc((RATES.find(x => x[0] === st.r[q.n]) || [, 'Not rated'])[1])}</em></button></li>`).join('')}</ul>
                    <div class="iv-row">
                        ${weak.length ? `<button type="button" class="iv-btn" data-q="${weak[0].n}">${ico('replay')}Retry the ${weak.length} not nailed</button>` : ''}
                        ${next ? `<button type="button" class="iv-btn iv-primary" data-round="${esc(next.id)}">${ico('arrow_forward')}Round ${ri + 2}: ${esc(next.name)}</button>` : ''}
                        <button type="button" class="iv-btn" data-go="lobby">${ico('grid_view')}All rounds</button>
                    </div>
                </div>`;
            top();
        }

        // ---------- events ----------
        const byN = n => qs.find(q => q.n === +n);
        slot.addEventListener('click', e => {
            const t = e.target.closest('button'); if (!t) return;
            const go = t.dataset.go, act = t.dataset.act;
            if (t.dataset.q) return room(byN(t.dataset.q));
            if (t.dataset.round) { const list = inRound(t.dataset.round); return room(logic.next(list, st.r)); }
            if (t.dataset.rate) return rate(t.dataset.rate);
            if (go === 'lobby') { lobby(); return top(); }
            if (go === 'continue') return room(logic.next(qs, st.r));
            if (go === 'random') { const pool = qs.filter(q => st.r[q.n] !== 'nailed'); return room((pool.length ? pool : qs)[Math.floor(Math.random() * (pool.length || qs.length))]); }
            if (go === 'reset') { if (confirm('Clear your notes, ticks and ratings?')) { st.r = {}; st.notes = {}; st.checks = {}; persist(); lobby(); } return; }
            if (go === 'prev' || go === 'next') {
                const list = inRound(cur.round), j = list.indexOf(cur) + (go === 'next' ? 1 : -1);
                return j >= list.length ? summary(roundOf(cur)) : room(list[Math.max(0, j)]);
            }
            if (act === 'hint') { $('.iv-hint').hidden = false; t.disabled = true; return; }
            if (act === 'reveal') return reveal();
            if (act === 'follow') { $('.iv-follow').dataset.shown = '1'; return; }
            if (t.classList.contains('iv-pt')) {
                const j = +t.dataset.j, c = st.checks[cur.n] = st.checks[cur.n] || [], on = !c.includes(j);
                on ? c.push(j) : c.splice(c.indexOf(j), 1); t.setAttribute('aria-pressed', String(on)); persist(); return suggest();
            }
            if (t.classList.contains('iv-timer')) {
                if (timer) { clearInterval(timer); timer = null; t.dataset.t = 'idle'; return; }
                let left = +(t.dataset.left || secs); t.dataset.t = 'run';
                timer = setInterval(() => {
                    left--; t.dataset.left = left; t.querySelector('b').textContent = logic.clock(left);
                    if (left <= 0) t.dataset.t = 'over';
                    if (!slot.isConnected) stopClocks();
                }, 1000);
            }
        });
        slot.addEventListener('input', e => { if (e.target.classList.contains('iv-note') && cur) { st.notes[cur.n] = e.target.value; persist(); } });
        const keys = e => {
            if (!slot.isConnected) return document.removeEventListener('keydown', keys);
            if (slot.dataset.view !== 'room' || /TEXTAREA|INPUT/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
            if (slot.dataset.stage === 'review' && /^[123]$/.test(e.key)) { e.preventDefault(); rate(RATES[+e.key - 1][0]); }
            else if (slot.dataset.stage === 'ask' && e.key === 'Enter' && !e.target.closest('button')) { e.preventDefault(); reveal(); }
            else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { const b = $(`[data-go="${e.key === 'ArrowRight' ? 'next' : 'prev'}"]`); if (b && !b.disabled) b.click(); }
        };
        document.addEventListener('keydown', keys);
        lobby();
    }

    window.InfraInterview = { mount };
})();
