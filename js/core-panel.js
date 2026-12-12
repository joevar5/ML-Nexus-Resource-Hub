// "Learn the core": a side panel that teaches one blog post (or paper) without leaving the list.
// Content: animations/<id>.core.json (checked by scripts/check-animations.js). Opened by any [data-core] button.
(function () {
    const DONE_KEY = 'core_done'; // ids whose quiz was answered fully right
    const TABS = [
        ['about', 'About', 'info'],
        ['problem', 'Problem', 'report'],
        ['how', 'How they solved it', 'play_circle'],
        ['takeaways', 'Takeaways', 'lightbulb'],
        ['production', 'In production', 'factory'],
        ['quiz', 'Quiz', 'quiz']
    ];
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const doneMap = () => { try { return JSON.parse(localStorage.getItem(DONE_KEY)) || {}; } catch { return {}; } };
    const isDone = id => !!doneMap()[id];

    let root, d, id, tab = 0, answers = {}, opener = null;

    function build() {
        root = document.createElement('div');
        root.id = 'core-panel';
        root.hidden = true;
        root.innerHTML = `
            <div class="cp-backdrop" data-cp="close"></div>
            <aside class="cp" role="dialog" aria-modal="true" aria-labelledby="cp-title">
                <header class="cp-head">
                    <div class="cp-meta"></div>
                    <button type="button" class="cp-x" data-cp="close" aria-label="Close"><span class="material-symbols-outlined">close</span></button>
                    <h2 id="cp-title" class="cp-title" tabindex="-1"></h2>
                    <p class="cp-hook"></p>
                    <nav class="cp-tabs" role="tablist">${TABS.map(([k, label, icon], i) =>
                        `<button type="button" role="tab" data-tab="${i}" id="cp-tab-${k}" aria-controls="cp-body"><span class="material-symbols-outlined">${icon}</span><b>${i + 1}</b><em>${label}</em></button>`).join('')}</nav>
                </header>
                <div class="cp-body" id="cp-body" role="tabpanel" tabindex="0"></div>
                <footer class="cp-foot">
                    <button type="button" class="cp-btn" data-cp="prev"><span class="material-symbols-outlined">arrow_back</span>Back</button>
                    <a class="cp-src" target="_blank" rel="noopener noreferrer">Read original<span class="material-symbols-outlined">arrow_outward</span></a>
                    <button type="button" class="cp-btn cp-next" data-cp="next">Next<span class="material-symbols-outlined">arrow_forward</span></button>
                </footer>
            </aside>`;
        document.body.appendChild(root);
        root.addEventListener('click', e => {
            const t = e.target.closest('[data-cp], [data-tab], [data-opt]');
            if (!t) return;
            if (t.dataset.cp === 'close') close();
            else if (t.dataset.cp === 'prev') show(tab - 1);
            else if (t.dataset.cp === 'next') tab === TABS.length - 1 ? close() : show(tab + 1);
            else if (t.dataset.tab) show(+t.dataset.tab);
            else if (t.dataset.opt) pick(+t.dataset.q, +t.dataset.opt);
        });
        // on document, capture phase: focus can fall to <body> when an answered quiz button gets disabled
        document.addEventListener('keydown', e => {
            if (root.hidden) return;
            if (e.key === 'Escape') { e.stopPropagation(); close(); }
            else if (e.key === 'Tab') trap(e);
            else if (e.target.closest('.cp-tabs') && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
                show(tab + (e.key === 'ArrowRight' ? 1 : -1));
                root.querySelector(`[data-tab="${tab}"]`).focus();
            }
        }, true);
    }

    // keep keyboard focus inside the open dialog
    function trap(e) {
        const f = [...root.querySelectorAll('.cp button, .cp a[href], .cp [tabindex="0"]')].filter(el => el.offsetParent);
        if (!f.length) return;
        if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f[f.length - 1].focus(); }
        else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { e.preventDefault(); f[0].focus(); }
    }

    async function open(coreId, from) {
        if (!root) build();
        opener = from || document.activeElement;
        try {
            const r = await fetch(`animations/${coreId}.core.json`);
            if (!r.ok) throw new Error(r.status);
            d = await r.json();
        } catch (err) {
            console.warn('Learn the core: could not load', coreId, err);
            return;
        }
        id = coreId; answers = {};
        root.querySelector('.cp-meta').innerHTML = `<span class="cp-team">${esc(d.team)}</span><span>${esc(d.date)}</span>${d.read ? `<span>${esc(d.read)} read</span>` : ''}`;
        root.querySelector('.cp-title').textContent = d.title;
        root.querySelector('.cp-hook').textContent = d.hook;
        root.querySelector('.cp-src').href = d.link;
        root.hidden = false;
        document.documentElement.classList.add('cp-open');
        requestAnimationFrame(() => root.classList.add('is-in'));
        show(0);
        root.querySelector('.cp-title').focus();
    }

    function close() {
        if (!root || root.hidden) return;
        window.LessonUI?.stopScenes();
        root.classList.remove('is-in');
        document.documentElement.classList.remove('cp-open');
        const done = () => { root.hidden = true; root.querySelector('.cp-body').innerHTML = ''; };
        matchMedia('(prefers-reduced-motion: reduce)').matches ? done() : setTimeout(done, 320);
        opener?.focus?.();
    }

    const list = items => `<ul class="cp-list">${items.map((x, i) => `<li style="--i:${i}">${md(x)}</li>`).join('')}</ul>`;
    const stats = nums => `<div class="cp-stats">${nums.map(([v, l], i) => `<div class="cp-stat" style="--i:${i}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join('')}</div>`;

    const render = {
        about: () => `${d.about.map(p => `<p class="cp-p">${md(p)}</p>`).join('')}
            <h3 class="cp-h">What you'll learn</h3>
            <ul class="cp-list cp-checks">${d.learn.map((x, i) => `<li style="--i:${i}"><span class="material-symbols-outlined">check_circle</span><span>${md(x)}</span></li>`).join('')}</ul>
            ${d.sourceNote ? `<p class="cp-note"><span class="material-symbols-outlined">info</span>${esc(d.sourceNote)}</p>` : ''}`,
        problem: () => `${d.problem.numbers?.length ? stats(d.problem.numbers) : ''}<h3 class="cp-h">What was breaking</h3>${list(d.problem.text)}`,
        how: () => `${d.how.scenes ? '<div class="cp-scenes" id="cp-scenes"></div>' : ''}
            <h3 class="cp-h">Step by step</h3>
            <ol class="cp-steps">${d.how.steps.map((x, i) => `<li style="--i:${i}"><b>${i + 1}</b><span>${md(x)}</span></li>`).join('')}</ol>`,
        takeaways: () => `${stats(d.numbers)}<h3 class="cp-h">Remember these</h3>${list(d.takeaways)}`,
        production: () => `<h3 class="cp-h"><span class="material-symbols-outlined">build</span>Apply it at work</h3>${list(d.production.apply)}
            ${d.production.tradeoffs?.length ? `<h3 class="cp-h"><span class="material-symbols-outlined">balance</span>Trade-offs</h3>${list(d.production.tradeoffs)}` : ''}
            ${d.production.avoid?.length ? `<h3 class="cp-h"><span class="material-symbols-outlined">block</span>When not to use it</h3>${list(d.production.avoid)}` : ''}`,
        quiz: () => d.quiz.map((q, qi) => `<div class="cp-q" style="--i:${qi}" data-qi="${qi}">
                <p class="cp-qq"><b>${qi + 1}.</b> ${md(q.q)}</p>
                <div class="cp-opts">${q.options.map((o, oi) => `<button type="button" class="cp-opt" data-q="${qi}" data-opt="${oi}">${md(o)}</button>`).join('')}</div>
                <p class="cp-why" hidden></p>
            </div>`).join('') + '<p class="cp-score" aria-live="polite"></p>'
    };

    function show(i) {
        tab = Math.max(0, Math.min(TABS.length - 1, i));
        window.LessonUI?.stopScenes();
        const body = root.querySelector('.cp-body');
        body.innerHTML = `<div class="cp-pane">${render[TABS[tab][0]]()}</div>`;
        body.scrollTop = 0;
        root.querySelectorAll('[data-tab]').forEach((b, k) => {
            b.setAttribute('aria-selected', k === tab);
            b.tabIndex = k === tab ? 0 : -1;
            b.classList.toggle('is-past', k < tab);
        });
        body.setAttribute('aria-labelledby', `cp-tab-${TABS[tab][0]}`);
        root.querySelector('.cp').classList.toggle('is-how', TABS[tab][0] === 'how'); // the player needs the room the hook takes
        root.querySelector('[data-cp="prev"]').disabled = tab === 0;
        root.querySelector('.cp-next').innerHTML = tab === TABS.length - 1 ? 'Done<span class="material-symbols-outlined">check</span>' : `${TABS[tab + 1][1]}<span class="material-symbols-outlined">arrow_forward</span>`;
        if (TABS[tab][0] === 'how' && d.how.scenes) window.LessonUI?.mountScenes(body.querySelector('#cp-scenes'), 'animations/' + d.how.scenes);
        if (TABS[tab][0] === 'quiz') { Object.entries(answers).forEach(([q, o]) => mark(+q, o)); score(); }
    }

    function pick(qi, oi) {
        if (answers[qi] != null) return; // first answer counts
        answers[qi] = oi;
        mark(qi, oi);
        root.querySelector(`.cp-q[data-qi="${qi}"] .cp-why`).focus({ preventScroll: true }); // the clicked button is now disabled
        if (score() === d.quiz.length) {
            const m = doneMap(); m[id] = Date.now(); localStorage.setItem(DONE_KEY, JSON.stringify(m));
            document.querySelectorAll(`[data-card-core="${CSS.escape(id)}"]`).forEach(c => c.classList.add('is-done'));
        }
    }

    // shows the result once every question is answered; returns how many were right
    function score() {
        const right = d.quiz.filter((q, k) => answers[k] === q.answer).length;
        if (Object.keys(answers).length < d.quiz.length) return -1;
        root.querySelector('.cp-score').innerHTML = right === d.quiz.length
            ? `<span class="material-symbols-outlined">verified</span>All ${right} right. Marked as learned.`
            : `${right} of ${d.quiz.length} right. Re-read the tabs and reopen to try again.`;
        return right;
    }

    function mark(qi, oi) {
        const box = root.querySelector(`.cp-q[data-qi="${qi}"]`), q = d.quiz[qi];
        if (!box) return;
        box.querySelectorAll('.cp-opt').forEach((b, k) => {
            b.disabled = true;
            b.classList.toggle('is-right', k === q.answer);
            b.classList.toggle('is-wrong', k === oi && oi !== q.answer);
        });
        const why = box.querySelector('.cp-why');
        why.hidden = false;
        why.tabIndex = -1;
        why.innerHTML = `<b>${oi === q.answer ? 'Correct.' : 'Not quite.'}</b> ${md(q.why)}`;
    }

    document.addEventListener('click', e => {
        const b = e.target.closest('[data-core]');
        if (b) { e.preventDefault(); open(b.dataset.core, b); }
    });

    window.CorePanel = { open, close, isDone };
})();
