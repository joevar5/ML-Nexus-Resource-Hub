// "Learn the core": a side panel that teaches one blog post (or paper) without leaving the list.
// Content: animations/<id>.core.json (checked by scripts/check-animations.js). Opened by any [data-core] button.
(function () {
    const DONE_KEY = 'core_done'; // ids whose quiz was answered fully right
    const TABS = [
        ['about', 'About', 'info'],
        ['problem', 'Problem', 'report'],
        ['how', 'How they solved it', 'play_circle'],
        ['math', 'Do the math', 'calculate'], // only when the file has "math"
        ['takeaways', 'Takeaways', 'lightbulb'],
        ['production', 'In production', 'factory'],
        ['quiz', 'Quiz', 'quiz']
    ];
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>').replace(/`(.+?)`/g, '<code>$1</code>');
    const doneMap = () => { try { return JSON.parse(localStorage.getItem(DONE_KEY)) || {}; } catch { return {}; } };
    const isDone = id => !!doneMap()[id];

    let root, d, id, tab = 0, answers = {}, guesses = {}, opener = null, tabs = TABS;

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
                    <nav class="cp-tabs" role="tablist"></nav>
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
            const t = e.target.closest('[data-cp], [data-tab], [data-opt], [data-gopt]');
            if (!t) return;
            if (t.dataset.cp === 'close') close();
            else if (t.dataset.cp === 'prev') show(tab - 1);
            else if (t.dataset.cp === 'next') tab === tabs.length - 1 ? close() : show(tab + 1);
            else if (t.dataset.tab) show(+t.dataset.tab);
            else if (t.dataset.opt) pick(+t.dataset.q, +t.dataset.opt);
            else if (t.dataset.gopt) guess(+t.dataset.g, +t.dataset.gopt);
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
        if (root.hidden) opener = from || document.activeElement; // a lineage chip inside the panel keeps the first opener
        try {
            const r = await fetch(`animations/${coreId}.core.json`);
            if (!r.ok) throw new Error(r.status);
            d = await r.json();
        } catch (err) {
            console.warn('Learn the core: could not load', coreId, err);
            return;
        }
        id = coreId; answers = {}; guesses = {};
        window.LessonUI?.stopScenes();
        tabs = TABS.filter(([k]) => k !== 'math' || d.math);
        root.querySelector('.cp-tabs').innerHTML = tabs.map(([k, label, icon], i) =>
            `<button type="button" role="tab" data-tab="${i}" id="cp-tab-${k}" aria-controls="cp-body"><span class="material-symbols-outlined">${icon}</span><b>${i + 1}</b><em>${label}</em></button>`).join('');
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
        const done = () => { root.hidden = true; root.querySelector('.cp-body').innerHTML = ''; window.Scene3D?.mountAll(root); };
        matchMedia('(prefers-reduced-motion: reduce)').matches ? done() : setTimeout(done, 320);
        opener?.focus?.();
    }

    const list = items => `<ul class="cp-list">${items.map((x, i) => `<li style="--i:${i}">${md(x)}</li>`).join('')}</ul>`;
    const stats = nums => `<div class="cp-stats">${nums.map(([v, l], i) => `<div class="cp-stat" style="--i:${i}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join('')}</div>`;

    const render = {
        about: () => `${d.about.map(p => `<p class="cp-p">${md(p)}</p>`).join('')}
            <h3 class="cp-h">What you'll learn</h3>
            <ul class="cp-list cp-checks">${d.learn.map((x, i) => `<li style="--i:${i}"><span class="material-symbols-outlined">check_circle</span><span>${md(x)}</span></li>`).join('')}</ul>
            ${lineageHtml()}
            ${d.sourceNote ? `<p class="cp-note"><span class="material-symbols-outlined">info</span>${esc(d.sourceNote)}</p>` : ''}`,
        problem: () => `${d.problem.numbers?.length ? stats(d.problem.numbers) : ''}<h3 class="cp-h">What was breaking</h3>${list(d.problem.text)}`,
        how: () => `${d.how.scenes ? '<div class="cp-scenes" id="cp-scenes"></div>' : ''}
            ${d.how.scene3d ? `<h3 class="cp-h">See it in 3D</h3><div data-scene3d="${esc(d.how.scene3d.name)}" data-step="${+d.how.scene3d.step || 0}"></div>` : ''}
            <h3 class="cp-h">Step by step</h3>
            <ol class="cp-steps">${d.how.steps.map((x, i) => `<li style="--i:${i}"><b>${i + 1}</b><span>${md(x)}</span></li>`).join('')}</ol>`,
        takeaways: () => `${d.predict?.length ? `<h3 class="cp-h"><span class="material-symbols-outlined">psychology_alt</span>Predict first, then see the numbers</h3>
            ${d.predict.map((q, gi) => `<div class="cp-q cp-guess" style="--i:${gi}" data-gi="${gi}">
                <p class="cp-qq">${md(q.q)}</p>
                <div class="cp-opts cp-opts-row">${q.options.map((o, oi) => `<button type="button" class="cp-opt" data-g="${gi}" data-gopt="${oi}">${md(o)}</button>`).join('')}</div>
                <p class="cp-why" hidden></p></div>`).join('')}` : ''}
            <div class="cp-reveal${d.predict?.length && Object.keys(guesses).length < d.predict.length ? ' is-locked' : ''}">${stats(d.numbers)}<h3 class="cp-h">Remember these</h3>${list(d.takeaways)}</div>`,
        math: () => mathHtml(d.math),
        production: () => `<h3 class="cp-h"><span class="material-symbols-outlined">build</span>Apply it at work</h3>${list(d.production.apply)}
            ${d.production.tradeoffs?.length ? `<h3 class="cp-h"><span class="material-symbols-outlined">balance</span>Trade-offs</h3>${list(d.production.tradeoffs)}` : ''}
            ${d.production.avoid?.length ? `<h3 class="cp-h"><span class="material-symbols-outlined">block</span>When not to use it</h3>${list(d.production.avoid)}` : ''}
            ${d.production.today ? `<h3 class="cp-h"><span class="material-symbols-outlined">compare_arrows</span>Paper → production today</h3>
                <p class="cp-p cp-small">Where it runs: ${md(d.production.today.where)}</p>
                <div class="cp-diff" role="table">${[{ what: '', paper: 'In the paper', now: 'In production today' }, ...d.production.today.rows].map((r, i) =>
                    `<div class="cp-diff-row${i ? '' : ' is-head'}" role="row" style="--i:${i}"><b role="${i ? 'rowheader' : 'columnheader'}">${md(r.what)}</b><span role="${i ? 'cell' : 'columnheader'}">${md(r.paper)}</span><span role="${i ? 'cell' : 'columnheader'}">${md(r.now)}</span></div>`).join('')}</div>` : ''}`,
        quiz: () => d.quiz.map((q, qi) => `<div class="cp-q" style="--i:${qi}" data-qi="${qi}">
                <p class="cp-qq"><b>${qi + 1}.</b> ${md(q.q)}</p>
                <div class="cp-opts">${q.options.map((o, oi) => `<button type="button" class="cp-opt" data-q="${qi}" data-opt="${oi}">${md(o)}</button>`).join('')}</div>
                <p class="cp-why" hidden></p>
            </div>`).join('') + '<p class="cp-score" aria-live="polite"></p>'
    };

    function show(i) {
        tab = Math.max(0, Math.min(tabs.length - 1, i));
        window.LessonUI?.stopScenes();
        const body = root.querySelector('.cp-body');
        body.innerHTML = `<div class="cp-pane">${render[tabs[tab][0]]()}</div>`;
        body.scrollTop = 0;
        root.querySelectorAll('[data-tab]').forEach((b, k) => {
            b.setAttribute('aria-selected', k === tab);
            b.tabIndex = k === tab ? 0 : -1;
            b.classList.toggle('is-past', k < tab);
        });
        body.setAttribute('aria-labelledby', `cp-tab-${tabs[tab][0]}`);
        root.querySelector('.cp').classList.toggle('is-how', tabs[tab][0] === 'how'); // the player needs the room the hook takes
        root.querySelector('[data-cp="prev"]').disabled = tab === 0;
        root.querySelector('.cp-next').innerHTML = tab === tabs.length - 1 ? 'Done<span class="material-symbols-outlined">check</span>' : `${tabs[tab + 1][1]}<span class="material-symbols-outlined">arrow_forward</span>`;
        if (tabs[tab][0] === 'how' && d.how.scenes) window.LessonUI?.mountScenes(body.querySelector('#cp-scenes'), 'animations/' + d.how.scenes);
        window.Scene3D?.mountAll(body); // also frees the last tab's 3D model
        if (tabs[tab][0] === 'math') mountMath(body);
        if (tabs[tab][0] === 'takeaways') Object.entries(guesses).forEach(([g, o]) => markBox(body.querySelector(`.cp-guess[data-gi="${g}"]`), d.predict[g], o));
        if (tabs[tab][0] === 'quiz') { Object.entries(answers).forEach(([q, o]) => mark(+q, o)); score(); }
    }

    function pick(qi, oi) {
        if (answers[qi] != null) return; // first answer counts
        answers[qi] = oi;
        mark(qi, oi);
        root.querySelector(`.cp-q[data-qi="${qi}"] .cp-why`)?.focus({ preventScroll: true }); // the clicked button is now disabled
        if (score() === d.quiz.length) {
            const m = doneMap(); m[id] = Date.now(); try { localStorage.setItem(DONE_KEY, JSON.stringify(m)); } catch (e) { }
            document.querySelectorAll(`[data-card-core="${CSS.escape(id)}"]`).forEach(c => c.classList.add('is-done'));
            document.dispatchEvent(new CustomEvent('core-done', { detail: id }));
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

    // a guess never counts toward "learned"; all guesses made unlocks the numbers under them
    function guess(gi, oi) {
        if (guesses[gi] != null) return;
        guesses[gi] = oi;
        const box = root.querySelector(`.cp-guess[data-gi="${gi}"]`);
        markBox(box, d.predict[gi], oi);
        box.querySelector('.cp-why').focus({ preventScroll: true });
        if (Object.keys(guesses).length === d.predict.length) root.querySelector('.cp-reveal')?.classList.remove('is-locked');
    }

    const mark = (qi, oi) => markBox(root.querySelector(`.cp-q[data-qi="${qi}"]`), d.quiz[qi], oi);
    function markBox(box, q, oi) {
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

    // "Read before / Read next" chips; the host page sets CorePanel.lineage(id) → { before: [], after: [] } of { title, core?, href? }
    function lineageHtml() {
        const l = window.CorePanel.lineage?.(id);
        if (!l || !(l.before?.length || l.after?.length)) return '';
        const chip = p => p.core
            ? `<button type="button" class="cp-chip" data-core="${esc(p.core)}"><span class="material-symbols-outlined">school</span>${esc(p.title)}</button>`
            : `<a class="cp-chip" href="${esc(p.href)}" target="_blank" rel="noopener noreferrer">${esc(p.title)}<span class="material-symbols-outlined">arrow_outward</span></a>`;
        const row = (label, ps) => ps?.length ? `<div class="cp-lin-row"><span>${label}</span>${ps.map(chip).join('')}</div>` : '';
        return `<h3 class="cp-h"><span class="material-symbols-outlined">account_tree</span>Reading path</h3><div class="cp-lin">${row('Read before', l.before)}${row('Read next', l.after)}</div>`;
    }

    // "Do the math": inputs (sliders/selects) and named "values" feed the bars, limit and verdict formulas.
    // The formulas are JS expressions from our own same-origin JSON files, compiled once per tab view.
    const num = v => !isFinite(v) ? '—' : Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) < 0.1 ? v.toPrecision(2) : Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
    const fn = (names, expr) => new Function(...names, `return (${expr});`);
    function mathModel(m) {
        const ids = m.inputs.map(x => x.id), vnames = Object.keys(m.values || {}), names = [...ids, ...vnames];
        const vfs = vnames.map((k, i) => fn([...ids, ...vnames.slice(0, i)], m.values[k]));
        const bars = m.bars.map(b => fn(names, b.expr)), lim = m.limit && fn(names, m.limit.expr);
        const verdicts = (m.verdict || []).map(v => [fn(names, v.when), v.text]);
        return inputVals => {
            const all = [...inputVals];
            vfs.forEach(f => all.push(f(...all)));
            const scope = Object.fromEntries(names.map((k, i) => [k, all[i]]));
            const v = bars.map(f => f(...all)), L = lim ? lim(...all) : null;
            const hit = verdicts.find(([f]) => f(...all));
            const text = hit ? hit[1].replace(/\{(\w+)\}/g, (_, k) => num(k === 'limit' ? L : /^b\d+$/.test(k) ? v[+k.slice(1)] : scope[k])) : '';
            return { bars: v, limit: L, text };
        };
    }
    function mathHtml(m) {
        const input = x => x.options
            ? `<label class="cp-in"><span>${esc(x.label)}</span><select data-in="${x.id}">${x.options.map((o, i) => `<option value="${i}"${i === x.value ? ' selected' : ''}>${esc(o)}</option>`).join('')}</select></label>`
            : `<label class="cp-in"><span>${esc(x.label)}</span><input type="range" data-in="${x.id}" min="${x.min}" max="${x.max}" step="${x.step}" value="${x.value}"><output>${esc(x.value)}${x.unit ? ' ' + esc(x.unit) : ''}</output></label>`;
        return `<p class="cp-p">${md(m.intro)}</p>
            <div class="cp-formula"><code>${esc(m.formula)}</code>${m.legend ? `<small>${md(m.legend)}</small>` : ''}</div>
            <div class="cp-calc">${m.inputs.map(input).join('')}</div>
            <div class="cp-bars">${m.bars.map((b, i) => `<div class="cp-bar" data-bar="${i}"><span class="cp-bar-l">${esc(b.label)}</span><span class="cp-bar-t"><i></i>${m.limit ? '<s></s>' : ''}</span><b></b></div>`).join('')}
                ${m.limit ? `<p class="cp-limit"><s></s>${esc(m.limit.label)}</p>` : ''}</div>
            <p class="cp-verdict" aria-live="polite"></p>
            ${m.note ? `<p class="cp-note"><span class="material-symbols-outlined">info</span>${md(m.note)}</p>` : ''}`;
    }
    function mountMath(body) {
        const m = d.math, run = mathModel(m);
        const update = () => {
            const vals = m.inputs.map(x => +body.querySelector(`[data-in="${x.id}"]`).value);
            m.inputs.forEach((x, i) => { const o = body.querySelector(`[data-in="${x.id}"] + output`); if (o) o.textContent = `${num(vals[i])}${x.unit ? ' ' + x.unit : ''}`; });
            const r = run(vals), top = Math.max(r.limit ?? 0, ...r.bars.filter(isFinite)) * 1.05 || 1;
            body.querySelectorAll('.cp-bar').forEach((el, i) => {
                el.querySelector('i').style.width = `${Math.max(0, Math.min(100, (r.bars[i] / top) * 100))}%`;
                el.querySelector('b').textContent = `${num(r.bars[i])} ${m.bars[i].unit || ''}`;
                el.classList.toggle('is-over', r.limit != null && r.bars[i] > r.limit);
                if (r.limit != null) el.querySelector('s').style.left = `${(r.limit / top) * 100}%`;
            });
            body.querySelector('.cp-verdict').innerHTML = md(r.text);
        };
        body.querySelector('.cp-calc').addEventListener('input', update);
        body.querySelector('.cp-calc').addEventListener('change', update);
        update();
    }

    document.addEventListener('click', e => {
        const b = e.target.closest('[data-core]');
        if (b) { e.preventDefault(); open(b.dataset.core, b); }
    });

    window.CorePanel = { open, close, isDone, lineage: null };
})();
