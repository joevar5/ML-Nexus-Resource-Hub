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
        moderation() {
            // Posts stream through a classifier gate; harmful ones drop into the removal bin.
            const post = (i, bad) => `<g class="a-post${bad ? ' a-bad' : ''}" style="--d:${-i}s"><rect x="-40" y="83" width="34" height="24" rx="3"/><line x1="-35" y1="91" x2="-14" y2="91"/><line x1="-35" y1="99" x2="-20" y2="99"/>${bad ? '<circle cx="-11" cy="99" r="3"/>' : ''}</g>`;
            return `<line x1="10" y1="95" x2="370" y2="95" class="a-axis"/><rect x="158" y="160" width="64" height="38" rx="4" class="a-bin"/>`
                + [0, 1, 2, 3, 4, 5].map(i => post(i, i === 1 || i === 4)).join('')
                + `<rect x="172" y="62" width="36" height="66" rx="6" class="a-hi-box"/><line x1="190" y1="128" x2="190" y2="158" class="a-flow"/>`;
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

    // One reading time per page: the header's `read:` or the word count. Games and labs aren't read, so they show none.
    function metaRow(meta) {
        const played = meta.sim || meta.lab || meta.arena || meta.deck || meta.interview;
        const level = meta.level ? `<span class="pill pill-level pill-${esc(meta.level.toLowerCase())}">${esc(meta.level)}</span>` : '';
        return `<div class="lesson-meta">${played ? '' : `<span class="material-symbols-outlined">schedule</span>${esc(meta.read)} min read${level ? '<span class="dot">·</span>' : ''}`}${level}</div>`;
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
        // The course Introduction leads to the Phase 1 plan, not to the first file of Phase 1
        if (/\/Introduction\//.test(filePath)) list.splice(i + 1, 0, ...list.filter(f => /\/Phase 1\b.*learning-plan\.md$/.test(f.path)));
        const link = (f, dir) => f ? `<a class="lesson-nav-${dir}" href="#${toHash(f.path)}"><span>${dir === 'prev' ? 'Previous' : 'Next'} lesson</span>${esc(f.name.replace(/^Exercise\b/i, 'Build Lab'))}</a>` : '<span></span>';
        return `<nav class="lesson-nav">${link(list[i - 1], 'prev')}${link(list[i + 1], 'next')}</nav>`;
    }

    // ---------- Course path: Phase plan → mission → module → lessons → exercises → quiz → project ----------
    // The phase's *-learning-plan.md lists the order in its header as "path:" (module and project folders).
    const plans = new Map();
    // Phase 1 keeps lessons in lecture-notes/; Phase 2 keeps them as top-level .md files in the module
    const RANK = { 'lecture-notes': 1, labs: 2, exercises: 2, 'build-lab': 2, quizzes: 3 };
    const KIND = { 0: 'Module', 1: 'Lesson', 2: 'Build Lab', 3: 'Quiz' };
    function courseSteps(planPath) {
        if (!plans.has(planPath)) plans.set(planPath, fetch(planPath).then(r => r.ok ? r.text() : '').then(t => {
            const dir = planPath.slice(0, planPath.lastIndexOf('/')), steps = [];
            let mission = 1, shipped = false, finalNo = 0; // back-to-back projects share one mission
            for (const entry of split(t).meta.path || []) {
                if (entry === 'final') { mission++; shipped = false; finalNo = mission; continue; } // everything after "final" is the Final Project
                if (shipped && !entry.startsWith('projects/')) { mission++; shipped = false; }
                if (entry.endsWith('.md')) { // a single page: a tool primer, or one page of a module split across missions
                    const f = flattenedFiles.find(f => f.path === `${dir}/${entry}`);
                    const mod = entry.match(/^lessons\/([^/]+)\/(.+)$/), sub = mod?.[2].split('/');
                    const rank = !mod ? 0 : sub.length === 1 ? (/^readme\.md$/i.test(sub[0]) ? 0 : 1) : RANK[sub[0]] ?? 1;
                    if (f) steps.push(mod ? { path: f.path, name: f.name, mission, module: mod[1], kind: KIND[rank] }
                        : { path: f.path, name: f.name, mission, module: 'Primer', kind: 'Primer' });
                    continue;
                }
                const base = `${dir}/${entry}/`, isProject = entry.startsWith('projects/');
                const files = flattenedFiles.filter(f => f.path.startsWith(base) && f.path.endsWith('.md'))
                    .map(f => { const rest = f.path.slice(base.length), sub = rest.split('/'); return { ...f, rank: sub.length === 1 ? (/^readme\.md$/i.test(rest) ? 0 : isProject || !/^(resources|source-digest)\.md$/i.test(rest) ? 1 : 4) : RANK[sub[0]] ?? 4, sub }; })
                    .filter(f => (isProject ? f.sub.length === 1 : f.rank < 4) && !steps.some(st => st.path === f.path))
                    .sort((a, b) => a.rank - b.rank || a.path.localeCompare(b.path, undefined, { numeric: true }));
                const group = files.map(f => ({ path: f.path, name: f.name, mission, module: entry.split('/').pop(), kind: isProject ? 'Project' : KIND[f.rank] }));
                steps.push(...group);
                if (isProject) shipped = true;
            }
            // "Lesson 2 of 3" counts within one module inside one mission
            steps.forEach(g => { const same = steps.filter(h => h.mission === g.mission && h.module === g.module && h.kind === g.kind); g.of = same.length; g.n = same.indexOf(g) + 1; });
            steps.forEach(g => { g.final = g.mission === finalNo; });
            steps.titles = split(t).meta.missions || [];
            return steps;
        }).catch(() => []));
        return plans.get(planPath);
    }

    async function courseNav(filePath, head) {
        if (typeof flattenedFiles === 'undefined') return;
        const phase = filePath.split('/').slice(0, 2).join('/');
        const plan = flattenedFiles.find(f => f.path.startsWith(phase + '/') && /learning-plan\.md$/.test(f.path));
        if (!plan) return;
        const steps = await courseSteps(plan.path);
        if (typeof currentFilePath !== 'undefined' && currentFilePath !== filePath) return; // user moved on
        const i = filePath === plan.path ? -1 : steps.findIndex(s => s.path === filePath);
        if (i < 0 && filePath !== plan.path) return;
        const cur = steps[i], prev = i > 0 ? steps[i - 1] : i === 0 ? { path: plan.path, name: 'Phase plan', kind: 'Overview' } : null, next = steps[i + 1];
        const nice = m => typeof prettyModule === 'function' ? prettyModule(m).replace(/^\d+ · /, '') : m;
        if (cur) head.insertAdjacentHTML('afterbegin', `<p class="lesson-trail"><a href="#${toHash(plan.path)}">Phase plan</a><span>/</span>${cur.final ? 'Final project' : `Mission ${cur.mission}`}<span>/</span>${esc(cur.kind === 'Project' ? steps.find(s => s.module === cur.module).name : nice(cur.module))}<span>/</span><b>${esc(cur.kind === 'Project' ? `Page ${cur.n} of ${cur.of}` : cur.kind + (cur.of > 1 ? ` ${cur.n} of ${cur.of}` : ''))}</b></p>`);
        const link = (f, dir) => f ? `<a class="lesson-nav-${dir}" href="#${toHash(f.path)}"><span>${dir === 'prev' ? 'Previous' : 'Next'} · ${esc(f.kind)}${f.mission && f.mission !== cur?.mission ? (f.final ? ' · Final project' : ` · Mission ${f.mission}`) : ''}</span>${esc(f.name.replace(/^Exercise\b/i, 'Build Lab'))}</a>` : '<span></span>';
        document.querySelector('.lesson-nav')?.remove();
        document.getElementById('reader-done-actions')?.insertAdjacentHTML('afterend', `<nav class="lesson-nav">${link(prev, 'prev')}${link(next, 'next')}</nav>`);
    }

    // ---------- Render into the reader ----------
    function render(meta, filePath, body) {
        const content = document.getElementById('markdown-content');
        const h1 = content.querySelector('h1');
        if (h1 && /\/exercises\//.test(filePath)) h1.textContent = h1.textContent.replace(/^Exercise\b/i, 'Build Lab');
        meta.read ||= Math.max(3, Math.round(body.split(/\s+/).length / 220));
        const head = document.createElement('div');
        head.className = 'lesson-head';
        head.innerHTML = metaRow(meta) + heroCard(meta) + knowsBlock(meta);
        if (h1) h1.after(head); else content.prepend(head);

        document.querySelector('.lesson-nav')?.remove();
        document.getElementById('reader-done-actions')?.insertAdjacentHTML('afterend', prevNext(filePath));
        courseNav(filePath, head);
        window.MemCalc?.mountAll(content); // <div data-memcalc> widgets (mem-calc.js)
        window.CommCalc?.mountAll(content); // <div data-commcalc> widgets (comm-calc.js)
        window.Scene3D?.mountAll(content); // <div data-scene3d="..."> 3D models (scene3d.js)
        // Step lists on module/project pages: tick the items already marked complete
        if (typeof completedFiles !== 'undefined' && typeof resolveRelativePath === 'function')
            content.querySelectorAll('.step-list a[href]').forEach(a => a.classList.toggle('is-done', completedFiles.has(resolveRelativePath(filePath, a.getAttribute('href')))));

        const reader = document.getElementById('reader-view');
        const ANIM = 'animations/'; // all scene and game files live here, named after their lesson
        activePlayer?.destroy();
        if (meta.scenes) {
            const sp = document.createElement('div');
            sp.id = 'watch-it-slot';
            head.after(sp);
            mountScenes(sp, ANIM + meta.scenes);
        }
        document.body.classList.remove('arena-lock'); // leaving an Arena page gives the page its scroll back
        if (meta.sim) {
            const sm = document.createElement('div');
            sm.id = 'watch-it-slot';
            head.after(sm);
            mountScenes(sm, ANIM + meta.sim);
        }
        if (meta.arena && window.InfraArena) { // a project played as a game (arena.js)
            const ar = document.createElement('div');
            ar.id = 'arena-slot';
            head.after(ar);
            InfraArena.mount(ar, ANIM + meta.arena);
        }
        if (meta.deck && window.InfraDeck) { // a cheat sheet played as a deck (deck.js); the long markdown waits behind a link
            const dk = document.createElement('div');
            dk.id = 'deck-slot';
            head.after(dk);
            InfraDeck.mount(dk, ANIM + meta.deck);
            const full = document.createDocumentFragment();
            while (dk.nextSibling) full.append(dk.nextSibling);
            const more = document.createElement('button');
            more.type = 'button'; more.className = 'lab-written';
            more.innerHTML = '<span class="material-symbols-outlined">description</span>Show the full reference';
            more.onclick = () => { more.replaceWith(full); };
            dk.after(more);
        }
        if (meta.interview && window.InfraInterview) { // a mock interview played in the Interview Room (interview.js); the written answers wait behind a link
            const iv = document.createElement('div');
            iv.id = 'interview-slot';
            head.after(iv);
            InfraInterview.mount(iv, ANIM + meta.interview);
            const full = document.createDocumentFragment();
            while (iv.nextSibling) full.append(iv.nextSibling);
            const more = document.createElement('button');
            more.type = 'button'; more.className = 'lab-written';
            more.innerHTML = '<span class="material-symbols-outlined">description</span>Show the written version';
            more.onclick = () => { more.replaceWith(full); };
            iv.after(more);
        }
        if (meta.lab) {
            const lb = document.createElement('div');
            lb.id = 'try-it-slot';
            head.after(lb);
            mountLab(lb, ANIM + meta.lab);
            const written = document.createDocumentFragment();
            while (lb.nextSibling) written.append(lb.nextSibling);
            const more = document.createElement('button');
            more.type = 'button'; more.className = 'lab-written';
            more.innerHTML = '<span class="material-symbols-outlined">description</span>Show the written steps';
            more.onclick = () => { more.replaceWith(written); }; // shortcut: "On this page" stays empty after reveal; rebuild TOC if people use this a lot
            lb.after(more);
        }
        paginate(filePath, meta, head);
        document.getElementById('design-it-slot')?.remove();
        const fab = document.getElementById('quick-revise-btn');
        document.body.append(fab); // back to floating; re-docked under the game panel below on wide screens
        reader.classList.toggle('has-game', !!meta.game);
        if (meta.game) {
            const slot = document.createElement('div');
            slot.id = 'design-it-slot';
            const wide = window.matchMedia('(min-width: 1280px)').matches;
            if (wide) { reader.querySelector('aside > div')?.prepend(slot); slot.after(fab); } else head.after(slot);
            mountGame(slot, ANIM + meta.game);
        }
    }


    // ---------- Micro-lessons: one "##" section at a time, with a stepper ----------
    // shortcut: pages are split from the rendered DOM, not separate files; upgrade to real per-section files if URLs per section are needed.
    // Right-hand "On this page" links: open the part that holds the heading before it scrolls there
    let msJump = null;
    document.addEventListener('click', e => { const a = e.target.closest('#toc-nav a[href^="#"]'); if (a && msJump) msJump(decodeURIComponent(a.getAttribute('href').slice(1))); }, true);

    // Links to a spot in another lesson (other.md#id): remember the id, open the page, then jump once it is split into parts
    let pendingSpot = null;
    document.addEventListener('click', e => {
        const a = e.target.closest('#markdown-content a[href*=".md#"]');
        if (!a || /^[a-z]+:/i.test(a.getAttribute('href'))) return;
        const [file, id] = a.getAttribute('href').split('#'), path = resolveRelativePath(currentFilePath, file);
        if (path === currentFilePath) return;
        e.preventDefault(); e.stopPropagation(); // app.js would look for a file called "other.md#id"
        pendingSpot = decodeURIComponent(id);
        navigateToResolvedPath(path);
    }, true);

    // The lesson's own "Learning Objectives" list (## or ###) moves into the lesson card as tickable goals
    function takeGoals(content) {
        const h = [...content.children].find(e => /^H[23]$/.test(e.tagName) && /learning objectives|you will learn|what you.ll learn/i.test(e.textContent));
        if (!h) return [];
        const between = [];
        for (let el = h.nextElementSibling; el && !/^H[1-4]$/.test(el.tagName); el = el.nextElementSibling) {
            if (el.tagName === 'UL' || el.tagName === 'OL') {
                const goals = [...el.children].map(li => li.textContent.trim()).filter(Boolean).slice(0, 8);
                [h, ...between, el].forEach(x => x.remove());
                return goals;
            }
            if (el.tagName !== 'P') return [];
            between.push(el);
        }
        return [];
    }
    const motif = (meta, path) => meta.art || (/docker|kubernetes|cloud|linux|network/i.test(path) ? 'network' : /monitoring|sql|database|gpu|performance/i.test(path) ? 'bars' : /ml-basics|model|pytorch|compression/i.test(path) ? 'scatter' : 'pipeline');

    function paginate(filePath, meta = {}, head = null) {
        msJump = null;
        const spot = pendingSpot; pendingSpot = null;
        const content = document.getElementById('markdown-content');
        content.querySelector('.ms-wrap')?.remove();
        document.querySelectorAll('.lc, .lc-done').forEach(e => e.remove());
        // Phase 2 lessons are numbered files straight in the module folder (lessons/mod-07-x/03-y.md)
        if (!/\/(lecture-notes|exercises)\//.test(filePath) && !/\/lessons\/mod-[^/]+\/\d+-[^/]+\.md$/.test(filePath)) return; // quizzes stay one page: the quiz scorer walks them whole
        if (meta.sim || meta.arena) return; // the simulation is the lesson; the text under it is short reference
        const goals = takeGoals(content);
        // A written "Contents" list above the first part repeats the stepper: drop it (and the rule after it)
        for (const h of [...content.children].filter(e => /^H[23]$/.test(e.tagName) && /^(table of )?contents$/i.test(e.textContent.trim()))) {
            let el = h.nextElementSibling;
            while (el && /^(OL|UL|HR)$/.test(el.tagName)) { const n = el.nextElementSibling; el.remove(); el = n; }
            h.remove();
        }
        const kids = [...content.children];
        const first = kids.findIndex(e => e.tagName === 'H2');
        if (first < 0) return;
        let secs = [];
        kids.slice(first).forEach(e => {
            if (e.tagName === 'H2') secs.push({ title: e.textContent.trim(), nodes: [] });
            secs[secs.length - 1].nodes.push(e);
        });
        // A written "Table of Contents" repeats the stepper and the "On this page" list, so drop it
        secs = secs.filter(s => !/^(table of )?contents$/i.test(s.title) || (s.nodes.forEach(n => n.remove()), false));
        // One part per H2: its H3 subsections stay inside it, never split into parts of their own
        if (secs.length < 3) return;
        const key = 'ms:' + filePath, gkey = 'goals:' + filePath;
        const load = k => { try { return JSON.parse(localStorage.getItem(k) || '[]'); } catch (e) { return []; } };
        const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { } };
        let seen = load(key), ticked = load(gkey);
        const resume = seen.length && seen.length < secs.length ? secs.findIndex((_, j) => !seen.includes(j)) : 0;
        let cur = 0;
        const n = secs.length, label = s => s.title.replace(/^\d+[.)]\s*/, '');
        const wrap = document.createElement('div');
        wrap.className = 'ms-wrap';
        const bar = document.createElement('nav');
        bar.className = 'ms-bar';
        bar.setAttribute('aria-label', 'Lesson parts');
        const foot = document.createElement('div');
        foot.className = 'ms-foot';
        secs.forEach(s => {
            const box = document.createElement('section');
            box.className = 'ms-sec';
            s.nodes[0].before(box);
            const text = document.createElement('div'); text.className = 'ms-text';
            s.nodes.forEach(node => text.append(node));
            box.append(text);
            // wide (left-to-right) Mermaid diagrams are unreadable squeezed into the side panel, so they stay inline at full width
            const vis = [...text.querySelectorAll('pre.mermaid, figure.viz')].find(e => e.tagName !== 'PRE' || !/^\s*(%%.*\n\s*)?(flowchart|graph)\s+(LR|RL)/i.test(e.textContent));
            if (vis) { const v = document.createElement('div'); v.className = 'ms-visual'; v.append(vis); box.append(v); box.classList.add('has-visual'); }
            s.box = box;
        });
        wrap.append(bar);
        secs[0].box.before(wrap);
        secs[n - 1].box.after(foot);

        // Lesson card: hook, goals you can tick, size of the lesson, and where to start
        let hook = '';
        if (meta.hook) { hook = esc(meta.hook); if (meta.highlight) hook = hook.replace(esc(meta.highlight), `<em>${esc(meta.highlight)}</em>`); }
        head?.querySelectorAll('.lesson-hero, .lesson-meta').forEach(e => e.remove()); // the card replaces the big hero and the time/level row on lesson pages
        const card = document.createElement('section');
        card.className = 'lc';
        card.setAttribute('aria-label', 'About this lesson');
        card.innerHTML = `<div class="lc-main">
            <p class="lc-eyebrow">${/\/exercises\//.test(filePath) ? 'Build Lab' : 'Lesson'}<span>${n} parts</span><span>${esc(meta.read)} min read</span>${meta.level ? `<span>${esc(meta.level)}</span>` : ''}</p>
            ${hook ? `<p class="lc-hook">${hook}</p>` : ''}
            ${goals.length ? `<p class="lc-sub">In this lesson you'll learn to:</p>
            <ul class="lc-goals lc-goals-plain">${goals.map((g, i) => `<li style="--i:${i}">${esc(g)}</li>`).join('')}</ul>`
            : ''}
            <div class="lc-actions"><button type="button" class="lc-start" data-i="${resume}">${resume ? `Pick up where you left off: part ${resume + 1}` : 'Start part 1'} →</button><span class="lc-progress"></span></div>
          </div>
          <svg viewBox="0 0 380 220" class="lesson-hero-art lc-art" aria-hidden="true">${(ART[motif(meta, filePath)] || ART.pipeline)()}</svg>`;
        if (hook || goals.length) (head || content.firstElementChild)?.after(card); // no card without real content: the progress bar is enough
        const progress = () => { const el = card.querySelector('.lc-progress'); if (el) el.textContent = `${seen.length} of ${n} parts read`; };

        card.addEventListener('click', e => { const b = e.target.closest('button[data-i]'); if (b) go(+b.dataset.i); });

        function finish() {
            if (typeof completedFiles !== 'undefined' && !completedFiles.has(filePath) && typeof toggleFileCompletion === 'function') toggleFileCompletion(filePath);
            const next = document.querySelector('.lesson-nav-next');
            document.querySelector('.lc-done')?.remove();
            foot.insertAdjacentHTML('afterend', `<section class="lc-done" aria-live="polite">
                <svg class="lc-check" viewBox="0 0 52 52" aria-hidden="true"><circle cx="26" cy="26" r="24"/><path d="M15 27l7 7 15-16"/></svg>
                <h3>${/\/exercises\//.test(filePath) ? 'Build Lab' : 'Lesson'} complete</h3>
                <p>You worked through all ${n} parts. It's marked done in the sidebar.</p>
                ${goals.length ? `<div class="lc-selfcheck"><p class="lc-sub">Quick self-check: can you now…</p>
                  <ul class="lc-goals">${goals.map((g, i) => `<li style="--i:${i}"><label><input type="checkbox" data-g="${i}"${ticked.includes(i) ? ' checked' : ''}><span>${esc(g)}</span></label></li>`).join('')}</ul>
                  <p class="lc-tip">Tick what you're confident about. For the rest, reopen that part from the bar at the top. Your ticks are saved.</p></div>` : ''}
                ${next ? `<a class="lc-next" href="${next.getAttribute('href')}"><span>${esc(next.querySelector('span')?.textContent || 'Next')}</span>${esc(next.lastChild?.textContent || '')} →</a>` : ''}
              </section>`);
            const doneCard = document.querySelector('.lc-done');
            doneCard.addEventListener('change', e => { // self-check ticks, saved per lesson
                const i = +e.target.dataset.g; if (Number.isNaN(i)) return;
                ticked = e.target.checked ? [...new Set([...ticked, i])] : ticked.filter(x => x !== i);
                save(gkey, ticked);
            });
            doneCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
        function go(i, scroll = true) {
            cur = Math.max(0, Math.min(n - 1, i));
            if (!seen.includes(cur)) seen.push(cur);
            save(key, seen);
            secs.forEach((s, j) => s.box.classList.toggle('ms-off', j !== cur));
            card.hidden = cur !== 0; // the intro card (goals, resume button) belongs to the first part only
            progress();
            const done = j => seen.includes(j) && j !== cur;
            // where you are, in words: this part, what's next, how much is read (jumping lives in "On this page")
            const nextUp = cur < n - 1 ? `<button type="button" class="ms-next" data-i="${cur + 1}">Next up: ${esc(label(secs[cur + 1]))} →</button>` : `<span class="ms-next">Last part, then finish the lesson</span>`;
            bar.innerHTML = `<span class="ms-part">Part ${cur + 1} of ${n}</span><span class="ms-segs">${secs.map((x, j) => `<button type="button" data-i="${j}" class="${j === cur ? 'on' : done(j) ? 'seen' : ''}" aria-label="Part ${j + 1}: ${esc(label(x))}" title="${esc(label(x))}"></button>`).join('')}</span>`;
            const last = cur === n - 1;
            foot.innerHTML = `<button data-i="${cur - 1}" ${cur ? '' : 'disabled'}>← Previous part</button><span class="ms-of">Part ${cur + 1} of ${n}</span>`
                + (last ? `<button data-act="end" class="primary">Finish lesson ↓</button>` : `<button data-i="${cur + 1}" class="primary">Next: ${esc(label(secs[cur + 1]))} →</button>`);
            if (scroll) wrap.scrollIntoView({ block: 'start', behavior: 'smooth' });
        }
        [bar, foot].forEach(el => el.addEventListener('click', ev => {
            const b = ev.target.closest('button');
            if (!b || b.disabled) return;
            if (b.dataset.act === 'end') finish();
            else if (b.dataset.i) go(+b.dataset.i);
        }));
        msJump = id => { const el = document.getElementById(id), i = secs.findIndex(s => s.box.contains(el)); if (i >= 0 && i !== cur) go(i, false); };
        go(0, false);
        window.scrollTo(0, 0);
        if (spot) setTimeout(() => { msJump?.(spot); const el = document.getElementById(spot); if (el) { el.style.scrollMarginTop = '90px'; el.scrollIntoView(); } }, 150); // after the reader is shown; 90px clears the fixed header
    }

    // ---------- Design it game ----------
    const ICONS = { posts: 'upload_file', features: 'join_inner', model: 'hub', detect: 'radar', enforce: 'gavel', demote: 'trending_down', humans: 'groups', retrain: 'autorenew', default: 'widgets' };

    async function mountGame(slot, url, onDone) {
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
        new ResizeObserver(() => drawWires()).observe($('.dz-board')); // keep wires on the boxes when the panel resizes or expands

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
            // Unbuilt parts show as empty dashed slots, so the architecture's shape is visible and fills in step by step.
            $('.dz-nodes').innerHTML = g.nodes.map((n, i) => !(s.built.has(n.id) || n.id === failing) ? `<div class="dz-slot" style="grid-column:${n.x + 1};grid-row:${n.y + 1}"></div>` : (() => {
                const fail = n.id === failing;
                const badge = st?.scale && g.start?.[0] === n.id ? `<em class="dz-badge">${esc(st.scale)}</em>` : '';
                return `<div class="dz-node${fail ? ' fail' : ''}${n.id === s.justBuilt ? ' pop' : ''}" data-id="${n.id}" style="grid-column:${n.x + 1};grid-row:${n.y + 1}">
                    ${fail ? `<em class="dz-flag">Failing · ${esc(st?.failing || '100%')}</em>` : badge}
                    <span class="material-symbols-outlined">${ICONS[n.icon || n.id] || n.icon || ICONS.default}</span>
                    <span class="dz-label">${fail ? `<small>${esc(n.label)}</small>${esc(s.picked || 'Nothing yet')}` : esc(n.label)}</span>
                    <i class="dz-load" style="--load:${fail ? 100 : 35 + (i * 17) % 40}%"></i>
                </div>`;
            })()).join('');
            s.justBuilt = null;
            requestAnimationFrame(drawWires);
        }

        function drawWires() {
            const svg = $('.dz-wires'), board = $('.dz-board').getBoundingClientRect();
            const box = id => { const el = slot.querySelector(`.dz-node[data-id="${id}"]`); if (!el) return null; const r = el.getBoundingClientRect(); return { l: r.left - board.left, r: r.right - board.left, t: r.top - board.top, b: r.bottom - board.top, x: r.left - board.left + r.width / 2, y: r.top - board.top + r.height / 2 }; };
            // Right-angle connector from edge to edge, like an architecture diagram: same row → straight across,
            // same column → straight down, otherwise out the side, along the gap between columns, into the target's side.
            const route = (p, q) => {
                if (Math.abs(p.y - q.y) < 8) return p.x < q.x ? `M${p.r},${p.y} H${q.l}` : `M${p.l},${p.y} H${q.r}`;
                if (Math.abs(p.x - q.x) < 8) return p.y < q.y ? `M${p.x},${p.b} V${q.t}` : `M${p.x},${p.t} V${q.b}`;
                const right = p.x < q.x, sx = right ? p.r : p.l, ex = right ? q.l : q.r, mx = (sx + ex) / 2;
                return `M${sx},${p.y} H${mx} V${q.y} H${ex}`;
            };
            svg.setAttribute('viewBox', `0 0 ${board.width} ${board.height}`);
            svg.innerHTML = `<defs><marker id="dz-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="w-head"/></marker></defs>` + (g.edges || []).map(([a, b], i) => {
                const p = box(a), q = box(b);
                if (!p || !q) return '';
                const bad = slot.querySelector(`.dz-node.fail[data-id="${b}"],.dz-node.fail[data-id="${a}"]`);
                const d = route(p, q);
                return `<path d="${d}" class="${bad ? 'w-bad' : 'w-ok'}" marker-end="url(#dz-arrow)"/>` + (bad ? '' : `<circle r="3.5" class="w-dot"><animateMotion dur="${1.6 + (i % 3) * 0.4}s" repeatCount="indefinite" path="${d}"/></circle>`);
            }).join('');
        }

        function intro() {
            metrics(); board(null); status();
            let best = 0; try { best = +localStorage.getItem(bestKey) || 0; } catch (e) { }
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
            let best = s.pts; try { best = Math.max(+localStorage.getItem(bestKey) || 0, s.pts); localStorage.setItem(bestKey, best); } catch (e) { }
            onDone?.(won);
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

    // ---------- Build Lab: guided simulator / tuner on exercise pages ----------
    // A lab is animations/<track>/<exercise>.lab.js calling registerLab({...}); see animations/infra/*.lab.js.
    // JS, not JSON, because labs hold small models (build cache, GPU memory) as functions.
    function loadLab(url) {
        return new Promise((ok, fail) => {
            window.registerLab = ok;
            const tag = document.createElement('script');
            tag.src = url + '?v=' + Date.now(); // shortcut: never cached; switch to the ?v= tag scheme if labs get big
            tag.onerror = fail;
            tag.onload = () => tag.remove();
            document.head.append(tag);
        });
    }

    async function mountLab(slot, url) {
        let L;
        try { L = await loadLab(url); } catch (e) { slot.innerHTML = ''; console.warn('Build Lab: could not load', url, e); return; }
        const fresh = () => JSON.parse(JSON.stringify(L.state));
        let s = fresh(), step = -1, done = false, log = [], seen = 0, run = 0; // run: id of the playing action, 0 = idle
        const derive = () => (L.derive ? L.derive(s) : {});
        const ctrl = id => [...L.controls, ...(L.actions || [])].find(c => c.id === id);

        slot.innerHTML = `<section class="dz lab" aria-label="Build Lab">
            <header class="dz-top"><span class="dz-tag">Build Lab</span><span class="dz-status"></span>
                <span class="dz-ctrls"><button type="button" data-act="restart" aria-label="Restart"><span class="material-symbols-outlined">restart_alt</span></button></span></header>
            <div class="dz-progress">${L.steps.map(() => '<i></i>').join('')}</div>
            <div class="dz-body" aria-live="polite"></div>
            <div class="lab-controls"></div>
            <div class="dz-metrics"></div>
            <div class="lab-views"></div>
        </section>`;
        const $ = sel => slot.querySelector(sel);
        $('.dz-metrics').style.gridTemplateColumns = `repeat(${L.metrics.length}, 1fr)`;

        function controls() {
            const show = step >= 0 && L.steps[step].show;
            const vis = c => !show || show.includes(c.id);
            $('.lab-controls').innerHTML = L.controls.filter(vis).map(c => {
                const cur = s[c.id];
                if (c.type === 'range') {
                    const i = c.values.indexOf(cur);
                    return `<label class="lab-ctl"><span>${esc(c.label)} <b>${esc(cur)}${esc(c.unit || '')}</b></span>
                        <input type="range" data-id="${c.id}" min="0" max="${c.values.length - 1}" step="1" value="${i}"></label>`;
                }
                return `<div class="lab-ctl"><span>${esc(c.label)}</span><div class="lab-seg">${c.options.map(([v, lbl]) =>
                    `<button type="button" data-id="${c.id}" data-v="${esc(v)}" class="${v === cur ? 'on' : ''}">${esc(lbl)}</button>`).join('')}</div></div>`;
            }).join('') + ((L.actions || []).filter(vis).length ? `<div class="lab-actions">${L.actions.filter(vis).map(a =>
                `<button type="button" data-run="${a.id}"><span class="material-symbols-outlined">${a.icon || 'play_arrow'}</span>${esc(a.label)}</button>`).join('')}</div>` : '');
        }

        function views() {
            const d = derive();
            $('.dz-metrics').innerHTML = L.metrics.map(m => {
                const fill = m.fill ? Math.max(0, Math.min(1, m.fill(s, d))) : null;
                return `<div class="dz-metric${m.bad && m.bad(s, d) ? ' bad' : ''}"><span>${esc(m.label)}</span><b>${esc(m.value(s, d))}</b>${fill == null ? '' : `<i class="lab-fill" style="--f:${fill}"></i>`}</div>`;
            }).join('');
            $('.lab-views').innerHTML = (L.views || []).map(v => {
                if (v.kind === 'stack') return `<div class="lab-view"><p class="lab-vt">${esc(v.title)}</p><ol class="lab-stack">${v.rows(s, d).map(r =>
                    `<li class="${r.tone || ''}"${r.ms ? ` style="--ms:${r.ms}ms"` : ''}><code>${esc(r.label)}</code><em>${esc(r.note || '')}</em></li>`).join('')}</ol></div>`;
                if (v.kind === 'cells') {
                    const n = v.count || 64, on = Math.round(Math.max(0, Math.min(1, v.on(s, d))) * n), bad = v.bad && v.bad(s, d);
                    return `<div class="lab-view"><p class="lab-vt">${esc(v.title)}</p><div class="lab-cells${bad ? ' bad' : ''}" style="--speed:${v.speed ? v.speed(s, d) : 1.2}s">${Array.from({ length: n }, (_, i) =>
                        `<i class="${i < on ? 'on' : ''}" style="--d:${(i % 8) * 60 + Math.floor(i / 8) * 25}ms"></i>`).join('')}</div><p class="lab-cap">${esc(v.caption ? v.caption(s, d) : '')}</p></div>`;
                }
                if (v.kind === 'bar') {
                    const parts = v.parts(s, d), max = v.max, total = parts.reduce((t, p) => t + p.value, 0), over = total > max;
                    return `<div class="lab-view"><p class="lab-vt">${esc(v.title)}</p><div class="lab-bar${over ? ' over' : ''}">${parts.map(p =>
                        `<i class="${p.tone || ''}" style="width:${Math.min(100, p.value / Math.max(max, total) * 100)}%" title="${esc(p.label)}"></i>`).join('')}<b style="left:${max / Math.max(max, total) * 100}%"></b></div>
                        <ul class="lab-key">${parts.map(p => `<li class="${p.tone || ''}"><i></i>${esc(p.label)} <b>${esc(p.text ?? p.value)}</b></li>`).join('')}</ul>
                        <p class="lab-cap${over ? ' err' : ''}">${esc(v.caption ? v.caption(s, d) : '')}</p></div>`;
                }
                if (v.kind === 'chart') return chart(v);
                if (v.kind === 'console') return `<div class="lab-view lab-console"><p class="lab-vt">${esc(v.title || 'Terminal')}</p><div class="lab-term">${log.slice(-14).map((l, i, a) =>
                    `<span class="${l[0] === '$' ? 'cmd' : l[0] === '!' ? 'err' : l[0] === '✓' ? 'ok' : ''}${log.length - a.length + i >= seen ? ' new' : ''}">${esc(l)}</span>`).join('\n') || '<span class="muted">Nothing run yet.</span>'}</div></div>`;
                return '';
            }).join('');
            seen = log.length;
            const term = $('.lab-term'); if (term) term.scrollTop = term.scrollHeight;
        }

        // Line chart of v.y over every value of the range control v.x, current setting marked
        function chart(v) {
            const xs = ctrl(v.x).values, W = 300, H = 120, keep = s[v.x];
            const ys = xs.map(x => { s[v.x] = x; return v.y(s, derive()); });
            s[v.x] = keep;
            const max = Math.max(...ys.filter(Number.isFinite), v.limit || 0) * 1.1 || 1;
            const px = i => 8 + i * (W - 16) / (xs.length - 1), py = y => H - 14 - (Number.isFinite(y) ? y : 0) / max * (H - 24);
            const pts = ys.map((y, i) => Number.isFinite(y) ? `${px(i)},${py(y)}` : '').filter(Boolean).join(' ');
            const ci = xs.indexOf(keep), cy = ys[ci];
            return `<div class="lab-view"><p class="lab-vt">${esc(v.title)}</p><svg class="lab-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(v.title)}">
                ${v.limit ? `<line x1="0" x2="${W}" y1="${py(v.limit)}" y2="${py(v.limit)}" class="lim"/><text x="${W - 4}" y="${py(v.limit) - 4}" text-anchor="end">${esc(v.limitLabel || '')}</text>` : ''}
                <polyline points="${pts}"/>
                ${ys.map((y, i) => Number.isFinite(y) ? '' : `<text x="${px(i)}" y="${H - 18}" text-anchor="middle" class="err">✕</text>`).join('')}
                ${xs.map((x, i) => `<text x="${px(i)}" y="${H - 2}" text-anchor="middle">${esc(x)}</text>`).join('')}
                ${Number.isFinite(cy) ? `<circle cx="${px(ci)}" cy="${py(cy)}" r="5"/>` : ''}</svg></div>`;
        }

        function status() {
            $('.dz-status').textContent = step < 0 ? '' : `${Math.min(step + 1, L.steps.length)}/${L.steps.length}`;
            [...$('.dz-progress').children].forEach((el, i) => el.className = i < step || step >= L.steps.length ? 'done' : i === step ? 'now' : '');
        }

        const next = label => `<button type="button" class="dz-cta" data-act="next">${label} <span class="material-symbols-outlined">arrow_forward</span></button>`;

        function show() {
            status(); controls(); views();
            if (step < 0) {
                $('.dz-body').innerHTML = `<h3 class="dz-title">${esc(L.title)}</h3><p class="dz-intro">${md(L.intro)}</p>
                    <p class="dz-rules">${L.steps.length} steps · play with the controls · no score</p>${next('Start')}`;
                return;
            }
            if (step >= L.steps.length) {
                $('.dz-body').innerHTML = `<h3 class="dz-title">Lab complete</h3><p class="dz-intro">${md(L.outro)}</p>
                    <button type="button" class="dz-cta" data-act="restart">Run it again <span class="material-symbols-outlined">restart_alt</span></button>`;
                return;
            }
            const st = L.steps[step], letters = 'ABCD';
            $('.dz-body').innerHTML = `<p class="dz-stepname">Step ${step + 1} of ${L.steps.length} · <b>${esc(st.title)}</b></p>
                ${st.say ? `<p class="dz-intro">${md(st.say)}</p>` : ''}
                <p class="dz-q">${md(st.ask)}</p>
                ${st.choices ? `<div class="dz-choices">${st.choices.map((c, i) => `<button type="button" class="dz-choice" data-i="${i}"><b>${letters[i]}</b><span>${esc(c.label)}</span></button><p class="dz-why" hidden></p>`).join('')}</div>`
                    : `<p class="lab-goal"><span class="material-symbols-outlined">radio_button_unchecked</span>Waiting for you to do it…</p>${st.hint ? `<button type="button" class="lab-hint" data-act="hint">Show a hint</button><p class="dz-why" hidden>${md(st.hint)}</p>` : ''}`}
                <div class="lab-after"></div>`;
            check();
        }

        // Goal steps finish themselves once the state matches; the explanation then appears
        function check() {
            const st = L.steps[step];
            if (!st || st.choices || done || !st.goal(s, derive())) return;
            done = true;
            const g = $('.lab-goal');
            g.classList.add('right'); g.innerHTML = `<span class="material-symbols-outlined">check_circle</span>${md(st.done || 'Done.')}`;
            slot.querySelector('.lab-hint')?.remove();
            $('.lab-after').innerHTML = next(step + 1 < L.steps.length ? 'Next step' : 'Finish');
        }

        function change() { controls(); views(); check(); }

        // An action returns lines; a line can be {text, ms, set}: set runs, the views redraw, and text lands after ms.
        // That is how a build plays out layer by layer instead of appearing all at once.
        async function play(lines) {
            const me = ++run;
            slot.querySelector('.lab').classList.add('is-busy');
            for (const l of lines) {
                if (typeof l === 'string') { log.push(l); continue; }
                if (l.set) l.set(s);
                views();
                if (l.ms) await new Promise(r => setTimeout(r, l.ms));
                if (me !== run) return; // restarted mid-build
                if (l.text) log.push(l.text);
            }
            run = 0;
            slot.querySelector('.lab').classList.remove('is-busy');
            change();
        }

        slot.addEventListener('input', e => {
            const id = e.target.dataset.id;
            if (!id || run) return;
            const c = ctrl(id);
            s[id] = c.values[+e.target.value];
            if (c.code) log.push('$ ' + c.code(s));
            const lbl = e.target.previousElementSibling?.querySelector('b');
            if (lbl) lbl.textContent = s[id] + (c.unit || '');
            views(); check(); // keep the slider element so dragging is not interrupted
        });
        slot.addEventListener('change', e => { if (e.target.dataset.id) controls(); });
        slot.addEventListener('click', e => {
            const b = e.target.closest('button');
            if (!b || (run && !b.dataset.act)) return; // controls wait while an action plays
            if (b.dataset.v != null) {
                const c = ctrl(b.dataset.id);
                if (s[c.id] === b.dataset.v) return;
                s[c.id] = b.dataset.v;
                if (c.code) log.push('$ ' + c.code(s));
                return change();
            }
            if (b.dataset.run) return play(ctrl(b.dataset.run).run(s) || []);
            if (b.dataset.i != null) {
                const st = L.steps[step], c = st.choices[+b.dataset.i], why = b.nextElementSibling;
                why.hidden = false; why.innerHTML = md(c.why || '');
                b.disabled = true;
                b.classList.add(c.correct ? 'right' : 'wrong'); why.classList.add(c.correct ? 'right' : 'wrong');
                if (c.correct) { slot.querySelectorAll('.dz-choice').forEach(x => x.disabled = true); $('.lab-after').innerHTML = next(step + 1 < L.steps.length ? 'Next step' : 'Finish'); }
                return;
            }
            const act = b.dataset.act;
            if (act === 'hint') { b.nextElementSibling.hidden = false; b.remove(); }
            if (act === 'restart') { run = 0; slot.querySelector('.lab').classList.remove('is-busy'); s = fresh(); log = []; seen = 0; step = -1; done = false; show(); }
            if (act === 'next') { step++; done = false; Object.assign(s, L.steps[step]?.set || {}); show(); }
        });
        show();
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
        // only plain quantities animate ("4 MB", "0.98 GB", "~40 ms"); names like "redis:6379" or "1.2.0-a1b" are set as-is
        const m = String(to).match(/^([^\d-]{0,2})(-?[\d.,]+)(\s?[^\d\s.]{0,6})$/);
        const from = parseFloat((el.dataset.v || '0').replace(/,/g, '')) || 0;
        if (!m || ms <= 0 || /\..*\./.test(m[2])) { el.textContent = to; el.dataset.v = m ? m[2] : 0; return; } // "1.2.0" is a version, not a number
        const target = parseFloat(m[2].replace(/,/g, '')), dec = (m[2].split('.')[1] || '').length, t0 = performance.now();
        // edit the text node, not textContent: Tailwind's CDN rescans the whole page on every childList mutation (100ms+ per frame)
        if (el.childNodes.length !== 1 || el.firstChild.nodeType !== 3) el.textContent = ' ';
        const txt = el.firstChild;
        const step = now => {
            const k = Math.min(1, (now - t0) / ms), v = from + (target - from) * (1 - Math.pow(1 - k, 3));
            txt.data = m[1] + v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }) + m[3];
            if (k < 1) el._raf = requestAnimationFrame(step);
        };
        cancelAnimationFrame(el._raf); el._raf = requestAnimationFrame(step);
        el.dataset.v = target;
    }

    // Phones: the diagram is wider than the screen (.sp-pan scrolls), so bring the parts in action into view
    function panTo(svg, xs) {
        const pan = svg.parentNode;
        if (!xs.length || pan.scrollWidth <= pan.clientWidth) return;
        const k = svg.clientWidth / svg.viewBox.baseVal.width, lo = Math.min(...xs), hi = Math.max(...xs);
        const x = (hi - lo) * k < pan.clientWidth * .8 ? (lo + hi) / 2 : xs[0]; // too far apart to show both: start at the first
        pan.scrollTo({ left: x * k - pan.clientWidth / 2, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }

    async function mountScenes(slot, url) {
        activePlayer?.destroy();
        let d;
        try { const r = await fetch(url); if (!r.ok) throw new Error(r.status); d = await r.json(); }
        catch (e) { slot.remove(); console.warn('Watch it: could not load', url, e); return; }
        d.grids ||= []; d.meters ||= []; d.parts ||= []; d.links ||= []; d.counters ||= []; // a Build Lab map keeps these per level
        // grids join the lookup so flows, tags and callouts can point at them
        let parts = Object.fromEntries([...d.parts, ...d.grids.map(g => ({ ...g, kind: 'grid' }))].map(p => [p.id, p]));
        const st = { i: 0, playing: false, speed: 1, cc: true, timer: null, prev: null };
        const sim = !!(d.missions || d.levels);

        if (sim) slot.innerHTML = `<section class="sp sim" tabindex="-1" aria-label="Build Lab: ${esc(d.title)}">
            <div class="sp-main">
              <header class="sp-head"><span class="dz-tag">Build Lab</span><b class="sim-where"></b><span class="sp-count"></span>
                <button type="button" class="sim-mapbtn" data-sim="map" hidden><span class="material-symbols-outlined">map</span>Map</button></header>
              <div class="sim-map" hidden></div>
              <div class="sim-level">
                <div class="dz-progress"></div>
                <div class="sim-pane" aria-live="polite"></div>
                <div class="sp-stage">
                  <div class="sp-counters"></div>
                  <div class="sp-pan"><svg class="sp-svg" viewBox="0 0 1000 680" role="img"></svg></div>
                  <p class="sp-caption" aria-live="polite"></p>
                </div>
                <div class="sp-legend"><span><i class="call"></i>action</span><span><i class="obs"></i>result</span><span><i class="err"></i>what breaks</span><span class="sp-note"></span></div>
              </div>
            </div>
            <aside class="sp-explain"><p class="sim-label sim-files-label">Your files</p><div class="sim-code"></div></aside>
        </section>`;
        else slot.innerHTML = `<section class="sp" tabindex="-1" aria-label="Watch it: ${esc(d.title)}">
            <div class="sp-main">
              <header class="sp-head"><span class="dz-tag">Watch it</span><span class="sp-count"></span></header>
              <h3 class="sp-title"></h3>
              <div class="sp-stage">
                <div class="sp-counters">${d.counters.map(c => `<div class="sp-counter"><span>${esc(c.label)}</span><b data-id="${c.id}">—</b></div>`).join('')}</div>
                <div class="sp-pan"><svg class="sp-svg" viewBox="0 0 ${d.width || 1000} ${d.height || 520}" role="img"></svg></div>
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
            const cls = {};
            const nodes = d.parts.filter(p => shownIds.has(p.id) || wasThere(p.id) && pv).map(p => {
                // appearing parts pop in (staggered when several arrive at once); leaving parts shrink away
                const life = !shownIds.has(p.id) ? ' p-out' : isNew(p.id) ? ' p-pop' : '';
                const state = warn.has(p.id) ? 'p-warn' : on.has(p.id) ? 'p-on' : dim.has(p.id) ? 'p-dim' : '';
                cls[p.id] = state;
                // a part that stays draws in its old state first, then switches in the next frame so lift/dim transitions play
                const from = pv && !life ? (pv.cls[p.id] ?? state) : state;
                const ly = labelY(p);
                return `<g class="sp-part c-${p.color || 'slate'} ${from}${life}" data-id="${p.id}" data-st="${state}"${life === ' p-pop' ? ` style="animation-delay:${pops++ * 120}ms"` : ''}><g class="sp-body">${shape(p)}</g>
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
                    <animateMotion dur="${dur}s" begin="${(f.delay || i * 0.35) / st.speed}s" repeatCount="indefinite" path="M${p.x},${p.y} L${q.x},${q.y}" keyPoints="0;1;1" keyTimes="0;0.75;1" calcMode="spline" keySplines="0.45 0 0.25 1;0 0 1 1"/></g>`;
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
            st.prev = { vis: shownIds, grids: pats, meters: mv, cls };
            const svg = $('.sp-svg');
            // soft shadows from a gradient, not a blur filter: a filter is re-rasterised every frame a token moves
            svg.innerHTML = `<defs><radialGradient id="sp-shade"><stop offset="0" stop-color="currentColor"/><stop offset=".55" stop-color="currentColor" stop-opacity=".55"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></radialGradient></defs><g class="sp-links">${links}${temp}</g>${grids}${nodes}${meters}${flows}${extras.join('')}`;
            // Phones: a Build Lab stage is as tall as its last mission needs; crop it to the parts built so far
            if (sim && svg.parentNode.scrollWidth > svg.parentNode.clientWidth && !d.grids.length && !sc.callouts) {
                const ys = d.parts.filter(p => shownIds.has(p.id)).map(p => p.y), top = Math.min(...ys) - 130, vb = svg.viewBox.baseVal;
                if (ys.length) svg.setAttribute('viewBox', `0 ${top} ${vb.width} ${Math.max(...ys) + 165 - top}`);
            }
            const f0 = sc.flows?.[0];
            panTo(svg, [f0?.from, f0?.to, ...(sc.active || []), ...(sc.warn || [])].filter(id => parts[id]).map(id => parts[id].x));
            // leaving parts must really go, even when reduced motion switches their shrink animation off
            clearTimeout(st.outTimer);
            st.outTimer = setTimeout(() => svg.querySelectorAll('.sp-part.p-out').forEach(n => n.remove()), 550);
            // meters start at last scene's value, then fill to this scene's
            requestAnimationFrame(() => requestAnimationFrame(() => {
                svg.querySelectorAll('.sp-part[data-st]').forEach(g => { g.classList.remove('p-on', 'p-dim', 'p-warn'); if (g.dataset.st) g.classList.add(g.dataset.st); });
                svg.querySelectorAll('.sp-meter-fill').forEach(r => r.style.transform = `scaleX(${r.dataset.k})`);
                svg.querySelectorAll('.sp-meter-v').forEach(t => { t.dataset.v = t.dataset.from; tween(t, t.dataset.to, 800); });
            }));
            if (!st.playing && root.classList.contains('is-paused')) svg.pauseAnimations?.();
        }

        if (sim) { runSim(); return; }

        // ---------- Build Lab: a map of levels; each level is a simulation driven by answers ----------
        // Data (*.sim.json): {title, levels:[level]} or a single level at the top. A level has its own
        // parts/links/counters (as in Watch it), plus goal, brief, requirements, intro, missions[], finale.
        // A mission: {name, ask, scene, choices:[{label, correct, why, scene}], adds, removes, files, decision}.
        // Wrong answers play their failure scene and stay retryable; the right one builds onto the stage.
        // Files (Dockerfile, compose…) carry over from level to level, so the system grows as you go.
        function runSim() {
            const levels = d.levels || [d], isMap = levels.length > 1, key = 'buildlab:' + url;
            const load = () => { try { return JSON.parse(localStorage.getItem(key)) || { done: [] }; } catch (e) { return { done: [] }; } };
            let prog = load(), L = null, li = 0, mi = -1, built = [], removed = [], committed = {}, files = {}, prevFiles = {}, decisions = [];
            const pane = $('.sim-pane');
            activePlayer = { destroy() { activePlayer = null; } };
            const merge = (a = {}, b = {}) => ({ ...a, ...b, show: [...(a.show || []), ...(b.show || [])], counters: { ...a.counters, ...b.counters } });
            const save = () => { try { localStorage.setItem(key, JSON.stringify(prog)); } catch (e) { } };
            const isDone = i => prog.done.includes(levels[i].id || i);
            const unlocked = i => i === 0 || isDone(i - 1) || isDone(i);
            const cta = (label, act, icon = 'arrow_forward', ghost = false) => `<button type="button" class="dz-cta${ghost ? ' ghost' : ''}" data-sim="${act}">${label} <span class="material-symbols-outlined">${icon}</span></button>`;

            // Files every earlier level produced: a level starts from what you already built
            function filesBefore(k) {
                const f = {};
                levels.slice(0, k).forEach(l => { l.missions.forEach(m => Object.assign(f, m.files || {})); Object.assign(f, l.finale?.files || {}); });
                return f;
            }

            function code() {
                const names = Object.keys(files);
                $('.sim-code').innerHTML = names.length ? names.map(f => {
                    const old = new Set((prevFiles[f] || '').split('\n'));
                    const wide = Math.max(...files[f].split('\n').map(l => l.length)) > 44;
                    return `<div class="${wide ? 'wide' : ''}"><p class="sim-file"><span class="material-symbols-outlined">description</span>${esc(f)}</p><div class="sim-src">${files[f].split('\n').map(l =>
                        `<span class="${old.has(l) ? '' : 'new'}">${esc(l) || ' '}</span>`).join('\n')}</div></div>`;
                }).join('') : '<p class="sim-file muted">Your files appear here as you decide.</p>';
            }

            // ----- the map -----
            function map(justDone = -1) {
                L = null;
                root.classList.add('on-map');
                $('.sim-map').hidden = false; $('.sim-level').hidden = true; $('.sim-mapbtn').hidden = true;
                const n = levels.length, doneN = levels.filter((_, i) => isDone(i)).length;
                const cur = levels.findIndex((_, i) => !isDone(i));
                const sel = justDone >= 0 && justDone + 1 < n ? justDone + 1 : cur < 0 ? n - 1 : cur;
                $('.sim-where').textContent = d.title;
                $('.sp-count').textContent = `${doneN} / ${n} levels`;
                prevFiles = files; files = filesBefore(doneN === n ? n : Math.max(cur, 0)); code();
                // nodes zig-zag along a winding road
                const W = 1000, H = 400, pts = levels.map((_, i) => ({ x: 100 + i * (W - 200) / Math.max(1, n - 1), y: i % 2 ? 140 : 270 }));
                const seg = (a, b) => `M${a.x},${a.y + 30} C${(a.x + b.x) / 2},${a.y + 30} ${(a.x + b.x) / 2},${b.y + 30} ${b.x},${b.y + 30}`;
                const road = pts.slice(1).map((p, i) => {
                    const done = isDone(i), fresh = i === justDone;
                    return `<path d="${seg(pts[i], p)}" class="map-road"/>${done ? `<path d="${seg(pts[i], p)}" class="map-road done${fresh ? ' fresh' : ''}" pathLength="1"/>` : ''}`;
                }).join('');
                const nodes = levels.map((l, i) => {
                    const p = pts[i], state = isDone(i) ? 'done' : unlocked(i) ? 'open' : 'locked';
                    const color = state === 'done' ? 'lime' : state === 'open' ? (l.color || 'violet') : 'slate';
                    const badge = state === 'done' ? 'check_circle' : state === 'open' ? 'play_circle' : 'lock';
                    return `<g class="map-node is-${state}${i === sel ? ' is-sel' : ''}${i === justDone + 1 && justDone >= 0 ? ' unlocking' : ''}" data-level="${i}" tabindex="0" role="button" aria-label="Level ${i + 1}: ${esc(l.name)} (${state})">
                        <ellipse cx="${p.x}" cy="${p.y + 52}" rx="70" ry="22" class="map-pad"/>
                        <g class="sp-part c-${color}"><g class="sp-body map-bob" style="animation-delay:${i * 180}ms">${shape({ x: p.x, y: p.y, kind: 'tool', icon: l.icon || 'deployed_code' })}</g></g>
                        <g class="map-badge" transform="translate(${p.x + 42},${p.y - 44})"><circle r="15"/><text class="sp-glyph" dominant-baseline="central">${badge}</text></g>
                        <text x="${p.x}" y="${p.y + 92}" class="map-num">LEVEL ${i + 1}</text>
                        <text x="${p.x}" y="${p.y + 112}" class="sp-label">${esc(l.name)}</text></g>`;
                }).join('');
                $('.sim-map').innerHTML = `<div class="sp-pan"><svg class="map-svg" viewBox="0 0 ${W} ${H}" role="group" aria-label="Level map">${road}${nodes}</svg></div><div class="map-card"></div>`;
                panTo($('.map-svg'), [pts[sel].x]);
                card(sel);
            }

            function card(i) {
                const l = levels[i], open = unlocked(i), done = isDone(i);
                $('.sim-map').querySelectorAll('.map-node').forEach(g => g.classList.toggle('is-sel', +g.dataset.level === i));
                $('.map-card').innerHTML = `<p class="sp-kind">Level ${i + 1} of ${levels.length}<span>${l.missions.length} missions · ~${Math.round(l.missions.length * 1.5)} min</span></p>
                    <h4 class="sim-goal">${esc(l.name)}: ${md(l.goal)}</h4>
                    ${l.builds ? `<p class="map-builds"><span class="material-symbols-outlined">construction</span>${md(l.builds)}</p>` : ''}
                    ${open ? cta(done ? 'Play again' : i === 0 && !prog.done.length ? 'Start level 1' : `Play level ${i + 1}`, 'play:' + i, done ? 'replay' : 'play_arrow')
                        : `<p class="map-locked"><span class="material-symbols-outlined">lock</span>Finish level ${i} to unlock this one.</p>`}`;
            }

            // ----- a level -----
            function use(k) {
                li = k; L = levels[k];
                d.parts = L.parts; d.links = L.links || []; d.grids = []; d.meters = [];
                parts = Object.fromEntries(L.parts.map(p => [p.id, p]));
                // fit the stage to this level's blocks: room above for tags, below for labels and the caption
                const ys = L.parts.map(p => p.y), top = Math.max(0, Math.min(...ys) - 130), bottom = Math.max(...ys) + 190;
                $('.sp-svg').setAttribute('viewBox', `0 ${top} ${L.width || 1000} ${bottom - top}`);
                $('.sp-counters').innerHTML = (L.counters || []).map(c => `<div class="sp-counter"><span>${esc(c.label)}</span><b data-id="${c.id}">—</b></div>`).join('');
                $('.sp-note').textContent = L.note || d.note || '';
                $('.dz-progress').innerHTML = L.missions.map(m => `<i title="${esc(m.name)}"></i>`).join('');
                root.classList.remove('on-map');
                $('.sim-map').hidden = true; $('.sim-level').hidden = false; $('.sim-mapbtn').hidden = !isMap;
                $('.sim-where').textContent = isMap ? `Level ${k + 1} · ${L.name}` : d.title;
                mi = -1; built = []; removed = []; committed = {}; decisions = [];
                files = filesBefore(k); prevFiles = { ...files }; st.prev = null;
            }

            function stage(sc, animate = true) {
                $('.sp-caption').textContent = sc.caption || '';
                $('.sp-caption').hidden = !sc.caption;
                const cnt = { ...committed, ...(sc.counters || {}) };
                (L.counters || []).forEach(c => tween(root.querySelector(`.sp-counter b[data-id="${c.id}"]`), cnt[c.id] ?? '—', animate ? 700 : 0));
                root.querySelectorAll('.sp-counter').forEach(el => el.classList.toggle('bad', (sc.badCounters || []).includes(el.querySelector('b').dataset.id)));
                draw({ ...sc, show: [...built, ...(sc.show || [])], hide: [...removed, ...(sc.hide || [])] });
            }

            function progress() {
                const n = L.missions.length;
                $('.sp-count').textContent = mi < 0 ? `${n} missions` : mi >= n ? 'Level complete' : `Mission ${mi + 1} of ${n}`;
                [...$('.dz-progress').children].forEach((el, i) => el.className = i < mi || mi >= n ? 'done' : i === mi ? 'now' : '');
            }

            const reqs = done => L.requirements ? `<ul class="sim-reqs">${L.requirements.map(r => `<li class="${done ? 'ok' : ''}"><span class="material-symbols-outlined">${done ? 'check_circle' : 'radio_button_unchecked'}</span>${md(r)}</li>`).join('')}</ul>` : '';

            function intro(k) {
                use(k); progress(); code();
                stage(L.intro || {}, false);
                pane.innerHTML = `<p class="sp-kind">${isMap ? `Level ${k + 1} · your goal` : 'Your goal'}<span>${L.missions.length} missions · ~${Math.round(L.missions.length * 1.5)} min</span></p><h4 class="sim-goal">${md(L.goal || L.title || d.title)}</h4>${L.brief ? `<p>${md(L.brief)}</p>` : ''}
                    ${L.requirements ? `<p class="sim-label">You've done it when</p>${reqs(false)}` : ''}${cta('Start building', 'start')}`;
            }

            function mission() {
                const m = L.missions[mi], letters = 'ABCD';
                progress(); stage(m.scene);
                pane.innerHTML = `<p class="sp-kind">Mission ${mi + 1} · ${esc(m.name)}<span>${mi + 1} / ${L.missions.length}</span></p>
                    <h4>${md(m.ask)}</h4>
                    <div class="dz-choices">${m.choices.map((c, i) => `<button type="button" class="dz-choice" data-pick="${i}"><b>${letters[i]}</b><span>${md(c.label)}</span></button><p class="dz-why" hidden></p>`).join('')}</div>
                    <div class="sim-after"></div>`;
            }

            function pick(i, btn) {
                const m = L.missions[mi], c = m.choices[i], why = btn.nextElementSibling;
                pane.querySelectorAll('.dz-why').forEach(w => w.hidden = true);
                why.hidden = false; why.innerHTML = md(c.why || '');
                btn.classList.add(c.correct ? 'right' : 'wrong'); why.className = 'dz-why ' + (c.correct ? 'right' : 'wrong');
                if (!c.correct) { stage(merge(m.scene, c.scene)); return; } // another answer plays its own outcome
                built.push(...(m.adds || [])); removed.push(...(m.removes || []));
                built = built.filter(id => !removed.includes(id));
                const sc = merge(m.scene, c.scene);
                committed = { ...committed, ...(sc.counters || {}) };
                prevFiles = { ...files }; Object.assign(files, m.files || {});
                if (m.decision) decisions.push({ name: m.name, text: m.decision });
                stage({ ...sc, badCounters: [] }); code();
                pane.querySelectorAll('.dz-choice').forEach(b => b.disabled = true);
                const added = Object.keys(m.files || {}).map(f => {
                    const old = new Set((prevFiles[f] || '').split('\n'));
                    const k = files[f].split('\n').filter(l => l.trim() && !old.has(l)).length;
                    return k ? `<b>+${k}</b> ${esc(f)}` : '';
                }).filter(Boolean).join(' · ');
                pane.querySelector('.sim-after').innerHTML = (added ? `<p class="sim-added"><span class="material-symbols-outlined">edit_document</span>${added}<a href="#" data-sim="code">see files ↓</a></p>` : '')
                    + cta(mi + 1 < L.missions.length ? 'Next mission' : 'Finish level', 'next');
            }

            function finale() {
                const f = L.finale || {}, n = L.missions.length, last = li === levels.length - 1;
                mi = n; progress(); built.push(...(f.adds || []));
                prevFiles = { ...files }; Object.assign(files, f.files || {}); code();
                stage(f);
                const id = L.id || li;
                if (!prog.done.includes(id)) { prog.done.push(id); save(); }
                pane.innerHTML = `<p class="sp-kind">${isMap ? `Level ${li + 1} complete` : 'Complete'}<span>${n} / ${n}</span></p><h4>${esc(f.heading || 'Done.')}</h4>
                    ${reqs(true)}<p class="sim-label">Your decisions</p>
                    <ol class="sim-decisions">${decisions.map(x => `<li><b>${esc(x.name)}</b>${md(x.text)}</li>`).join('')}</ol>
                    <div class="sim-btns">${isMap ? (last ? cta('Back to the map', 'map', 'map') : cta(`Next: level ${li + 2} · ${esc(levels[li + 1].name)}`, 'tomap', 'arrow_forward') + cta('Replay this level', 'play:' + li, 'replay', true))
                        : cta('Build it again', 'play:0', 'restart_alt')}</div>`;
            }

            root.addEventListener('click', e => {
                const node = e.target.closest('.map-node');
                if (node) { const i = +node.dataset.level; card(i); if (!unlocked(i)) { node.classList.remove('shake'); void node.getBBox(); node.classList.add('shake'); } return; }
                const b = e.target.closest('button, a[data-sim]');
                if (!b) return;
                if (b.dataset.sim === 'code') { e.preventDefault(); $('.sim-code').scrollIntoView({ block: 'center', behavior: 'smooth' }); return; }
                if (b.dataset.pick != null) { if (!b.disabled && !b.classList.contains('wrong')) pick(+b.dataset.pick, b); return; }
                const a = b.dataset.sim || '';
                if (a.startsWith('play:')) intro(+a.slice(5));
                if (a === 'start') { mi = 0; mission(); }
                if (a === 'next') { mi++; mi < L.missions.length ? mission() : finale(); }
                if (a === 'map') map();
                if (a === 'tomap') map(li); // the road to the next level fills in, then it unlocks
                if (a) root.scrollIntoView({ block: 'start', behavior: 'smooth' });
            });
            root.addEventListener('keydown', e => { const node = e.target.closest?.('.map-node'); if (node && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); node.dispatchEvent(new MouseEvent('click', { bubbles: true })); } });
            isMap ? map() : intro(0);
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

    // mountScenes/stopScenes: also used by the "Learn the core" panel (core-panel.js)
    window.LessonUI = { split, render, parseYaml, courseSteps, mountScenes, mountGame, stopScenes: () => activePlayer?.destroy() };
})();
