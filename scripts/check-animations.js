// Checks every animation in animations/ and every lesson that points at one.
// Run: node scripts/check-animations.js   (exits 1 on any problem)
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const ANIM = path.join(ROOT, 'animations');
const problems = [];
const say = (file, msg) => problems.push(`${path.relative(ROOT, file)}: ${msg}`);
const pair = (a, b) => [a, b].sort().join('|');

function walk(dir, out = []) {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        if (e.name.startsWith('.') || e.name === 'node_modules' || e.name === 'scripts') continue;
        const p = path.join(dir, e.name);
        e.isDirectory() ? walk(p, out) : out.push(p);
    }
    return out;
}

function checkScenes(file, d) {
    const grids = d.grids || [], meters = d.meters || [];
    const ids = new Set([...d.parts, ...grids].map(p => p.id));
    const all = [...d.parts, ...grids, ...meters];
    for (const m of meters) {
        if (m.on && !d.parts.some(p => p.id === m.on)) say(file, `meter ${m.id}: unknown part "${m.on}"`);
        if (!m.on && (m.x == null || m.y == null)) say(file, `meter ${m.id}: needs "on" or x and y`);
    }
    for (const g of grids) if (!(g.rows > 0 && g.cols > 0)) say(file, `grid ${g.id}: needs rows and cols`);
    const links = new Set();
    for (const [a, b] of d.links) {
        if (!ids.has(a) || !ids.has(b)) say(file, `link ${a}-${b} names an unknown part`);
        links.add(pair(a, b));
    }
    d.scenes.forEach((sc, i) => {
        const at = `scene ${i + 1} (${sc.name})`;
        const refs = [...(sc.active || []), ...(sc.warn || []), ...(sc.dim || []),
            ...(sc.tags || []).map(t => t.on), ...(sc.callouts || []).map(c => c.on), ...(sc.think ? [sc.think] : [])];
        for (const r of refs) if (!ids.has(r)) say(file, `${at}: unknown part "${r}"`);
        for (const f of sc.flows || []) {
            if (!ids.has(f.from) || !ids.has(f.to)) say(file, `${at}: flow ${f.from}->${f.to} names an unknown part`);
        }
        for (const r of [...(sc.show || []), ...(sc.hide || [])]) if (!all.some(p => p.id === r)) say(file, `${at}: show/hide names unknown "${r}"`);
        const shown = new Set(all.filter(p => !(sc.hide || []).includes(p.id) && (!p.hidden || (sc.show || []).includes(p.id))).map(p => p.id));
        for (const r of [...refs, ...(sc.flows || []).flatMap(f => [f.from, f.to])]) if (ids.has(r) && !shown.has(r)) say(file, `${at}: "${r}" is hidden in this scene but used`);
        for (const [id, v] of Object.entries(sc.grids || {})) {
            const g = grids.find(g => g.id === id);
            if (!g) { say(file, `${at}: unknown grid "${id}"`); continue; }
            if (typeof v === 'number') continue;
            const pat = String(v).replace(/\s+/g, '');
            if (/[^.a-f!]/.test(pat)) say(file, `${at}: grid ${id} pattern may only use . a-f !`);
            if (pat.length > g.rows * g.cols) say(file, `${at}: grid ${id} pattern has ${pat.length} cells, grid has ${g.rows * g.cols}`);
        }
        for (const [id, v] of Object.entries(sc.meters || {})) {
            if (!meters.some(m => m.id === id)) say(file, `${at}: unknown meter "${id}"`);
            else if (typeof v !== 'number') say(file, `${at}: meter ${id} value must be a number`);
        }
        const missing = d.counters.filter(c => !(sc.counters && c.id in sc.counters)).map(c => c.id);
        if (missing.length) say(file, `${at}: no value for counter(s) ${missing.join(', ')}`);
    });
}

function checkGame(file, g) {
    const ids = new Set(g.nodes.map(n => n.id));
    g.steps.forEach((st, i) => {
        const at = `step ${i + 1} (${st.title})`;
        for (const r of [st.fails, ...(st.adds || [])].filter(Boolean)) if (!ids.has(r)) say(file, `${at}: unknown node "${r}"`);
        if (st.choices.filter(c => c.correct).length !== 1) say(file, `${at}: needs exactly one correct choice`);
    });
}

function checkLab(file) {
    let L;
    try { require('vm').runInNewContext(fs.readFileSync(file, 'utf8'), { registerLab: d => { L = d; } }); } catch (e) { say(file, `does not run: ${e.message}`); return; }
    if (!L) return say(file, 'never calls registerLab({...})');
    const ids = new Set([...L.controls, ...(L.actions || [])].map(c => c.id));
    L.steps.forEach((st, i) => {
        const at = `step ${i + 1} (${st.title})`;
        for (const id of st.show || []) if (!ids.has(id)) say(file, `${at}: show names unknown control "${id}"`);
        if (st.choices ? st.choices.filter(c => c.correct).length !== 1 : typeof st.goal !== 'function') say(file, `${at}: needs a goal function or exactly one correct choice`);
    });
    for (const v of L.views || []) if (v.kind === 'chart' && !L.controls.some(c => c.id === v.x && c.values)) say(file, `chart "${v.title}": x must be a range control`);
}

function checkSim(file, d, where = '') {
    if (d.levels) return d.levels.forEach((l, i) => checkSim(file, l, `level ${i + 1} (${l.name}): `));
    const say2 = (f, msg) => say(f, where + msg);
    const ids = new Set(d.parts.map(p => p.id));
    const refs = sc => [...(sc.show || []), ...(sc.hide || []), ...(sc.active || []), ...(sc.warn || []), ...(sc.dim || []),
        ...(sc.tags || []).map(t => t.on), ...(sc.callouts || []).map(c => c.on), ...(sc.flows || []).flatMap(f => [f.from, f.to])];
    const look = (at, sc) => { for (const r of refs(sc || {})) if (!ids.has(r)) say2(file, `${at}: unknown part "${r}"`); };
    for (const [a, b] of d.links) if (!ids.has(a) || !ids.has(b)) say2(file, `link ${a}-${b} names an unknown part`);
    look('intro', d.intro); look('finale', d.finale);
    d.missions.forEach((m, i) => {
        const at = `mission ${i + 1} (${m.name})`;
        look(at, m.scene);
        for (const r of [...(m.adds || []), ...(m.removes || [])]) if (!ids.has(r)) say2(file, `${at}: adds/removes unknown "${r}"`);
        if (m.choices.filter(c => c.correct).length !== 1) say2(file, `${at}: needs exactly one correct choice`);
        m.choices.forEach((c, k) => look(`${at} choice ${k + 1}`, c.scene));
    });
}

// Project Arena (*.arena.json): every challenge must be solvable with its intended answer, and must not start solved.
function checkArena(file, d) {
    const logic = require('../js/arena.js');
    const TYPES = ['command', 'spot', 'pipeline', 'dockerfile', 'conveyor', 'pack', 'tune', 'incident', 'design'];
    const badges = new Set((d.badges || []).map(b => b.id)), levelIds = new Set();
    // Arcade score rules: 100 + time bonus, times the first-try streak (capped at 4); a mistake resets it
    const sc = (secs, first, streak) => logic.arcadeScore(secs, first, streak);
    if (sc(10, true, 1).points !== 400 || sc(0, false, 3).points !== 220 || sc(0, false, 3).streak !== 0 || sc(100, true, 9).mult !== 4 || sc(100, true, 9).bonus !== 0) say(file, 'arcadeScore rules changed');
    if (logic.addHigh([1, 2, 3, 4, 5, 6].map(s => ({ s })), { s: 0 }).length !== 5 || logic.isHigh([], 0)) say(file, 'high-score rules changed');
    for (const k of ['title', 'tagline', 'levels', 'ranks', 'badges', 'service']) if (!d[k]) say(file, `missing "${k}"`);
    (d.levels || []).forEach((l, li) => {
        const where = `level ${li + 1} (${l.name})`;
        if (levelIds.has(l.id)) say(file, `${where}: duplicate id "${l.id}"`);
        levelIds.add(l.id);
        if (!l.challenges?.length) say(file, `${where}: no challenges`);
        (l.challenges || []).forEach((ch, ci) => {
            const at = `${where} challenge ${ci + 1} (${ch.title})`, bad = msg => say(file, `${at}: ${msg}`);
            if (!TYPES.includes(ch.type)) return bad(`unknown type "${ch.type}"`);
            if (!ch.learn || !ch.ask) bad('needs "ask" and "learn"');
            if (ch.badge && !badges.has(ch.badge)) bad(`unknown badge "${ch.badge}"`);
            if (ch.type === 'command') {
                const slots = logic.slots(ch);
                for (const s of slots) if (s.options.filter(o => !o.fail).length !== 1) bad(`slot "${s.id}" needs exactly one option without "fail"`);
                const right = Object.fromEntries(slots.map(s => [s.id, s.options.findIndex(o => !o.fail)]));
                if (logic.commandFail(ch, right)) bad('the right options still fail');
                if (!logic.commandFail(ch, {})) bad('starts solved: make the first option of some slot wrong');
                if (!ch.success?.length) bad('needs "success" output lines');
            }
            if (ch.type === 'spot') {
                const n = ch.code.split('\n').length;
                if (!ch.bugs?.length) bad('needs at least one bug');
                for (const b of ch.bugs || []) if (!(b.line >= 1 && b.line <= n) || !b.why) bad(`bug line ${b.line} is outside the code or has no "why"`);
                for (const k of Object.keys(ch.notes || {})) { if (+k < 1 || +k > n) bad(`note on line ${k} is outside the code`); if (ch.bugs.some(b => b.line === +k)) bad(`line ${k} is both a bug and a note`); }
            }
            if (ch.type === 'pipeline') {
                const ids = new Set(ch.blocks.map(b => b.id));
                for (const a of ch.answer) if (!ids.has(a)) bad(`answer names unknown block "${a}"`);
                for (const b of ch.blocks) if (!ch.answer.includes(b.id) && !b.fail) bad(`trap block "${b.id}" needs "fail"`);
                for (const b of ch.blocks) if (ch.answer.includes(b.id) && !b.need) bad(`block "${b.id}" needs "need"`);
                if (!logic.pipelineCheck(ch, ch.answer).ok) bad('the answer does not pass');
                for (const c of ch.checks || []) if (!c.label || !c.steps?.every(i => i >= 0 && i < ch.answer.length)) bad(`check "${c.label}" has steps outside the pipeline`);
                if (!ch.checks?.length) bad('needs "checks" (label + steps)');
            }
            if (ch.type === 'dockerfile') {
                const order = ch.lines.map(x => x.id), r = logic.dockerBuild(ch, order);
                if (!r.ok) bad(`the listed order must be the answer, but it ${r.error ? 'fails: ' + r.error.msg : `rebuilds in ${r.rebuild} s (target ${ch.target})`}`);
                for (const x of ch.lines) for (const n of x.needs || []) { if (!order.includes(n)) bad(`line "${x.id}" needs unknown "${n}"`); if (!x.error) bad(`line "${x.id}" has "needs" but no "error"`); }
                const naive = [...order]; naive.splice(naive.indexOf('copy'), 1); naive.splice(naive.indexOf('copyreq'), 0, 'copy');
                if (order.includes('copy') && logic.dockerBuild(ch, naive).ok) bad('copying the code before the slow steps should miss the target');
            }
            if (ch.type === 'conveyor') {
                const vals = new Set(ch.stamps.map(x => x.v));
                if (ch.items.length < 4) bad('needs at least 4 items');
                for (const it of ch.items) if (!vals.has(it.answer) || !it.why) bad(`item "${it.name}" has an unknown answer or no "why"`);
                if (ch.stamps.length > 9) bad('at most 9 stamps (keys 1-9)');
            }
            if (ch.type === 'pack') {
                const right = { groups: Object.fromEntries(ch.groups.map(g => [g.id, g.options.findIndex(o => !o.fail && !o.note)])), zones: Object.fromEntries(ch.items.map(it => [it.id, it.zone])) };
                for (const g of ch.groups) { if (right.groups[g.id] < 0) bad(`group "${g.id}" has no clean option (no fail, no note)`); if (!g.check) bad(`group "${g.id}" needs a "check" label`); }
                for (const it of ch.items) if (it.zone === 'image' ? !it.need : !it.why) bad(`item "${it.id}" needs "${it.zone === 'image' ? 'need' : 'why'}"`);
                const r = logic.packCheck(ch, right);
                if (!r.ok) bad(`the answer does not pass: ${r.msg}`);
                const start = { groups: Object.fromEntries(ch.groups.map(g => [g.id, 0])), zones: Object.fromEntries(ch.items.map(it => [it.id, 'image'])) };
                if (logic.packCheck(ch, start).ok) bad('starts solved');
            }
            if (ch.type === 'tune') {
                const start = Object.fromEntries(ch.params.map(x => [x.id, x.value]));
                if (logic.tunePasses(ch, start)) bad('starts solved');
                const [a, b] = ch.params; let ok = 0;
                for (let i = a.min; i <= a.max; i++) for (let j = b.min; j <= b.max; j++) if (logic.tunePasses(ch, { [a.id]: i, [b.id]: j })) ok++;
                if (!ok) bad('no setting passes');
            }
            if (ch.type === 'design') {
                const ids = new Set([...ch.palette, ...ch.fixed].map(p => p.id));
                for (const r of ch.rules) {
                    for (const k of [r.from, r.to, r.via, ...(r.ids || [])].filter(Boolean)) if (!ids.has(k)) bad(`rule "${r.label}" names unknown block "${k}"`);
                    for (const k of r.ids || []) if (!ch.palette.find(p => p.id === k)?.why) bad(`trap block "${k}" needs "why"`);
                }
                const res = logic.designChecks(ch, ch.answer.nodes, ch.answer.edges);
                for (const c of res) if (!c.ok) bad(`the answer fails "${c.label}"`);
                for (const [a, b] of ch.answer.edges) if (!ch.answer.nodes.includes(a) || !ch.answer.nodes.includes(b)) bad(`answer edge ${a}->${b} uses a block that isn't placed`);
                if (logic.designChecks(ch, ch.fixed.map(f => f.id), []).every(c => c.ok)) bad('starts solved');
                const direct = logic.designChecks(ch, ch.answer.nodes, [...ch.answer.edges, ['users', 'api']]);
                if (direct.every(c => c.ok)) bad('a direct users→api edge should fail the HTTPS rule');
            }
            if (ch.type === 'incident') {
                const ids = new Set(ch.actions.map(a => a.id));
                for (const inc of ch.incidents) {
                    if (!ids.has(inc.fix)) bad(`incident "${inc.title}": unknown fix "${inc.fix}"`);
                    for (const k of [...Object.keys(inc.wrong || {}), ...Object.keys(inc.accept || {})]) if (!ids.has(k)) bad(`incident "${inc.title}": unknown action "${k}"`);
                    if (inc.wrong?.[inc.fix]) bad(`incident "${inc.title}": the fix is also listed as wrong`);
                }
            }
        });
    });
    for (const p of d.service?.parts || []) if (!levelIds.has(p.level)) say(file, `service part "${p.id}": unknown level "${p.level}"`);
    const parts = new Set((d.service?.parts || []).map(p => p.id));
    for (const [a, b] of d.service?.links || []) if (!parts.has(a) || !parts.has(b)) say(file, `service link ${a}-${b} names an unknown part`);
}

// Cheat Deck (*.deck.json): every card complete and in a known zone; commands unique (they key saved progress).
function checkDeck(file, d) {
    const zones = new Set((d.zones || []).map(z => z.id)), seen = new Set();
    for (const z of d.zones || []) if (!z.name || !z.icon || !z.color || !z.hook) say(file, `zone ${z.id}: needs name, icon, color and hook`);
    for (const c of d.cards || []) {
        if (!zones.has(c.zone)) say(file, `card "${c.cmd}": unknown zone "${c.zone}"`);
        for (const k of ['cmd', 'task', 'meaning', 'hook']) if (!c[k]) say(file, `card "${c.cmd}": missing ${k}`);
        if (seen.has(c.cmd)) say(file, `card "${c.cmd}": duplicate command`);
        seen.add(c.cmd);
    }
    for (const z of zones) if (!(d.cards || []).some(c => c.zone === z)) say(file, `zone ${z}: has no cards`);
    for (const s of d.strips || []) {
        if (!zones.has(s.zone)) say(file, `strip "${s.title}": unknown zone "${s.zone}"`);
        const list = { flow: s.steps, stack: s.layers, decode: s.rows }[s.kind];
        if (!Array.isArray(list) || !list.length) say(file, `strip "${s.title}": kind must be flow, stack or decode with items`);
    }
    for (const p of d.pairs || []) if (!p.a?.cmd || !p.b?.cmd || !p.rule) say(file, 'pair: needs a.cmd, b.cmd and rule');
}
// Practice queue logic in deck.js: "Again" comes back 3 cards later, "Got it" retires the card, missed cards lead.
{
    const L = require('../js/deck.js'), cs = ['a', 'b', 'c', 'd', 'e'].map(cmd => ({ cmd }));
    const ids = q => q.map(c => c.cmd).join('');
    if (ids(L.answer(cs, false)) !== 'bcdae') problems.push(`deck.js: "Again" should requeue 3 later, got ${ids(L.answer(cs, false))}`);
    if (ids(L.answer(cs, true)) !== 'bcde') problems.push('deck.js: "Got it" should retire the card');
    const q = L.queue(cs, { a: 2, d: 1 });
    if (q.length !== 4 || q[0].cmd !== 'd') problems.push('deck.js: queue should drop learned cards and put missed ones first');
}

// Interview Room (*.interview.json): rounds complete, every question complete, links point at real pages.
function checkInterview(file, d) {
    const rounds = new Set((d.rounds || []).map(r => r.id)), seen = new Set();
    for (const r of d.rounds || []) if (!r.name || !r.icon || !r.color || !r.hook) say(file, `round ${r.id}: needs name, icon, color and hook`);
    for (const q of d.questions || []) {
        const at = `question ${q.n}`;
        if (seen.has(q.n)) say(file, `${at}: duplicate n`); seen.add(q.n);
        if (!rounds.has(q.round)) say(file, `${at}: unknown round "${q.round}"`);
        for (const k of ['topic', 'ask', 'test', 'plain', 'short', 'remember', 'red']) if (!q[k]) say(file, `${at}: missing ${k}`);
        if (!q.points?.length || q.points.some(p => !p.text)) say(file, `${at}: needs points with text`);
        if (!q.follow?.q || !q.follow?.a) say(file, `${at}: needs follow.q and follow.a`);
        for (const k of ['learn', 'practice']) if (!q[k]?.label || !fs.existsSync(path.join(ROOT, q[k]?.path || '-'))) say(file, `${at}: ${k} link "${q[k]?.path}" does not exist`);
    }
    for (const r of rounds) if (!(d.questions || []).some(q => q.round === r)) say(file, `round ${r}: has no questions`);
}

// Sync calculator (comm-calc.js): must match the numbers written in Phase 2 mod-07 lesson 06.
{
    const w = {}; require('vm').runInNewContext(fs.readFileSync(path.join(__dirname, '../js/comm-calc.js'), 'utf8'), { window: w });
    const base = { params: 1, gpu: 'a100', link: 'nvlink', bytes: 4, tokens: 16384, gpus: 8, accum: 1 };
    const C = v => w.CommCalc.calc({ ...base, ...v }), near = (a, b) => Math.abs(a - b) < 0.005;
    if (C().sent !== 7e9 || !near(C().comm, 0.023) || !near(C().ratio, 0.03) || !near(C({ link: 'pcie' }).ratio, 0.28)) problems.push('comm-calc.js: calc() no longer matches the lesson');
    if (!near(C({ params: 8 }).ratio, C().ratio) || !near(C({ link: 'pcie', accum: 4 }).ratio, C({ link: 'pcie' }).ratio / 4)) problems.push('comm-calc.js: ratio should ignore model size and shrink with accumulation');
}

// KV cache block (kv3d.js): must match Phase 3 mod-004 lesson 01 and Phase 2 mod-10 lesson 06.
{
    const K = require('../js/kv3d.js'), all = { heads: true, window: true, share: true }, none = {};
    if (K.perToken(8) !== 128 * 1024 || K.chat(4096, 32).toExponential(1) !== '2.1e+9' || K.chat(4096, 8).toExponential(1) !== '5.4e+8') problems.push('kv3d.js: sizes no longer match the lesson');
    if (K.users(16) !== 15 || K.users(4.5) !== 58) problems.push('kv3d.js: chats per GPU no longer match the lesson');
    if (K.left(none) !== K.chat(4096, 8) || K.left({ heads: true }) * 8 !== K.left(none) || K.left(all) * 2 !== K.left({ ...all, share: false })) problems.push('kv3d.js: the three cuts are wrong');
}

// Interview Room helpers in interview.js: suggested rating and where "Continue" goes.
{
    const I = require('../js/interview.js');
    if (I.suggest(4, 4) !== 'nailed' || I.suggest(2, 4) !== 'partly' || I.suggest(1, 4) !== 'missed') problems.push('interview.js: suggest() thresholds are wrong');
    const qs = [{ n: 1 }, { n: 2 }, { n: 3 }];
    if (I.next(qs, { 1: 'nailed' }).n !== 2 || I.next(qs, { 1: 'nailed', 2: 'nailed', 3: 'partly' }).n !== 3 || I.next(qs, { 1: 'nailed', 2: 'nailed', 3: 'nailed' }).n !== 1) problems.push('interview.js: next() should pick unrated, then not nailed, then the first');
    if (I.clock(120) !== '2:00' || I.clock(-5) !== '-0:05') problems.push('interview.js: clock() format is wrong');
}

// "Learn the core" panel content (js/core-panel.js): every tab filled, quiz answers in range, scenes file exists
function checkCore(file, d) {
    for (const k of ['title', 'team', 'date', 'link', 'hook']) if (!d[k]) say(file, `missing "${k}"`);
    for (const k of ['learn', 'about', 'takeaways', 'numbers', 'quiz']) if (!d[k]?.length) say(file, `"${k}" must be a non-empty list`);
    if (!d.problem?.text?.length) say(file, 'problem.text must be a non-empty list');
    if (!d.how?.steps?.length) say(file, 'how.steps must be a non-empty list');
    if (d.how?.scenes && !fs.existsSync(path.join(ANIM, d.how.scenes))) say(file, `how.scenes: animations/${d.how.scenes} does not exist`);
    if (!d.production?.apply?.length) say(file, 'production.apply must be a non-empty list');
    (d.quiz || []).forEach((q, i) => {
        if (!q.q || !(q.options?.length >= 2) || !q.why) say(file, `quiz ${i + 1}: needs q, options and why`);
        if (!(q.answer >= 0 && q.answer < (q.options || []).length)) say(file, `quiz ${i + 1}: answer index out of range`);
    });
    (d.predict || []).forEach((q, i) => {
        if (!q.q || !(q.options?.length >= 2) || !q.why) say(file, `predict ${i + 1}: needs q, options and why`);
        if (!(q.answer >= 0 && q.answer < (q.options || []).length)) say(file, `predict ${i + 1}: answer index out of range`);
    });
    (d.decisions || []).forEach((x, i) => { // decisions[0] is the "Your call" slide of the write-up's story (js/paper-stories.js)
        if (!x.label || !x.situation || !x.did) say(file, `decision ${i + 1}: needs label, situation and did`);
        if ((x.options || []).length !== 3 || x.options.some(o => !o.text)) say(file, `decision ${i + 1}: needs exactly 3 options with text`);
        if (!(x.pick >= 0 && x.pick < 3)) say(file, `decision ${i + 1}: pick index out of range`);
        else if ((x.options || []).some((o, k) => k !== x.pick && !o.why)) say(file, `decision ${i + 1}: every option the team didn't pick needs a why`);
        if (x.proof && (x.proof.length !== 2 || !x.proof[0] || !x.proof[1])) say(file, `decision ${i + 1}: proof must be [number, label]`);
    });
    const today = d.production?.today;
    if (today && (!today.where || !today.rows?.length || today.rows.some(r => !r.what || !r.paper || !r.now))) say(file, 'production.today needs "where" and rows of { what, paper, now }');
    if (d.math) checkCoreMath(file, d.math);
}

// "Do the math" tab: every formula compiles and gives finite numbers at the defaults and at each input's extremes
function checkCoreMath(file, m) {
    const bad = msg => say(file, `math: ${msg}`);
    if (!m.intro || !m.formula || !m.inputs?.length || !m.bars?.length) return bad('needs intro, formula, inputs and bars');
    const ids = m.inputs.map(x => x.id), vn = Object.keys(m.values || {}), names = [...ids, ...vn];
    for (const x of m.inputs) {
        if (x.options ? !(x.value >= 0 && x.value < x.options.length) : !(x.min <= x.value && x.value <= x.max && x.step > 0)) bad(`input "${x.id}" has a bad value or range`);
    }
    let run;
    try {
        const fn = (ns, e) => new Function(...ns, `return (${e});`);
        const vf = vn.map((k, i) => fn([...ids, ...vn.slice(0, i)], m.values[k]));
        const bars = m.bars.map(b => fn(names, b.expr)), lim = m.limit && fn(names, m.limit.expr);
        const ver = (m.verdict || []).map(v => fn(names, v.when));
        run = vals => { const a = [...vals]; vf.forEach(f => a.push(f(...a))); return { a, bars: bars.map(f => f(...a)), lim: lim && lim(...a), hit: ver.findIndex(f => f(...a)) }; };
    } catch (e) { return bad(`a formula does not compile: ${e.message}`); }
    const def = m.inputs.map(x => x.value);
    const cases = [def, ...m.inputs.flatMap((x, i) => (x.options ? [0, x.options.length - 1] : [x.min, x.max]).map(v => def.map((d, j) => j === i ? v : d)))];
    for (const c of cases) {
        try {
            const r = run(c);
            if (!r.bars.every(Number.isFinite) || (m.limit && !Number.isFinite(r.lim))) { bad(`a bar or the limit is not a finite number at inputs ${c.join(', ')}`); break; }
            if (m.verdict && r.hit < 0) { bad(`no verdict matches at inputs ${c.join(', ')}`); break; }
        } catch (e) { bad(`a formula throws at inputs ${c.join(', ')}: ${e.message}`); break; }
    }
    for (const v of m.verdict || []) for (const [, k] of v.text.matchAll(/\{(\w+)\}/g)) {
        if (!(names.includes(k) || k === 'limit' || (/^b\d+$/.test(k) && +k.slice(1) < m.bars.length))) bad(`verdict names unknown "{${k}}"`);
    }
}

// Deep Dives code trace (js/deep-dives.js): nodes fit the stage, stops point at real nodes/edges, checkpoints answerable
function checkTrace(file, d) {
    for (const k of ['title', 'hook', 'minutes']) if (!d[k]) say(file, `missing "${k}"`);
    for (const src of [d.source, ...(d.extra || [])]) if (!src?.label || !src?.date || !/^https:\/\//.test(src?.link || '')) say(file, 'source/extra need label, date and an https link');
    const H = d.height || 500, nodes = d.nodes || {};
    for (const [id, n] of Object.entries(nodes)) if (!n.label || !(n.x >= 0 && n.x + 140 <= 640 && n.y >= 0 && n.y + 56 <= H)) say(file, `node "${id}" needs a label and must fit 640×${H}`);
    const edges = new Set();
    for (const [a, b] of d.edges || []) { if (!nodes[a] || !nodes[b]) say(file, `edge ${a}→${b} names a missing node`); edges.add(a + '>' + b); edges.add(b + '>' + a); }
    if (!(d.stops?.length >= 4)) say(file, 'needs at least 4 stops');
    (d.stops || []).forEach((s, i) => {
        const at = `stop ${i + 1}`;
        for (const k of ['title', 'file', 'code', 'cap', 'why']) if (!s[k]) say(file, `${at}: missing "${k}"`);
        if (s.repo && !s.ref) say(file, `${at}: a stop with its own repo needs a pinned ref`);
        for (const id of s.on || []) if (!nodes[id]) say(file, `${at}: lights up missing node "${id}"`);
        if (!(s.on || []).length) say(file, `${at}: "on" must light up at least one node`);
        for (const [a, b] of s.flow || []) if (!edges.has(a + '>' + b)) say(file, `${at}: flow ${a}→${b} is not an edge`);
        const lines = String(s.code || '').split('\n').length;
        for (const h of s.hl || []) if (!(h >= 1 && h <= lines)) say(file, `${at}: highlight line ${h} is outside the code`);
        const c = s.check;
        if (!c?.q || !(c.options?.length >= 2) || !c.why || !(c.answer >= 0 && c.answer < c.options.length)) say(file, `${at}: check needs q, options, a valid answer and why`);
    });
    if (!d.result?.takeaways?.length || !d.result?.production?.length || !d.result?.cap) say(file, 'result needs cap, takeaways and production');
    if (d.brief) {
        if (!d.brief.learn?.length || typeof d.brief.scenario !== 'string') say(file, 'brief needs learn[] and scenario');
        (d.brief.cast || []).forEach(c => { if (!d.nodes?.[c.node] || !c.text) say(file, `brief cast "${c.node}" needs a real node and text`); });
    }
    if (d.instrument) checkCoreMath(file, d.instrument);
}
{
    const { LAYERS, logic, ICONS, key } = require('../js/deep-dives.js');
    for (const t of LAYERS.flatMap(l => l.topics)) {
        if (!ICONS[key(t)]) problems.push(`js/deep-dives.js: topic "${key(t)}" has no card drawing in ICONS`);
        if (t.id && !fs.existsSync(path.join(ANIM, 'deep-dives', t.id + '.trace.json'))) problems.push(`js/deep-dives.js: topic "${t.id}" has no animations/deep-dives/${t.id}.trace.json`);
        if (t.core && !fs.existsSync(path.join(ANIM, t.core + '.core.json'))) problems.push(`js/deep-dives.js: topic core "${t.core}" does not exist`);
    }
    if (logic.done({ 0: 1, _n: 2 }) || !logic.done({ 0: 1, 1: 0, _n: 2 }) || logic.visible({ a: { z: 0 }, b: { z: 2 } }, 1).join() !== 'a') problems.push('deep-dives.js: logic is wrong');
}

// System Design calendar (js/sd-days.js): days.json lists 49 days in 7 weeks; each written day is a *.day.json with 5 questions.
// Day text links other days as [[id]], and a day's "uses" lists the Basics days it builds on.
const BASICS_WORDS = { redis: /\bredis\b/g, caching: /\bcach(e|es|ed|ing)\b/g, sharding: /\bshard/g, 'replication-consistency': /\breplica/g, 'queues-streams': /\b(kafka|queue|consumer group)/g, 'real-time-connections': /websocket|long poll|server-sent/g, 'auth-security': /\b(jwt|oauth|tls|signed url|pre-signed)\b/g, 'retries-idempotency': /idempoten|exactly.once|at.least.once|dedup/g, 'concurrency-transactions': /\b(lock|locks|locking|saga|two-phase|2pc|isolation)\b/g, 'consistent-hashing': /consistent hash|hash ring/g };
function checkDays(file, d) {
    if (d.days?.length !== 49 || d.weeks?.length !== 7) say(file, 'needs 49 days and 7 weeks');
    const ids = new Set((d.days || []).map(x => x.id));
    if (ids.size !== (d.days || []).length) say(file, 'day ids must be unique');
    (d.days || []).forEach((day, i) => {
        if (!/^[a-z0-9-]+$/.test(day.id || '')) say(file, `day ${i + 1}: needs an id of a-z, 0-9 and -`);
        if (day.file && day.file !== day.id + '.day.json') say(file, `day ${i + 1}: file should be ${day.id}.day.json`);
        for (const u of day.uses || []) if (!ids.has(u) || d.days.findIndex(x => x.id === u) >= i) say(file, `day ${i + 1}: uses "${u}", which isn't an earlier day`);
        // a system day that leans on a Basics topic (3+ mentions) should list it in "uses", so the Builds on row links it
        if (i >= 21 && day.file && fs.existsSync(path.join(path.dirname(file), day.file))) {
            const text = fs.readFileSync(path.join(path.dirname(file), day.file), 'utf8').toLowerCase();
            for (const [id, re] of Object.entries(BASICS_WORDS)) if ((text.match(re) || []).length >= 3 && !(day.uses || []).includes(id)) say(file, `day ${i + 1} (${day.id}) mentions ${id} 3+ times but doesn't list it in "uses"`);
        }
        if (day.file && fs.existsSync(path.join(path.dirname(file), day.file))) for (const [, r] of fs.readFileSync(path.join(path.dirname(file), day.file), 'utf8').matchAll(/\[\[([^\]]+)\]\]/g)) if (!ids.has(r)) say(day.file, `links [[${r}]], which is not a day id`);
    });
    const icons = fs.readFileSync(path.join(ROOT, 'js/sd-days.js'), 'utf8');
    (d.days || []).forEach((day, i) => {
        const at = `day ${i + 1} (${day.title})`;
        for (const k of ['tag', 'title', 'icon', 'blurb']) if (!day[k]) say(file, `${at}: missing "${k}"`);
        if (day.icon && !icons.includes(`${day.icon}: '`)) say(file, `${at}: no icon "${day.icon}" in js/sd-days.js`);
        if (day.file && !fs.existsSync(path.join(path.dirname(file), day.file))) say(file, `${at}: ${day.file} does not exist`);
        for (const r of day.real || []) if (!fs.existsSync(path.join(ANIM, r.core + '.core.json'))) say(file, `${at}: real-world core ${r.core} does not exist`);
    });
}
function checkDay(file, d) {
    if (!d.brief?.scenario || !d.brief?.scope?.length || !d.brief?.requirements?.length || !d.brief?.given?.length) say(file, 'brief needs scenario, scope, requirements and given');
    if (!d.learn?.sections?.length) say(file, 'learn.sections must be a non-empty list');
    (d.learn?.sections || []).forEach((s, i) => { if (s.check && !(Array.isArray(s.check) && s.check.length === 2 && s.check.every(x => typeof x === 'string' && x.trim()))) say(file, `learn.sections[${i}].check must be [question, answer]`); });
    if (d.learn?.scenes && !fs.existsSync(path.join(ANIM, d.learn.scenes))) say(file, `learn.scenes: animations/${d.learn.scenes} does not exist`);
    if (d.build && !fs.existsSync(path.join(ANIM, d.build))) say(file, `build: animations/${d.build} does not exist`);
    if (d.quiz?.length !== 5) say(file, 'quiz needs exactly 5 questions');
    (d.quiz || []).forEach((q, i) => {
        if (!q.q || !q.kind || !q.why || q.choices?.length !== 4) say(file, `quiz ${i + 1}: needs kind, q, why and 4 choices`);
        if (!(q.answer >= 0 && q.answer < (q.choices || []).length)) say(file, `quiz ${i + 1}: answer index out of range`);
    });
    for (const [k, , after] of d.brief?.given || []) if (after != null && !(after >= 0 && after < (d.quiz || []).length)) say(file, `given "${k}": reveal-after question ${after} is out of range`);
}
{
    const S = require('../js/sd-days.js'), quiz = [{ answer: 1 }, { answer: 0 }];
    if (S.stars(quiz, { 0: 1, 1: 2 }) !== 1 || S.answered(quiz, { 0: 1 }) || !S.answered(quiz, { 0: 1, 1: 0 })) problems.push('sd-days.js: stars()/answered() are wrong');
    if (S.done({}, { quizDone: true }) || !S.done({ quizOnly: true }, { quizDone: true }) || !S.done({}, { quizDone: true, built: true })) problems.push('sd-days.js: done() is wrong');
    const k = S.streak(['2026-12-10', '2026-12-11', '2026-12-12', '2026-12-15', '2026-12-16'], '2026-12-17');
    if (k.now !== 2 || k.best !== 3) problems.push(`sd-days.js: streak() is wrong (${JSON.stringify(k)})`);
    if (S.streak(['2026-12-14'], '2026-12-17').now !== 0 || S.streak(['2026-12-17'], '2026-12-17').now !== 1 || S.streak(['2026-12-31', '2027-01-01'], '2027-01-01').now !== 2) problems.push('sd-days.js: streak() edge cases are wrong');
    { const m = S.migrate({ 1: { stars: 3 }, 4: { built: true }, _log: ['x'], _boss: { 1: 5, 2: 6 } }, ['zero', 'a', 'b', 'hash']);
      const m40 = S.migrate({ zero: {}, _boss: { 2: 4, 3: 5, 5: 6 } }, []), m49 = S.migrate({ _v: 49, _boss: { 3: 1 } }, []);
      if (m.zero?.stars !== 3 || !m.hash?.built || m[1] || m._log?.[0] !== 'x' || m._boss[4] !== 6 || m._boss[1] !== 5 || m40.zero == null || m40._boss[2] !== 4 || m40._boss[4] !== 5 || m40._boss[7] !== 6 || m49._boss[3] !== 1) problems.push('sd-days.js: migrate() is wrong'); }
    // Shown answer slots must be spread out, or guessing one letter scores well
    const slots = [0, 0, 0, 0];
    for (const f of walk(path.join(ANIM, 'system-design')).filter(f => f.endsWith('.day.json'))) for (const q of JSON.parse(fs.readFileSync(f, 'utf8')).quiz || []) slots[S.order(q).indexOf(q.answer)]++;
    const total = slots.reduce((a, b) => a + b, 0);
    if (slots.some(n => n > total * .4)) problems.push(`sd-days.js: shown answer letters are lopsided (A-D: ${slots.join(', ')})`);
}

// 1. every animation file parses and is internally consistent
for (const file of walk(ANIM).filter(f => f.endsWith('.lab.js'))) checkLab(file);
for (const file of walk(ANIM).filter(f => f.endsWith('.json'))) {
    let d;
    try { d = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { say(file, `invalid JSON: ${e.message}`); continue; }
    if (file.endsWith('.scenes.json')) checkScenes(file, d);
    else if (file.endsWith('.game.json')) checkGame(file, d);
    else if (file.endsWith('.sim.json')) checkSim(file, d);
    else if (file.endsWith('.arena.json')) checkArena(file, d);
    else if (file.endsWith('.deck.json')) checkDeck(file, d);
    else if (file.endsWith('.interview.json')) checkInterview(file, d);
    else if (file.endsWith('.core.json')) checkCore(file, d);
    else if (file.endsWith('.trace.json')) checkTrace(file, d);
    else if (file.endsWith('.day.json')) checkDay(file, d);
    else if (file.endsWith('system-design/days.json')) checkDays(file, d);
    else say(file, 'name it *.scenes.json, *.game.json, *.sim.json, *.arena.json, *.deck.json, *.interview.json, *.core.json, *.trace.json or *.day.json');
}

// 2. every lesson header points at a file that exists
let lessons = 0;
for (const file of walk(ROOT).filter(f => f.endsWith('.md') && !f.startsWith(ANIM))) {
    const m = fs.readFileSync(file, 'utf8').match(/^---\r?\n([\s\S]*?)\r?\n---/);
    if (!m) continue;
    for (const [, key, val] of m[1].matchAll(/^(scenes|game|lab|sim|arena|deck|interview):\s*(.+)$/gm)) {
        lessons++;
        if (!fs.existsSync(path.join(ANIM, val.trim()))) say(file, `${key}: animations/${val.trim()} does not exist`);
    }
}

// 3. every 3D model a page or panel asks for is registered, and its still picture exists
{
    const reg = {}, js = f => fs.readFileSync(path.join(ROOT, 'js', f), 'utf8');
    for (const f of fs.readdirSync(path.join(ROOT, 'js'))) for (const [, name, rest] of js(f).matchAll(/Scene3D\??\.register\('([\w-]+)',([\s\S]*?)steps:/g)) reg[name] = rest.match(/img: '([^']+)'/)?.[1];
    for (const [name, img] of Object.entries(reg)) if (!fs.existsSync(path.join(ROOT, 'assets/chip3d', img || '?'))) problems.push(`3D model ${name}: still picture ${img} is missing`);
    for (const file of walk(ROOT).filter(f => f.endsWith('.md') || f.endsWith('.core.json'))) {
        const s = fs.readFileSync(file, 'utf8'), m = s.match(/data-scene3d="([\w-]+)"/) || (file.endsWith('.json') && [0, JSON.parse(s).how?.scene3d?.name]);
        if (m && m[1] && !reg[m[1]]) say(file, `3D model "${m[1]}" is not registered`);
    }
}

console.log(`checked ${walk(ANIM).length} animation file(s), ${lessons} lesson link(s)`);
if (problems.length) { console.log(problems.join('\n')); process.exit(1); }
console.log('all good');
