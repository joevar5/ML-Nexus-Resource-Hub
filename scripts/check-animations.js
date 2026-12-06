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

// 1. every animation file parses and is internally consistent
for (const file of walk(ANIM).filter(f => f.endsWith('.lab.js'))) checkLab(file);
for (const file of walk(ANIM).filter(f => f.endsWith('.json'))) {
    let d;
    try { d = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { say(file, `invalid JSON: ${e.message}`); continue; }
    if (file.endsWith('.scenes.json')) checkScenes(file, d);
    else if (file.endsWith('.game.json')) checkGame(file, d);
    else if (file.endsWith('.sim.json')) checkSim(file, d);
    else say(file, 'name it *.scenes.json, *.game.json or *.sim.json');
}

// 2. every lesson header points at a file that exists
let lessons = 0;
for (const file of walk(ROOT).filter(f => f.endsWith('.md') && !f.startsWith(ANIM))) {
    const m = fs.readFileSync(file, 'utf8').match(/^---\r?\n([\s\S]*?)\r?\n---/);
    if (!m) continue;
    for (const [, key, val] of m[1].matchAll(/^(scenes|game|lab|sim):\s*(.+)$/gm)) {
        lessons++;
        if (!fs.existsSync(path.join(ANIM, val.trim()))) say(file, `${key}: animations/${val.trim()} does not exist`);
    }
}

console.log(`checked ${walk(ANIM).length} animation file(s), ${lessons} lesson link(s)`);
if (problems.length) { console.log(problems.join('\n')); process.exit(1); }
console.log('all good');
