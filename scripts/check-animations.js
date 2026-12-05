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
    const ids = new Set(d.parts.map(p => p.id));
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

// 1. every animation file parses and is internally consistent
for (const file of walk(ANIM).filter(f => f.endsWith('.json'))) {
    let d;
    try { d = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { say(file, `invalid JSON: ${e.message}`); continue; }
    if (file.endsWith('.scenes.json')) checkScenes(file, d);
    else if (file.endsWith('.game.json')) checkGame(file, d);
    else say(file, 'name it *.scenes.json or *.game.json');
}

// 2. every lesson header points at a file that exists
let lessons = 0;
for (const file of walk(ROOT).filter(f => f.endsWith('.md') && !f.startsWith(ANIM))) {
    const m = fs.readFileSync(file, 'utf8').match(/^---\r?\n([\s\S]*?)\r?\n---/);
    if (!m) continue;
    for (const [, key, val] of m[1].matchAll(/^(scenes|game):\s*(.+)$/gm)) {
        lessons++;
        if (!fs.existsSync(path.join(ANIM, val.trim()))) say(file, `${key}: animations/${val.trim()} does not exist`);
    }
}

console.log(`checked ${walk(ANIM).length} animation file(s), ${lessons} lesson link(s)`);
if (problems.length) { console.log(problems.join('\n')); process.exit(1); }
console.log('all good');
