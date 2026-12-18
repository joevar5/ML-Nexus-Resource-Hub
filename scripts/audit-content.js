// Content audit, step 1: mechanical checks over every tracked markdown file. Reports only, edits nothing.
// Run: node scripts/audit-content.js          -> audit/REPORT.md
//      node scripts/audit-content.js --urls   -> also checks external links (slow, ~2k requests)
const fs = require('fs');
const path = require('path');
const { execSync, spawnSync } = require('child_process');

const ROOT = path.join(__dirname, '..');
const OUT = path.join(ROOT, 'audit', 'REPORT.md');
const CHECK_URLS = process.argv.includes('--urls');

const files = execSync('git ls-files -z "*.md"', { cwd: ROOT }).toString().split('\0')
    .filter(f => f && !f.startsWith('animations/') && !f.startsWith('audit/'));

const STALE = [
    [/\bgpt-3\.5(-turbo)?\b/i, 'GPT-3.5'], [/text-davinci/i, 'text-davinci'], [/\bllama[- ]?2\b/i, 'Llama 2'],
    [/claude-(2|instant)/i, 'Claude 2 / Instant'], [/\bgpt-4-(0314|0613|32k)\b/i, 'old GPT-4 snapshot'],
    [/extensions\/v1beta1|apps\/v1beta\d/, 'removed K8s API version'], [/PodSecurityPolicy/, 'PodSecurityPolicy (removed in K8s 1.25)'],
    [/dockershim/i, 'dockershim (removed in K8s 1.24)'], [/docker-compose\s+up|^version:\s*['"]?[23]/m, 'docker-compose v1 / compose "version:" key'],
    [/\bpython\s*3\.[0-7]\b/i, 'Python <= 3.7'], [/langchain\.(llms|chat_models)\b/, 'pre-0.1 LangChain import'],
];
// TODO is only flagged as an author's note ("TODO:" outside code/quotes); exercises legitimately talk about TODO stubs.
const PLACEHOLDER = /(^|[^`"'\w])(TODO|FIXME|XXX):|\bTBD\b(?!")|lorem ipsum|\[insert\s/i;
const FILLER = /in today's (fast-paced|rapidly)|rapidly evolving landscape|\bdelve\b|it'?s (important|worth) (to note|noting)|in conclusion,/i;

const byFile = new Map();          // file -> [{kind, line, msg}]
const add = (f, kind, line, msg) => { if (!byFile.has(f)) byFile.set(f, []); byFile.get(f).push({ kind, line, msg }); };
const urls = new Map();            // url -> [file:line]
const paras = new Map();           // normalized paragraph -> [file]
const pyBlocks = [];               // {file, line, code}

for (const f of files) {
    const text = fs.readFileSync(path.join(ROOT, f), 'utf8');
    const lines = text.split('\n');
    const words = (text.match(/\S+/g) || []).length;
    // Build Lab / Arena pages are stubs whose content lives in a .json; short READMEs are index pages.
    const stub = /^---[\s\S]*?^(sim|arena|scenes):/m.test(text) || path.basename(f).toLowerCase() === 'readme.md';
    if (words < 150 && !stub) add(f, 'thin', 0, `only ${words} words`);
    if (words > 8000) add(f, 'huge', 0, `${words} words, consider splitting`);

    let fence = null, fenceStart = 0, buf = [];
    lines.forEach((ln, i) => {
        const n = i + 1;
        const m = ln.match(/^\s*(```+|~~~+)\s*([\w+-]*)/);
        if (m) {
            if (!fence) { fence = m[2].toLowerCase() || 'plain'; fenceStart = n; buf = []; return; }
            const code = buf.join('\n');
            if (fence === 'json') { try { JSON.parse(code); } catch (e) { if (!/\/\/|\.\.\./.test(code)) add(f, 'code', fenceStart, `JSON block does not parse: ${e.message}`); } }
            if (fence === 'python' || fence === 'py') pyBlocks.push({ file: f, line: fenceStart, code });
            fence = null; return;
        }
        if (fence) { buf.push(ln); return; }
        if (PLACEHOLDER.test(ln)) add(f, 'placeholder', n, ln.trim().slice(0, 100));
        if (FILLER.test(ln)) add(f, 'filler', n, ln.trim().slice(0, 100));
        for (const [re, name] of STALE) if (re.test(ln)) add(f, 'stale', n, name);
        for (const [, href] of ln.matchAll(/\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\)/g)) {
            if (/^https?:\/\//.test(href)) { if (!urls.has(href)) urls.set(href, []); urls.get(href).push(`${f}:${n}`); continue; }
            if (/^(#|mailto:|data:)/.test(href)) continue;
            let target;
            try { target = decodeURIComponent(href.split('#')[0]); } catch { target = href.split('#')[0]; }
            if (!target) continue;
            const abs = path.join(ROOT, path.dirname(f), target);
            const ok = fs.existsSync(abs) && (!fs.statSync(abs).isDirectory() ||
                ['README.md', 'readme.md'].some(r => fs.existsSync(path.join(abs, r))));
            if (!ok) add(f, 'link', n, `broken link → ${href}`);
        }
    });
    if (fence) add(f, 'code', fenceStart, 'code fence never closed');

    for (const p of text.split(/\n\s*\n/)) {
        const norm = p.replace(/\s+/g, ' ').trim();
        if (norm.length < 300 || /^[|`#<]/.test(norm)) continue;
        if (!paras.has(norm)) paras.set(norm, new Set());
        paras.get(norm).add(f);
    }
}

// Python syntax: one interpreter for all blocks. Snippets with prompts/placeholders are skipped, not failed.
const py = spawnSync('python3', ['-I', '-c', `
import ast, json, sys, textwrap
out = []
for b in json.load(sys.stdin):
    c = textwrap.dedent(b["code"])
    if not c.strip() or c.lstrip().startswith((">>>", "$")) or "<your" in c or "..." in c.split("\\n")[0]: continue
    try: ast.parse(c)
    except SyntaxError as e: out.append([b["file"], b["line"] + (e.lineno or 0), e.msg])
print(json.dumps(out))`], { input: JSON.stringify(pyBlocks), maxBuffer: 64 << 20 });
if (py.status === 0) for (const [f, n, msg] of JSON.parse(py.stdout)) add(f, 'code', n, `Python syntax: ${msg}`);
else console.error('python3 check skipped:', py.stderr.toString().slice(0, 200));

for (const [p, fs_] of paras) if (fs_.size > 1) {
    const list = [...fs_];
    for (const f of list) add(f, 'dup', 0, `paragraph shared with ${list.filter(x => x !== f).join(', ')}: "${p.slice(0, 70)}…"`);
}

async function checkUrls() {
    const list = [...urls.keys()], dead = [], blocked = [];
    let i = 0;
    const one = async u => {
        for (const method of ['HEAD', 'GET']) {
            try {
                const r = await fetch(u, { method, redirect: 'follow', signal: AbortSignal.timeout(12000), headers: { 'user-agent': 'Mozilla/5.0 link-checker' } });
                if (r.ok) return;
                if ([404, 410].includes(r.status) && method === 'GET') return dead.push([u, r.status]);
                if (method === 'GET') return blocked.push([u, r.status]);
            } catch (e) { if (method === 'GET') return dead.push([u, e.cause?.code || e.name]); }
        }
    };
    await Promise.all(Array.from({ length: 16 }, async () => { while (i < list.length) await one(list[i++]); }));
    for (const [u, s] of dead) for (const at of urls.get(u)) { const [f, n] = at.split(/:(?=\d+$)/); add(f, 'deadurl', +n, `${s} ${u}`); }
    return { total: list.length, dead: dead.length, blocked };
}

(async () => {
    const urlRes = CHECK_URLS ? await checkUrls() : null;
    const KINDS = { link: 'Broken internal links', deadurl: 'Dead external URLs', code: 'Code that does not parse', stale: 'Outdated tech named',
        placeholder: 'Placeholders / TODOs', thin: 'Thin files', huge: 'Very long files', filler: 'Filler phrasing', dup: 'Duplicated paragraphs' };
    const count = k => [...byFile.values()].flat().filter(x => x.kind === k).length;
    const area = f => f.split('/').slice(0, f.startsWith('AI Infrastructure') ? 3 : 2).join('/');

    let md = `# Content audit — mechanical sweep\n\nGenerated by \`node scripts/audit-content.js${CHECK_URLS ? ' --urls' : ''}\` on ${new Date().toISOString().slice(0, 10)}. `
        + `${files.length} markdown files. This finds *mechanical* problems only; accuracy and depth are judged in the per-module reviews.\n\n`
        + `| Check | Hits |\n|---|---|\n` + Object.entries(KINDS).map(([k, v]) => `| ${v} | ${k === 'deadurl' && !CHECK_URLS ? 'not run (use --urls)' : count(k)} |`).join('\n') + '\n';
    if (urlRes) md += `\nExternal URLs: ${urlRes.total} checked, ${urlRes.dead} dead, ${urlRes.blocked.length} refused the checker (403/429 etc., check by hand).\n`;

    const groups = new Map();
    for (const f of [...byFile.keys()].sort()) { const a = area(f); if (!groups.has(a)) groups.set(a, []); groups.get(a).push(f); }
    for (const [a, fl] of groups) {
        md += `\n## ${a}\n`;
        for (const f of fl) {
            md += `\n**[${f.slice(a.length + 1) || f}](../${encodeURI(f)})**\n`;
            for (const x of byFile.get(f).sort((p, q) => p.line - q.line)) md += `- \`${x.kind}\`${x.line ? ` L${x.line}` : ''}: ${x.msg.replace(/\|/g, '\\|')}\n`;
        }
    }
    if (urlRes?.blocked.length) md += `\n## URLs that refused the checker\n\n` + urlRes.blocked.map(([u, s]) => `- ${s} ${u}`).join('\n') + '\n';

    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    fs.writeFileSync(OUT, md);
    console.log(`${files.length} files; ` + Object.entries(KINDS).map(([k, v]) => `${v}: ${count(k)}`).join(', ') + `\n→ ${path.relative(ROOT, OUT)}`);
})();
