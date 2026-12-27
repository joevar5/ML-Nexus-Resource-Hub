const fs = require('fs');
const path = require('path');

const IGNORED_DIRS = ['.git', '.github', '.impeccable', '.claude-plugin', 'animations', 'node_modules', 'plugin', 'scripts', 'venv', '.venv', '.pytest_cache', '__pycache__', '.playwright-cli'];

// Marker file name used to mark a folder as a "draft" (in-progress / not ready to publish).
// Any directory that contains a file with this name will be skipped entirely by the indexer,
// along with all of its contents. To publish a folder later, simply delete the marker file
// and re-run `npm run build-index`.
const DRAFT_MARKER = '.draft';

const ALLOWED_EXTENSIONS = ['.md', '.py', '.js', '.json', '.yaml', '.yml', '.sh', '.txt', '.toml', '.ini', '.cfg', '.env', '.example'];
const ALLOWED_EXACT_NAMES = ['Dockerfile'];

function shouldIncludeFile(file) {
    const lower = file.toLowerCase();
    if (ALLOWED_EXACT_NAMES.some(name => lower === name.toLowerCase())) {
        return true;
    }
    const ext = path.extname(lower);
    if (ALLOWED_EXTENSIONS.includes(ext)) {
        return true;
    }
    if (lower.endsWith('dockerfile')) {
        return true;
    }
    return false;
}

function extractTitle(filePath) {
    try {
        const content = fs.readFileSync(filePath, 'utf8');
        const lines = content.split('\n');
        for (let line of lines) {
            line = line.trim();
            if (line.startsWith('# ')) {
                return line.substring(2).trim();
            }
        }
    } catch (err) {
        console.error(`Error reading title from ${filePath}:`, err);
    }
    // Fallback: format filename nicely
    const base = path.basename(filePath, '.md');
    return base
        .split(/[-_]+/)
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}

// Returns true if the given directory contains a draft marker file,
// meaning it (and everything inside it) should be excluded from the index.
function isDraftDir(dirPath) {
    try {
        const entries = fs.readdirSync(dirPath);
        return entries.includes(DRAFT_MARKER);
    } catch (err) {
        return false;
    }
}

function scanDir(dirPath, relativeRoot = '') {
    const items = [];
    let files;
    try {
        files = fs.readdirSync(dirPath);
    } catch (err) {
        console.error(`Error reading directory ${dirPath}:`, err);
        return [];
    }

    for (const file of files) {
        if (IGNORED_DIRS.includes(file)) continue;

        const fullPath = path.join(dirPath, file);
        const relPath = relativeRoot ? path.join(relativeRoot, file) : file;

        let stat;
        try {
            stat = fs.statSync(fullPath);
        } catch (err) {
            console.error(`Error statting path ${fullPath}:`, err);
            continue;
        }

        if (stat.isDirectory()) {
            // Skip directories marked as draft (in-progress / not ready to publish)
            if (isDraftDir(fullPath)) {
                continue;
            }
            const subItems = scanDir(fullPath, relPath);
            if (subItems.length > 0) {
                items.push({
                    name: file,
                    type: 'directory',
                    children: subItems
                });
            }
        } else if (shouldIncludeFile(file)) {
            // Skip root level files to keep the index clean
            if (!relativeRoot) {
                continue;
            }
            let title;
            if (file.endsWith('.md')) {
                title = extractTitle(fullPath);
            } else {
                title = file;
            }
            items.push({
                name: title,
                type: 'file',
                path: relPath
            });
        }
    }

    // Sort items: directories first, then files, both alphabetically
    items.sort((a, b) => {
        if (a.type !== b.type) {
            return a.type === 'directory' ? -1 : 1;
        }
        return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
    });

    return items;
}

const rootDir = path.resolve(__dirname, '..');
const structure = scanDir(rootDir);

const outputPath = path.join(rootDir, 'structure.json');
try {
    fs.writeFileSync(outputPath, JSON.stringify(structure, null, 2), 'utf8');
    console.log(`Generated dynamic index in structure.json with ${structure.length} top-level categories.`);
} catch (err) {
    console.error('Error writing structure.json:', err);
    process.exit(1);
}

// search-index.json: the ## and ### headings of every lesson, so the site's search finds topics that aren't in a title.
const headings = {};
(function collect(nodes) {
    for (const n of nodes) {
        if (n.type === 'directory') { if (!n.name.startsWith('.')) collect(n.children); continue; }
        if (!n.path.endsWith('.md')) continue;
        const text = fs.readFileSync(path.join(rootDir, n.path), 'utf8').replace(/^```[\s\S]*?^```/gm, '');
        const found = [...text.matchAll(/^#{2,3} +(.+)$/gm)].map(m => m[1].replace(/[*`]|\]\([^)]*\)|\[/g, '').trim())
            .filter(h => !/^(question \d|answer|overview|contents|table of contents)/i.test(h));
        if (found.length) headings[n.path] = found;
    }
})(structure);
try {
    fs.writeFileSync(path.join(rootDir, 'search-index.json'), JSON.stringify(headings), 'utf8');
} catch (err) {
    console.error('Error writing search-index.json:', err);
    process.exit(1);
}

// llms.txt: a plain-text map of every lesson so learners can point ChatGPT (or any AI) at the whole curriculum.
const RAW_BASE = 'https://raw.githubusercontent.com/joevar5/ML-Nexus-Resource-Hub/main/';
function llmsSection(nodes, depth) {
    return nodes.map(node => {
        if (node.type === 'directory') {
            if (node.name.startsWith('.')) return ''; // local tool folders, not lessons
            const body = llmsSection(node.children, depth + 1);
            return body.trim() ? `\n${'#'.repeat(Math.min(depth, 6))} ${node.name}\n` + body : '';
        }
        if (!node.path.endsWith('.md')) return '';
        const url = RAW_BASE + node.path.split(path.sep).map(encodeURIComponent).join('/');
        return `- [${node.name}](${url})\n`;
    }).join('');
}
const llms = `# InfraDojo (ML-Nexus-Resource-Hub)

> Hands-on curriculum for AI Infrastructure, MLOps, ML/GenAI system design and GenAI engineering. Every link below is the raw markdown of one lesson.

Paste this file's URL into ChatGPT and ask it to build you a study plan, teach a lesson, or quiz you.
` + llmsSection(structure, 2);
try {
    fs.writeFileSync(path.join(rootDir, 'llms.txt'), llms, 'utf8');
    console.log(`Generated llms.txt (${llms.split('\n- [').length - 1} lessons).`);
} catch (err) {
    console.error('Error writing llms.txt:', err);
    process.exit(1);
}

// Skill catalog: one compact file per track, bundled with the InfraDojo agent skill (plugin/).
// Each lesson carries its page on the website (#slug, same rule as the site's js/slug.js),
// so the skill sends learners to the site without hardcoding any URL.
const SITE = 'https://infradojo.joel-varghese.top/';
const { slugFor } = require('../js/slug.js');
const CATALOG_DIR = path.join(rootDir, 'plugin/infradojo/skills/infradojo/catalog');
const slugCount = new Map();
(function countSlugs(nodes) {
    for (const n of nodes) {
        if (n.type === 'file') slugCount.set(slugFor(n.path), (slugCount.get(slugFor(n.path)) || 0) + 1);
        else countSlugs(n.children);
    }
})(structure);
// Two paths with one slug get no short link on the site (app.js flattenTree), so not here either.
const sitePage = p => slugCount.get(slugFor(p)) === 1 ? slugFor(p) : encodeURIComponent(p);
function catalogLines(nodes, dir, out) {
    const files = nodes.filter(n => n.type === 'file' && n.path.endsWith('.md'));
    if (files.length) {
        out.push(`\n## ${dir}`);
        files.forEach(f => out.push(`- ${path.basename(f.path)} | ${f.name} | ${sitePage(f.path)}`));
    }
    nodes.filter(n => n.type === 'directory' && !n.name.startsWith('.'))
        .forEach(n => catalogLines(n.children, `${dir}/${n.name}`, out));
    return out;
}
try {
    fs.rmSync(CATALOG_DIR, { recursive: true, force: true });
    fs.mkdirSync(CATALOG_DIR, { recursive: true });
    const tracks = structure.filter(n => n.type === 'directory' && !n.name.startsWith('.'));
    for (const track of tracks) {
        const slug = track.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
        const body = catalogLines(track.children, track.name, []).join('\n');
        if (!body) continue; // folders with no lessons (e.g. js/)
        fs.writeFileSync(path.join(CATALOG_DIR, `${slug}.md`),
            `# ${track.name}\n\nSite: ${SITE}\nEach heading is a folder; each line is \`file | title | page\`.\n- Lesson file = heading + "/" + file. Read it from the local repo, or fetch Site + that path with each segment URL-encoded.\n- Lesson page on the website = Site + "#" + page.\n${body}\n`, 'utf8');
    }
    console.log(`Generated skill catalog for ${tracks.length} tracks.`);
} catch (err) {
    console.error('Error writing skill catalog:', err);
    process.exit(1);
}
