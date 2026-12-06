// Try it: Docker layer cache. Timings and sizes are rough figures for a CPU PyTorch serving app.
const BASE = { 'python:3.11': { pull: 28, gb: 1.02 }, 'python:3.11-slim': { pull: 5, gb: 0.13 } };
const PIP = { secs: 96, gb: 0.85 };

// The Dockerfile as layers. "busts" = which edited files invalidate that layer's cache.
function layers(s) {
    const head = [{ cmd: `FROM ${s.base}`, from: true }, { cmd: 'WORKDIR /app', secs: 0.1, gb: 0 }];
    const pip = { cmd: 'RUN pip install -r requirements.txt', secs: PIP.secs, gb: PIP.gb };
    const all = { cmd: 'COPY . .', secs: 0.6, gb: 0.004, busts: ['app.py', 'requirements.txt'] };
    const body = s.order === 'naive' ? [all, pip]
        : [{ cmd: 'COPY requirements.txt .', secs: 0.1, gb: 0, busts: ['requirements.txt'] }, pip, all];
    return [...head, ...body, { cmd: 'CMD ["uvicorn", "app:app"]', secs: 0, gb: 0 }];
}

// First layer whose cache is gone: everything from there down reruns
function firstStale(s) {
    const L = layers(s), last = s.last;
    if (!last || last.base !== s.base) return 0;
    if (last.order !== s.order) return 2;
    const i = L.findIndex(l => (l.busts || []).some(f => s.edited.includes(f)));
    return i < 0 ? L.length : i;
}

registerLab({
    title: 'Make a 2-minute Docker build take 2 seconds',
    intro: 'You are packaging a model API. Build it, change some code, and watch which layers Docker re-runs. Then reorder the Dockerfile so everyday code changes rebuild almost instantly, and shrink the image.',
    outro: 'Docker reuses a layer only while that instruction **and everything above it** are unchanged. Copy what changes rarely (requirements) before what changes often (code), and start from a slim base. That is the Dockerfile in Part 2.3 of this exercise.',
    state: { base: 'python:3.11', order: 'naive', edited: [], last: null, builds: 0, pulled: [] },
    controls: [
        { id: 'order', label: 'Dockerfile order', type: 'pick', options: [['naive', 'Copy everything first'], ['cached', 'Requirements first']] },
        { id: 'base', label: 'Base image', type: 'pick', options: [['python:3.11', 'python:3.11 (1 GB)'], ['python:3.11-slim', 'python:3.11-slim (130 MB)']] },
    ],
    actions: [
        { id: 'editApp', label: 'Edit app.py', icon: 'edit', run: s => { if (!s.edited.includes('app.py')) s.edited.push('app.py'); return ['  (you changed one line in app.py)']; } },
        { id: 'editReq', label: 'Bump a version in requirements.txt', icon: 'edit_note', run: s => { if (!s.edited.includes('requirements.txt')) s.edited.push('requirements.txt'); return ['  (you changed requirements.txt)']; } },
        {
            id: 'build', label: 'docker build -t ml-api .', icon: 'construction', run: s => {
                const L = layers(s), stale = firstStale(s), out = ['$ docker build -t ml-api .'];
                let secs = 0;
                L.forEach((l, i) => {
                    const t = i < stale ? 0 : l.from ? (s.pulled.includes(s.base) ? 0.4 : BASE[s.base].pull) : l.secs;
                    secs += t;
                    out.push(`[${i + 1}/${L.length}] ${l.cmd.padEnd(38)} ${i < stale ? 'CACHED' : t.toFixed(1) + 's'}`);
                });
                const gb = BASE[s.base].gb + L.reduce((t, l) => t + (l.gb || 0), 0);
                out.push(`✓ built in ${secs.toFixed(1)}s · image ${gb.toFixed(2)} GB`);
                if (!s.pulled.includes(s.base)) s.pulled.push(s.base);
                s.last = { base: s.base, order: s.order, edited: s.edited.slice(), secs, gb, stale };
                s.edited = []; s.builds++;
                return out;
            }
        },
    ],
    derive: s => ({ L: layers(s), stale: firstStale(s) }),
    metrics: [
        { label: 'Last build', value: s => s.last ? s.last.secs.toFixed(1) + ' s' : '—', bad: s => s.last && s.last.secs > 30, fill: s => s.last ? s.last.secs / 130 : 0 },
        { label: 'Image size', value: s => s.last ? s.last.gb.toFixed(2) + ' GB' : '—', bad: s => s.last && s.last.gb > 1.2, fill: s => s.last ? s.last.gb / 2 : 0 },
        { label: 'Builds run', value: s => String(s.builds) },
        { label: 'Files changed', value: s => s.edited.join(', ') || 'none' },
    ],
    views: [
        {
            kind: 'stack', title: 'Dockerfile · what the next build will do',
            rows: (s, d) => d.L.map((l, i) => ({ label: l.cmd, note: i < d.stale ? 'cached' : 'will run', tone: i < d.stale ? 'ok' : l.secs > 10 || l.from ? 'bad' : 'warn' })),
        },
        { kind: 'console', title: 'Terminal' },
    ],
    steps: [
        {
            title: 'Cold build', show: ['build'],
            ask: 'Run your first build. Watch which layer takes the time.',
            goal: s => s.builds >= 1,
            done: 'Every layer ran. Almost all of the time went to **pip install**: downloading PyTorch and friends.',
        },
        {
            title: 'Predict', show: ['build'],
            ask: 'Now you fix a typo in **app.py** and rebuild. With this Dockerfile, which layers re-run?',
            choices: [
                { label: 'Only COPY . .', why: 'Docker cannot know pip install does not depend on app.py: once a layer changes, every layer below it is rebuilt.' },
                { label: 'COPY . . and everything after it, including pip install', correct: true, why: 'Right. COPY . . brings in app.py, so its cache is gone, and pip install sits below it.' },
                { label: 'Every layer, including FROM', why: 'Layers above the change keep their cache. FROM and WORKDIR stay cached.' },
            ],
        },
        {
            title: 'See it', show: ['editApp', 'build'],
            ask: 'Edit app.py, then rebuild. Watch the Dockerfile panel turn red before you press build.',
            goal: s => s.last && s.last.order === 'naive' && s.last.edited.includes('app.py'),
            done: 'A one-line change cost you a full reinstall of every package. On a team, that is every push.',
        },
        {
            title: 'Fix the order', show: ['order', 'editApp', 'build'],
            ask: 'Change the Dockerfile so an **app.py** change rebuilds in **under 5 seconds**.',
            hint: 'Switch to "Requirements first", build once (that build warms the new cache), then edit app.py and build again.',
            goal: s => s.last && s.last.order === 'cached' && s.last.edited.includes('app.py') && s.last.secs < 5,
            done: 'pip install now sits above the line that copies your code, so it stays cached.',
        },
        {
            title: 'Predict again', show: ['order', 'editReq', 'build'],
            ask: 'You bump a version in **requirements.txt**. With the new order, what re-runs?',
            choices: [
                { label: 'Nothing, pip install is cached', why: 'The cache key for COPY requirements.txt is the file content. New content, new layer.' },
                { label: 'COPY requirements.txt, pip install and COPY . .', correct: true, why: 'Right. New dependencies have to be installed: that slow build is the one you actually want.' },
                { label: 'Only COPY requirements.txt', why: 'Everything below a changed layer re-runs, so pip install and COPY . . run too.' },
            ],
        },
        {
            title: 'Shrink it', show: ['order', 'base', 'editApp', 'build'],
            ask: 'Your image is about 1.9 GB and every node has to pull it. Build an image **under 1.2 GB**.',
            hint: 'Most of the base image is compilers and docs you never use at runtime. Try the slim base.',
            goal: s => s.last && s.last.gb < 1.2,
            done: 'Slim base: almost 900 MB gone. Multi-stage builds (Part 2.2) cut the rest by leaving build tools behind.',
        },
    ],
});
