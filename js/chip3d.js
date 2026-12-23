// "Inside an H100": a 3D GPU you can turn and zoom into. A lesson places <div data-chip3d></div>;
// LessonUI.render() calls Chip3D.mountAll(). Three.js (~200 KB) loads only when the widget scrolls near the screen.
(function () {
    const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.188.0/+esm';
    const ROOM_URL = 'https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/environments/RoomEnvironment.js/+esm';
    const AMBER = 0xffb224;

    // ---------- the chip as data (units are arbitrary; the floorplan is simplified) ----------
    // Full GH100: 8 GPCs x 18 SMs = 144. An H100 SXM5 ships with 132 of them on.
    const LANES = 128, SM_W = 0.62, SM_D = 0.6;
    function layout() {
        const sms = [];
        for (let g = 0; g < 8; g++) {
            const cx = (g % 4 - 1.5) * 2.4, cz = g < 4 ? -3.05 : 3.05, off = g % 2 ? 1 : 2; // 4 x 2 + 4 x 1 = 12 off
            for (let i = 0; i < 18; i++)
                sms.push({ x: cx + (i % 3 - 1) * 0.72, z: cz + (Math.floor(i / 3) - 2.5) * 0.7, on: !(i === 7 || (off === 2 && i === 16)) });
        }
        return sms;
    }
    const SMS = layout(), SM_ON = SMS.filter(s => s.on).length;
    const HOME_SM = 4 * 18 + 18 + 13; // front row of the die, close to the camera

    // Latencies are the lesson's own figures (approximate, in clock cycles)
    const HOPS = [
        { name: 'HBM', cycles: '400–800', bar: 600, on: ['hbm'], text: 'Every trip starts off the chip, in HBM. This is the long wait.' },
        { name: 'L2 cache', cycles: '~200', bar: 200, on: ['l2'], text: 'On the chip now. All 132 SMs share this cache.' },
        { name: 'L1 / shared', cycles: '20–30', bar: 25, on: ['l1'], text: 'Inside one SM. Only the threads running here can use it.' },
        { name: 'Registers', cycles: '~1', bar: 1, on: ['regs'], text: 'Right beside the lanes, and close to free to read.' },
        { name: 'Lanes', cycles: '', bar: 0, on: ['lanes'], text: 'The number finally gets used. Most of the time went on the first hop.' },
    ];
    const STEPS = [
        { tab: 'Package', title: 'One chip, with memory beside it', on: ['hbm'],
          text: 'The large square is the GPU die. The lit stacks around it are HBM, the 80 GB your model weights live in. There is room for six stacks; the H100 uses five.',
          stats: [['80 GB', 'HBM3 memory'], ['5 of 6', 'stacks in use']] },
        { tab: 'Chip', title: 'The die is one block, copied 144 times', on: ['sm'],
          text: 'Each tile is a Streaming Multiprocessor (SM), the unit that runs your threads. The dark tiles are switched off, so a small flaw in one SM does not waste the whole chip. Click any lit tile to go inside it.',
          stats: [[String(SM_ON), 'SMs switched on'], ['50 MB', 'L2 cache, the middle strip']] },
        { tab: 'SM', title: 'Inside one SM: four equal parts', on: ['block', 'l1'],
          text: 'The four parts work side by side. They share the strip at the front: 256 KB of fast memory used as L1 cache and shared memory.',
          stats: [['4', 'processing blocks'], ['256 KB', 'L1 / shared memory']] },
        { tab: 'Lanes', title: '32 lanes do the same thing at once', on: ['lanes'],
          text: 'Each small cube is a lane that does one multiply-add at a time. The scheduler gives all 32 the same instruction, each with its own number to work on. The tensor core next to them handles whole matrix blocks.',
          stats: [[`4 × 32 = ${LANES}`, 'lanes in one SM'], [`${SM_ON} × ${LANES} = ${(SM_ON * LANES).toLocaleString('en-US')}`, 'lanes on the chip']] },
        { tab: 'Data trip', title: 'Follow one number to a lane', on: [], hops: true },
    ];

    const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
    const ease = t => t < .5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2;

    // ---------- the scene ----------
    async function buildScene(stage, onPick) {
        const [T, { RoomEnvironment }] = await Promise.all([import(THREE_URL), import(ROOM_URL)]);
        const renderer = new T.WebGLRenderer({ antialias: true, alpha: true }); // throws when WebGL is missing
        renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
        renderer.toneMapping = T.NeutralToneMapping;
        const canvas = renderer.domElement;
        stage.prepend(canvas);

        const scene = new T.Scene(), cam = new T.PerspectiveCamera(32, 1, 0.02, 120);
        const pmrem = new T.PMREMGenerator(renderer);
        scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        scene.environmentIntensity = 0.5;
        pmrem.dispose();
        const sun = new T.DirectionalLight(0xffffff, 1.3);
        sun.position.set(-6, 12, 7);
        scene.add(sun);

        const box = new T.BoxGeometry(1, 1, 1), mats = {};
        const mat = (name, color, rough = .45, metal = .35) => mats[name] = Object.assign(new T.MeshStandardMaterial({ color, roughness: rough, metalness: metal, emissive: AMBER, emissiveIntensity: 0 }), { base: new T.Color(color) });
        const add = (parent, m, x, y, z, w, h, d) => { const o = new T.Mesh(box, m); o.position.set(x, y + h / 2, z); o.scale.set(w, h, d); parent.add(o); return o; };
        const M = new T.Matrix4(), Q = new T.Quaternion();
        const many = (parent, m, list) => { // list: [x, y, z, w, h, d], y is the bottom
            const o = new T.InstancedMesh(box, m, list.length);
            list.forEach(([x, y, z, w, h, d], i) => o.setMatrixAt(i, M.compose(new T.Vector3(x, y + h / 2, z), Q, new T.Vector3(w, h, d))));
            parent.add(o);
            return o;
        };

        // package
        add(scene, mat('board', 0x16181d, .8, .1), 0, -.5, 0, 18.4, .3, 15.4);
        add(scene, mat('carrier', 0x2b2f38, .6, .3), 0, -.2, 0, 16.6, .2, 13.4);
        add(scene, mat('die', 0x14161b, .3, .6), 0, 0, 0, 10.1, .3, 11.4);
        mat('hbm', 0x59606f); mat('spare', 0x23262d, .7, .2);
        const slabs = [];
        for (let i = 0; i < 6; i++) {
            const x = i % 2 ? 6.65 : -6.65, z = (Math.floor(i / 2) - 1) * 3.9;
            if (i === 4) add(scene, mats.spare, x, 0, z, 2.5, .72, 3.4); // the unused sixth site
            else for (let k = 0; k < 4; k++) slabs.push([x, k * .19, z, 2.5 - k * .05, .15, 3.4 - k * .05]);
        }
        many(scene, mats.hbm, slabs);
        many(scene, mat('l2', 0x4d5666), Array.from({ length: 16 }, (_, i) => [(i % 8 - 3.5) * 1.19, .3, i < 8 ? -.32 : .32, 1.12, .1, .56]));

        // SM tiles. Colour is per instance: lit ones follow mats.sm, dark ones never light up
        const lit = SMS.filter(s => s.on), tile = s => [s.x, .3, s.z, SM_W, .12, SM_D];
        const smMesh = many(scene, mat('sm', 0x6b7383), lit.map(tile));
        many(scene, mats.spare, SMS.filter(s => !s.on).map(s => [s.x, .3, s.z, SM_W, .04, SM_D]));

        // one SM in detail: built 10 x 9.6 units wide, shrunk to a tile
        const K = SM_W / 10, sm = new T.Group();
        sm.scale.setScalar(K);
        add(sm, mat('smBase', 0x1b1e25, .5, .4), 0, 0, 0, 10, .4, 9.6);
        mat('block', 0x39404d); mat('regs', 0x6d7787); mat('sched', 0x4c5464); mat('tensor', 0x8a93a5, .3, .5);
        const lanes = [];
        for (let b = 0; b < 4; b++) {
            const bx = b % 2 ? 2.45 : -2.45, bz = b < 2 ? -2.75 : 1.2;
            add(sm, mats.block, bx, .4, bz, 4.6, .2, 3.7);
            add(sm, mats.sched, bx, .6, bz - 1.5, 4.2, .3, .4);
            add(sm, mats.regs, bx, .6, bz - .92, 4.2, .3, .5);
            add(sm, mats.tensor, bx + 1.6, .6, bz + .6, 1, .55, 2.1);
            for (let i = 0; i < 32; i++) lanes.push([bx - 1.9 + (i % 8) * .41, .6, bz - .22 + Math.floor(i / 8) * .54, .31, .42, .42]);
        }
        many(sm, mat('lanes', 0x98a1b3, .35, .3), lanes);
        add(sm, mat('l1', 0x59667a), 0, .4, 3.95, 9.5, .4, 1.2);
        scene.add(sm);

        const dot = new T.Mesh(new T.SphereGeometry(1, 20, 14), new T.MeshBasicMaterial({ color: 0xffffff }));
        dot.add(new T.Mesh(new T.SphereGeometry(1.35, 20, 14), new T.MeshBasicMaterial({ color: 0x0a0a0a, side: T.BackSide }))); // dark outline, so it shows on amber
        dot.visible = false;
        scene.add(dot);

        // ---------- where things are ----------
        let home = SMS[HOME_SM], hidden = -1;
        const inSm = (x, y, z) => new T.Vector3(home.x + x * K, .3 + y * K, home.z + z * K);
        const V = (x, y, z) => new T.Vector3(x, y, z);
        const openSm = open => { // swap the plain tile for the detailed one
            const set = (i, on) => { const t = tile(lit[i]); smMesh.setMatrixAt(i, M.compose(V(t[0], t[1] + t[4] / 2, t[2]), Q, on ? V(t[3], t[4], t[5]) : V(0, 0, 0))); };
            if (hidden >= 0) set(hidden, true);
            hidden = open ? lit.indexOf(home) : -1;
            if (open) { set(hidden, false); sm.position.set(home.x, .3, home.z); }
            sm.visible = open;
            smMesh.instanceMatrix.needsUpdate = true;
        };
        const views = { // target, distance, turn, tilt, labels
            pkg: () => [V(0, 0, 0), 31, -.5, .72, [['GPU die', V(0, .5, -5.2)], ['HBM', V(6.65, .9, 0)], ['Empty site', V(-6.65, .9, 3.9)]]],
            chip: () => [V(0, 0, 0), 23, -.22, .95, [['L2 cache', V(0, .5, 0)], ['One SM', V(home.x, .5, home.z)]]],
            sm: () => [inSm(0, 0, .2), 1.5, -.3, .85, [['Block 1', inSm(-2.45, 1, -2.75)], ['Block 2', inSm(2.45, 1, -2.75)], ['Block 3', inSm(-2.45, 1, 1.2)], ['Block 4', inSm(2.45, 1, 1.2)], ['L1 / shared memory', inSm(0, .9, 4)]]],
            block: () => [inSm(-2.45, .5, 1.1), .62, -.3, .8, [['Scheduler', inSm(-3.6, 1, -.3)], ['Registers', inSm(-1.4, 1, .28)], ['32 lanes', inSm(-2.9, 1.1, 1.8)], ['Tensor core', inSm(-.85, 1.2, 1.8)]]],
        };
        const hopAt = [() => V(6.65, 1, 3.9), () => V(home.x, .55, .32), () => inSm(-2.45, 1.1, 3.95), () => inSm(-2.45, 1.2, .28), () => inSm(-2.5, 1.3, 1.4)];
        const hopView = [() => [V(3.4, 0, 2.6), 17, -.35, .8, [['HBM', V(6.65, .9, 3)]]], () => [V(home.x, 0, 1.6), 9, -.3, .85, [['L2 cache', V(home.x, .5, .1)]]],
            () => [...views.sm().slice(0, 4), [['L1 / shared memory', inSm(1.2, .9, 4)]]], () => [...views.block().slice(0, 4), [['Registers', inSm(-1.2, 1, .28)]]], () => [...views.block().slice(0, 4), [['Lanes', inSm(-1.6, 1.1, 2.3)]]]];
        const dotSize = [.24, .13, .024, .011, .011];

        // ---------- camera, labels, drawing on demand ----------
        const labels = document.createElement('div');
        labels.className = 'c3-labels'; labels.setAttribute('aria-hidden', 'true');
        stage.append(labels);
        let view = null, tags = [], frame = 0, moving = null, ro;
        const cur = { t: V(0, 0, 0), d: 40, yaw: -.9, tilt: .6 };
        const goal = {};
        const fit = () => Math.max(1, 1.35 / cam.aspect); // step back on narrow screens
        const draw = () => {
            const d = cur.d * fit(), c = Math.cos(cur.tilt);
            cam.position.set(cur.t.x + Math.sin(cur.yaw) * c * d, cur.t.y + Math.sin(cur.tilt) * d, cur.t.z + Math.cos(cur.yaw) * c * d);
            cam.lookAt(cur.t);
            renderer.render(scene, cam);
            const w = stage.clientWidth, h = stage.clientHeight, p = V(0, 0, 0);
            tags.forEach(([el, at]) => { p.copy(at).project(cam); el.style.transform = `translate(${(p.x + 1) / 2 * w}px, ${(1 - p.y) / 2 * h}px) translate(-50%, -100%)`; });
        };
        const tick = now => {
            frame = 0;
            if (moving) {
                const k = Math.min(1, (now - moving.t0) / moving.ms), e = ease(Math.max(0, k)), a = moving.from, b = moving.to;
                cur.d = a.d * (b.d / a.d) ** e; // even zoom speed across a 50x range
                const s = Math.abs(a.d - b.d) < a.d * .05 ? e : (a.d - cur.d) / (a.d - b.d); // the target lands together with the zoom
                cur.t.lerpVectors(a.t, b.t, s);
                cur.yaw = a.yaw + (b.yaw - a.yaw) * e; cur.tilt = a.tilt + (b.tilt - a.tilt) * e;
                for (const n in mats) { mats[n].color.lerpColors(moving.col[n][0], goal[n].color, e); mats[n].emissiveIntensity = moving.col[n][1] + (goal[n].glow - moving.col[n][1]) * e; }
                if (moving.dot) { dot.position.lerpVectors(moving.dot[0], moving.dot[1], s); dot.scale.setScalar(moving.dot[2] * (moving.dot[3] / moving.dot[2]) ** e); }
                if (k >= 1) { const done = moving.done; moving = null; labels.classList.add('is-on'); done?.(); }
            }
            draw();
            if (moving) frame = requestAnimationFrame(tick);
        };
        const redraw = () => { frame ||= requestAnimationFrame(tick); };

        function go(v, on, { ms = 1500, dotTo = null, done } = {}) {
            const [t, d, yaw, tilt, marks] = v;
            view = { yaw, tilt };
            for (const n in mats) {
                const hot = on.includes(n);
                goal[n] = { color: hot ? new T.Color(AMBER) : mats[n].base.clone(), glow: hot ? .1 : 0 };
            }
            labels.classList.remove('is-on');
            labels.replaceChildren(...(tags = marks.map(([name, at]) => { const el = document.createElement('span'); el.textContent = name; return [el, at]; })).map(x => x[0]));
            const col = {};
            for (const n in mats) col[n] = [mats[n].color.clone(), mats[n].emissiveIntensity];
            moving = { t0: performance.now(), ms: calm() ? 1 : ms, from: { ...cur, t: cur.t.clone() }, to: { t, d, yaw, tilt }, col, done,
                dot: dotTo && [dot.visible ? dot.position.clone() : dotTo.at.clone(), dotTo.at, dot.visible ? dot.scale.x : dotTo.size, dotTo.size] };
            dot.visible = !!dotTo;
            redraw();
        }

        // drag or arrow keys turn the chip; up-and-down swipes still scroll the page
        const turn = (dx, dy) => {
            if (moving || !view) return;
            cur.yaw = Math.max(view.yaw - 1.4, Math.min(view.yaw + 1.4, cur.yaw - dx));
            cur.tilt = Math.max(.25, Math.min(1.5, cur.tilt + dy));
            redraw();
        };
        let drag = null;
        canvas.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY }; canvas.setPointerCapture(e.pointerId); });
        canvas.addEventListener('pointermove', e => { if (!drag) return; turn((e.clientX - drag.x) * .006, (e.clientY - drag.y) * .005); drag.x = e.clientX; drag.y = e.clientY; });
        canvas.addEventListener('pointercancel', () => { drag = null; });
        canvas.addEventListener('pointerup', e => {
            const click = drag && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 5;
            drag = null;
            if (!click || moving) return;
            const r = canvas.getBoundingClientRect(), ray = new T.Raycaster();
            ray.setFromCamera(new T.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam);
            const hit = ray.intersectObject(smMesh)[0];
            if (hit && hidden < 0) { home = lit[hit.instanceId]; onPick(); }
        });
        stage.addEventListener('keydown', e => {
            const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key];
            if (k) { e.preventDefault(); turn(...k); }
        });

        ro = new ResizeObserver(() => {
            const w = stage.clientWidth, h = stage.clientHeight;
            if (!w || !h) return;
            renderer.setSize(w, h, false);
            cam.aspect = w / h; cam.updateProjectionMatrix();
            redraw();
        });
        ro.observe(stage);

        return {
            step(i) { openSm(i >= 2); go(views[['pkg', 'chip', 'sm', 'block'][i]](), STEPS[i].on); },
            hop(i, done) { openSm(true); go(hopView[i](), HOPS[i].on, { ms: i ? 1700 : 1400, dotTo: { at: hopAt[i](), size: dotSize[i] }, done }); },
            destroy() {
                cancelAnimationFrame(frame); moving = null; ro.disconnect();
                scene.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
                scene.environment.dispose(); renderer.dispose(); renderer.forceContextLoss();
            },
        };
    }

    // ---------- the widget: works as a step-by-step explainer even if the 3D never loads ----------
    let live = []; // widgets on the current page
    function mount(el) {
        el.className = 'c3';
        el.innerHTML = `
            <div class="c3-top"><span class="c3-tag">Look inside</span><b>NVIDIA H100, from the package to one lane</b></div>
            <div class="c3-stage" tabindex="0" role="img" aria-label="3D model of an H100 GPU. The text below describes each view. Arrow keys turn it.">
                <img src="assets/chip3d/h100.jpg" alt="" loading="lazy"><p class="c3-hint">Drag to turn</p></div>
            <div class="c3-tabs" role="group" aria-label="Zoom level">${STEPS.map((s, i) => `<button type="button" data-i="${i}"><i>${i + 1}</i>${esc(s.tab)}</button>`).join('')}</div>
            <div class="c3-body" aria-live="polite"></div>`;
        const stage = el.querySelector('.c3-stage'), body = el.querySelector('.c3-body'), tabs = [...el.querySelectorAll('.c3-tabs button')];
        const w = { scene: null, dead: false, timer: 0 };
        let step = 0;

        const showHop = i => {
            clearTimeout(w.timer);
            body.querySelectorAll('.c3-hops button').forEach((b, k) => { b.classList.toggle('is-on', k === i); b.setAttribute('aria-pressed', k === i); });
            body.querySelector('.c3-now').textContent = HOPS[i].text;
            const next = () => { if (!calm() && i < HOPS.length - 1) w.timer = setTimeout(showHop, 1900, i + 1); };
            if (w.scene) w.scene.hop(i, next);
        };
        const show = i => {
            step = i;
            clearTimeout(w.timer);
            const s = STEPS[i];
            tabs.forEach((b, k) => { b.classList.toggle('is-on', k === i); b.setAttribute('aria-pressed', k === i); });
            body.innerHTML = `<h4>${esc(s.title)}</h4>` + (s.hops
                ? `<p class="c3-now"></p><div class="c3-hops">${HOPS.map((h, k) => `<button type="button" data-hop="${k}"><span>${esc(h.name)}</span><i style="--w:${h.bar / 6}%"></i><b>${esc(h.cycles)}</b></button>`).join('')}</div>
                   <p class="c3-note">Wait in clock cycles. Approximate; it varies by GPU generation.</p>`
                : `<p>${esc(s.text)}</p><dl>${s.stats.map(([v, k]) => `<div><dd>${esc(v)}</dd><dt>${esc(k)}</dt></div>`).join('')}</dl>`);
            if (s.hops) showHop(0); else w.scene?.step(i);
        };
        tabs.forEach(b => b.addEventListener('click', () => show(+b.dataset.i)));
        body.addEventListener('click', e => { const b = e.target.closest('[data-hop]'); if (b) showHop(+b.dataset.hop); });
        show(0);

        const near = new IntersectionObserver(async ([en]) => {
            if (!en.isIntersecting) return;
            near.disconnect();
            try {
                const scene = await buildScene(stage, () => show(2));
                if (w.dead) return scene.destroy();
                w.scene = scene;
                el.classList.add('is-3d');
                show(step);
            } catch (e) {
                console.warn('3D chip unavailable, keeping the still picture:', e);
                stage.querySelector('canvas')?.remove();
                el.classList.add('is-still');
            }
        }, { rootMargin: '300px' });
        near.observe(stage);
        w.destroy = () => { w.dead = true; clearTimeout(w.timer); near.disconnect(); w.scene?.destroy(); };
        live.push(w);
    }

    window.Chip3D = {
        counts: { all: SMS.length, on: SM_ON },
        mountAll(root) { live.forEach(w => w.destroy()); live = []; root.querySelectorAll('[data-chip3d]').forEach(mount); },
    };
    console.assert(SMS.length === 144 && SM_ON === 132, 'chip3d: an H100 has 132 of 144 SMs on');
})();
