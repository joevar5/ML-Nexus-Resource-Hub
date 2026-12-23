// Shared 3D widget: a stage you can turn, up to five tabs, and text that works even if the 3D never loads.
// A page places <div data-scene3d="kv-cache"></div> (optional data-step="3" opens on that tab, counted from 0).
// Each model registers itself: Scene3D.register(name, { title, label, img, steps, state?, tall?, build(k, w) }).
// Three.js (~200 KB) loads only when a widget scrolls near the screen.
(function () {
    const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.188.0/+esm';
    const ROOM_URL = 'https://cdn.jsdelivr.net/npm/three@0.188.0/examples/jsm/environments/RoomEnvironment.js/+esm';
    const AMBER = 0xffb224;

    const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
    const ease = t => t < .5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2;

    // ---------- the stage: scene, camera, labels, turning, drawing on demand ----------
    async function openStage(stage) {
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

        // building blocks for the models: named materials (go() lights them by name) and boxes
        const box = new T.BoxGeometry(1, 1, 1), mats = {};
        const mat = (name, color, rough = .45, metal = .35) => mats[name] = Object.assign(new T.MeshStandardMaterial({ color, roughness: rough, metalness: metal, emissive: AMBER, emissiveIntensity: 0 }), { base: new T.Color(color) });
        const add = (parent, m, x, y, z, w, h, d) => { const o = new T.Mesh(box, m); o.position.set(x, y + h / 2, z); o.scale.set(w, h, d); parent.add(o); return o; };
        const M = new T.Matrix4(), Q = new T.Quaternion(), V = (x, y, z) => new T.Vector3(x, y, z);
        const put = (mesh, i, [x, y, z, w, h, d]) => mesh.setMatrixAt(i, M.compose(V(x, y + h / 2, z), Q, V(w, h, d))); // y is the bottom
        const many = (parent, m, list) => { // list: [x, y, z, w, h, d]
            const o = new T.InstancedMesh(box, m, list.length);
            list.forEach((b, i) => put(o, i, b));
            parent.add(o);
            return o;
        };

        const labels = document.createElement('div');
        labels.className = 'c3-labels'; labels.setAttribute('aria-hidden', 'true');
        stage.append(labels);
        let view = null, tags = [], frame = 0, moving = null;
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
                moving.tween?.(e, s);
                if (k >= 1) { const done = moving.done; moving = null; labels.classList.add('is-on'); done?.(); }
            }
            draw();
            if (moving) frame = requestAnimationFrame(tick);
        };
        const redraw = () => { frame ||= requestAnimationFrame(tick); };

        // Move to a view: [target, distance, turn, tilt, [[label, point]]]. `on` = materials lit amber.
        // keep: hold the angle the learner turned to. tween(e, s): the model's own movement, e runs 0 to 1.
        function go([t, d, yaw, tilt, marks], on, { ms = 1500, keep = false, tween, done } = {}) {
            if (keep && view) ({ yaw, tilt } = moving ? moving.to : cur);
            else view = { yaw, tilt };
            for (const n in mats) {
                const hot = on.includes(n);
                goal[n] = { color: hot ? new T.Color(AMBER) : mats[n].base.clone(), glow: hot ? .1 : 0 };
            }
            labels.classList.remove('is-on');
            labels.replaceChildren(...(tags = marks.map(([name, at]) => { const el = document.createElement('span'); el.textContent = name; return [el, at]; })).map(x => x[0]));
            const col = {};
            for (const n in mats) col[n] = [mats[n].color.clone(), mats[n].emissiveIntensity];
            moving = { t0: performance.now(), ms: calm() ? 1 : ms, from: { ...cur, t: cur.t.clone() }, to: { t, d, yaw, tilt }, col, tween, done };
            redraw();
        }

        // drag or arrow keys turn the model; up-and-down swipes still scroll the page
        const turn = (dx, dy) => {
            if (moving || !view) return;
            cur.yaw = Math.max(view.yaw - 1.4, Math.min(view.yaw + 1.4, cur.yaw - dx));
            cur.tilt = Math.max(.25, Math.min(1.5, cur.tilt + dy));
            redraw();
        };
        let drag = null, picked = null;
        canvas.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY }; canvas.setPointerCapture(e.pointerId); });
        canvas.addEventListener('pointermove', e => { if (!drag) return; turn((e.clientX - drag.x) * .006, (e.clientY - drag.y) * .005); drag.x = e.clientX; drag.y = e.clientY; });
        canvas.addEventListener('pointercancel', () => { drag = null; });
        canvas.addEventListener('pointerup', e => {
            const click = drag && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 5;
            drag = null;
            if (!click || moving || !picked) return;
            const r = canvas.getBoundingClientRect(), ray = new T.Raycaster();
            ray.setFromCamera(new T.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam);
            const hit = ray.intersectObject(picked.mesh)[0];
            if (hit) picked.fn(hit.instanceId);
        });
        const onKey = e => {
            const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key];
            if (k) { e.preventDefault(); turn(...k); }
        };
        stage.addEventListener('keydown', onKey);

        const ro = new ResizeObserver(() => {
            const w = stage.clientWidth, h = stage.clientHeight;
            if (!w || !h) return;
            renderer.setSize(w, h, false);
            cam.aspect = w / h; cam.updateProjectionMatrix();
            redraw();
        });
        ro.observe(stage);

        return {
            T, V, AMBER, scene, box, mat, mats, add, put, many, go,
            onPick(mesh, fn) { picked = { mesh, fn }; }, // fn gets the clicked instance's number
            destroy() {
                cancelAnimationFrame(frame); moving = null; ro.disconnect();
                scene.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
                scene.environment.dispose(); renderer.dispose(); renderer.forceContextLoss();
            },
        };
    }

    // ---------- the widget ----------
    const specs = {};
    let live = []; // widgets on the page or in the side panel
    const statsHtml = stats => `<dl>${stats.map(([v, k]) => `<div><dd>${esc(v)}</dd><dt>${esc(k)}</dt></div>`).join('')}</dl>`;

    function mount(el) {
        const spec = specs[el.dataset.scene3d];
        if (!spec) return console.warn('No 3D model named', el.dataset.scene3d);
        el.className = spec.tall ? 'c3 c3-tall' : 'c3';
        el.innerHTML = `
            <div class="c3-top"><span class="c3-tag">Look inside</span><b>${esc(spec.title)}</b></div>
            <div class="c3-stage" tabindex="0" role="img" aria-label="${esc(spec.label)} The text below describes each view. Arrow keys turn it.">
                <img src="assets/chip3d/${spec.img}" alt="" loading="lazy"><p class="c3-hint">Drag to turn</p></div>
            <div class="c3-tabs" role="group" aria-label="Views">${spec.steps.map((s, i) => `<button type="button" data-i="${i}"><i>${i + 1}</i>${esc(s.tab)}</button>`).join('')}</div>
            <div class="c3-body" aria-live="polite"></div>`;
        const stage = el.querySelector('.c3-stage'), body = el.querySelector('.c3-body'), tabs = [...el.querySelectorAll('.c3-tabs button')];
        // w is what a model's steps see: `model` is null until (and unless) the 3D loads
        const w = { el, body, model: null, state: spec.state?.(), timer: 0, show };
        let step = 0, dead = false, stop = null;

        // A step is { tab, title, text, stats } or brings its own html(state) and mount(w), which must then call the model itself
        function show(i) {
            step = i;
            clearTimeout(w.timer);
            const s = spec.steps[i];
            tabs.forEach((b, k) => { b.classList.toggle('is-on', k === i); b.setAttribute('aria-pressed', k === i); });
            body.innerHTML = `<h4>${esc(s.title)}</h4>` + (s.html ? s.html(w.state) : `<p>${esc(s.text)}</p>${statsHtml(s.stats)}`);
            if (s.mount) s.mount(w); else w.model?.step(i);
        }
        tabs.forEach(b => b.addEventListener('click', () => show(+b.dataset.i)));
        show(Math.min(+el.dataset.step || 0, spec.steps.length - 1));

        const near = new IntersectionObserver(async ([en]) => {
            if (!en.isIntersecting) return;
            near.disconnect();
            try {
                const k = await openStage(stage);
                if (dead) return k.destroy();
                stop = k.destroy;
                w.model = spec.build(k, w);
                el.classList.add('is-3d');
                show(step);
            } catch (e) {
                console.warn('3D unavailable, keeping the still picture:', e);
                stage.querySelector('canvas')?.remove();
                el.classList.add('is-still');
            }
        }, { rootMargin: '300px' });
        near.observe(stage);
        live.push({ el, destroy() { dead = true; clearTimeout(w.timer); near.disconnect(); stop?.(); } });
    }

    window.Scene3D = {
        esc, calm, statsHtml,
        register(name, spec) { specs[name] = spec; },
        names: () => Object.keys(specs),
        // Mounts every model in root, and frees the ones whose page or panel is gone
        mountAll(root) {
            live = live.filter(w => (w.el.isConnected && !root.contains(w.el)) || w.destroy());
            root.querySelectorAll('[data-scene3d]').forEach(mount);
        },
    };
})();
