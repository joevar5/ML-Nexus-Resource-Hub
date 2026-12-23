// "Inside an H100": a 3D GPU you can turn and zoom into, placed with <div data-scene3d="h100"></div>.
// This file is only the chip; the stage, camera, tabs and still-picture fallback live in scene3d.js.
(function () {
    const { esc, calm } = Scene3D;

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
        { tab: 'Data trip', title: 'Follow one number to a lane', html: hopsHtml, mount: runHops },
    ];

    // ---------- the scene ----------
    function build(k, w) {
        const { T, V, scene, mat, mats, add, put, many } = k;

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
        const inSm = (x, y, z) => V(home.x + x * K, .3 + y * K, home.z + z * K);
        const openSm = open => { // swap the plain tile for the detailed one
            const set = (i, on) => put(smMesh, i, on ? tile(lit[i]) : [0, 0, 0, 0, 0, 0]);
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

        k.onPick(smMesh, i => { if (hidden < 0) { home = lit[i]; w.show(2); } });
        return {
            step(i) { openSm(i >= 2); dot.visible = false; k.go(views[['pkg', 'chip', 'sm', 'block'][i]](), STEPS[i].on); },
            hop(i, done) {
                openSm(true);
                const to = hopAt[i](), size = dotSize[i], from = dot.visible ? dot.position.clone() : to, was = dot.visible ? dot.scale.x : size;
                dot.visible = true;
                k.go(hopView[i](), HOPS[i].on, { ms: i ? 1700 : 1400, done, tween(e, s) { dot.position.lerpVectors(from, to, s); dot.scale.setScalar(was * (size / was) ** e); } });
            },
        };
    }

    // ---------- the "Data trip" tab: five hops that play by themselves ----------
    function hopsHtml() {
        return `<p class="c3-now"></p><div class="c3-hops">${HOPS.map((h, i) => `<button type="button" data-hop="${i}"><span>${esc(h.name)}</span><i style="--w:${h.bar / 6}%"></i><b>${esc(h.cycles)}</b></button>`).join('')}</div>
            <p class="c3-note">Wait in clock cycles. Approximate; it varies by GPU generation.</p>`;
    }
    function runHops(w) {
        const rows = [...w.body.querySelectorAll('.c3-hops button')];
        const showHop = i => {
            clearTimeout(w.timer);
            rows.forEach((b, n) => { b.classList.toggle('is-on', n === i); b.setAttribute('aria-pressed', n === i); });
            w.body.querySelector('.c3-now').textContent = HOPS[i].text;
            w.model?.hop(i, () => { if (!calm() && i < HOPS.length - 1) w.timer = setTimeout(showHop, 1900, i + 1); });
        };
        rows.forEach((b, i) => b.addEventListener('click', () => showHop(i)));
        showHop(0);
    }

    Scene3D.register('h100', { title: 'NVIDIA H100, from the package to one lane', label: '3D model of an H100 GPU.', img: 'h100.jpg', steps: STEPS, build });
    console.assert(SMS.length === 144 && SM_ON === 132, 'h100: an H100 has 132 of 144 SMs on');
})();
