// "The KV cache is a block": tokens x layers x KV heads, placed with <div data-scene3d="kv-cache"></div>.
// Every number on screen comes from `calc` below, and check-animations.js tests it against the lessons.
(function () {
    // ---------- the sums ----------
    const BRICK = 128 * 2 * 2;           // one token, one layer, one KV head: 128 numbers x (key + value) x 2 bytes (BF16)
    const LAYERS = 32, GROUP = 128;      // both models have 32 layers; past the first tab, one slice is 128 tokens
    const FULL = 4096, WINDOW = 1024;    // the example chat, and Character.AI's local window
    const HEADS = { llama3: 8, llama2: 32 };
    const calc = {
        perToken: heads => BRICK * LAYERS * heads,
        chat: (tokens, heads) => BRICK * LAYERS * heads * tokens,
        // memory left on a 24 GB A10G at 90% use, after the weights and 1.5 GB of activations and CUDA (Phase 2, LLM Serving Optimization)
        users: weightsGb => Math.floor((24 * .9 - weightsGb - 1.5) * 1e9 / calc.perToken(8) / 2048),
        // Character.AI's three cuts, as the shape that is left of a 4,096-token Llama 3 block
        shape: ({ heads, window, share }) => ({ layers: share ? LAYERS / 2 : LAYERS, heads: heads ? 1 : 8, local: window ? WINDOW : FULL }),
        left(cuts) { // bytes; with the window on, only 1 layer in 6 still keeps the whole chat
            const s = calc.shape(cuts);
            let tokens = 0;
            for (let l = 0; l < s.layers; l++) tokens += l % 6 ? s.local : FULL;
            return BRICK * s.heads * tokens;
        },
    };
    const size = b => b < 1e8 ? `${Math.round(b / 1e6)} MB` : b < 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e9).toFixed(1)} GB`;
    const n = x => x.toLocaleString('en-US');

    // ---------- the tabs ----------
    const { statsHtml } = globalThis.Scene3D || {};
    const seg = (key, opts, val) => `<div class="c3-seg" role="group">${opts.map(([v, t]) => `<button type="button" data-${key}="${v}" aria-pressed="${v === val}">${t}</button>`).join('')}</div>`;
    const CUTS = [['heads', 'Share one KV head', 'cuts the depth'], ['window', 'Look back 1,024 tokens', 'cuts the length'], ['share', 'Share between layers', 'cuts the height']];

    // A step with controls: redraw the numbers in place, so the button or slider keeps the keyboard focus
    const live = (i, stats, bind) => w => {
        const out = w.body.querySelector('.c3-out');
        const update = keep => { out.innerHTML = statsHtml(stats(w.state)); w.model?.step(i, keep); };
        bind(w, () => update(true));
        update(false);
    };
    const buttons = (key, set) => (w, update) => w.body.querySelectorAll(`[data-${key}]`).forEach(b => b.addEventListener('click', () => {
        set(w.state, b.dataset[key]);
        w.body.querySelectorAll(`[data-${key}]`).forEach(x => x.setAttribute('aria-pressed', x === b));
        update();
    }));

    const STEPS = [
        { tab: 'One token', title: 'Every token leaves notes behind',
          text: 'To avoid rereading the whole chat for each new word, the model keeps a key and a value for every token. It keeps them in all 32 layers, and in every KV head of each layer. Each brick here is one layer and one head.',
          stats: [['512 bytes', 'one brick'], [`32 × 8 = ${32 * 8}`, 'bricks per token (Llama 3 8B)'], ['128 KB', 'per token']] },
        { tab: 'One chat', title: 'Each new token adds a slice',
          html: s => `<p>Drag the slider to make the chat longer. The block only grows in length, because the number of layers and heads is fixed by the model. One slice is now 128 tokens.</p>
              <label class="c3-range"><span>Tokens in the chat</span><input type="range" min="128" max="${FULL}" step="128" value="${s.tokens}"><output>${n(s.tokens)}</output></label><div class="c3-out"></div>`,
          mount: live(1, s => [[size(calc.chat(s.tokens, 8)), 'KV cache for this chat'], [`${n(s.tokens)} × 128 KB`, 'tokens × size of one token']],
              (w, update) => w.body.querySelector('input').addEventListener('input', e => { w.state.tokens = +e.target.value; w.body.querySelector('output').textContent = n(w.state.tokens); update(); })) },
        { tab: 'Fewer heads', title: 'Same chat, a quarter of the memory',
          html: s => `<p>Both models have 32 layers and this chat has 4,096 tokens. Llama 2 7B keeps 32 KV heads. Llama 3 8B lets four query heads share one KV head, so it keeps 8. This is grouped-query attention (GQA). The outline is the Llama 2 size.</p>
              ${seg('llm', [['llama2', 'Llama 2 7B'], ['llama3', 'Llama 3 8B']], s.llm)}<div class="c3-out"></div>`,
          mount: live(2, s => [[size(calc.chat(FULL, HEADS[s.llm])), 'KV cache for this chat'], [String(HEADS[s.llm]), 'KV heads per layer']], buttons('llm', (s, v) => { s.llm = v; })) },
        { tab: 'Many users', title: 'The cache decides how many people you can serve',
          html: s => `<p>This is the usable memory of a 24 GB GPU, drawn to scale. The weights go in first. Each lit block is one 2,048-token chat, and when there is no room left, new users wait. Shrink the weights to 4-bit to make room.</p>
              ${seg('w', [['16', '16-bit weights'], ['4.5', '4-bit weights']], s.w)}<div class="c3-out"></div>`,
          mount: live(3, s => [[String(calc.users(+s.w)), 'chats fit at once'], [`${s.w} GB`, 'Llama 3.1 8B weights']], buttons('w', (s, v) => { s.w = v; })) },
        { tab: 'Shrink it', title: 'Three tricks, three different sides',
          html: s => `<p>Character.AI used all three in production. Turn them on one at a time and watch which side gets shorter. The outline is the full 4,096-token block. With the shorter look-back, one layer in six still keeps the whole chat. The sizes are for this example; Character.AI reports more than 20× in total.</p>
              <div class="c3-seg" role="group">${CUTS.map(([k, t, side]) => `<button type="button" data-cut="${k}" aria-pressed="${s.cuts[k]}">${t}<small>${side}</small></button>`).join('')}</div><div class="c3-out"></div>`,
          mount: live(4, s => { const b = calc.left(s.cuts), x = calc.chat(FULL, 8) / b; return [[size(b), 'KV cache for this chat'], [x === 1 ? 'Full size' : `${x < 10 ? +x.toFixed(1) : Math.round(x)}× smaller`, 'than the full block']]; },
              (w, update) => w.body.querySelectorAll('[data-cut]').forEach(b => b.addEventListener('click', () => {
                  const on = w.state.cuts[b.dataset.cut] = !w.state.cuts[b.dataset.cut];
                  b.setAttribute('aria-pressed', on); update();
              }))) },
    ];

    // ---------- the scene ----------
    function build(k, w) {
        const { T, V, scene, mat, mats, add, put, many } = k;
        const U = .25, H = LAYERS * U;   // brick size, block height

        // the block: only bricks on its surface are drawn, the rest can't be seen
        const MAX = 9000;
        const bricks = many(scene, mat('kv', 0x7f8aa0, .5, .15), Array(MAX).fill([0, 0, 0, 0, 0, 0]));
        const fresh = many(scene, mat('fresh', 0x7f8aa0, .5, .15), Array(LAYERS * 32).fill([0, 0, 0, 0, 0, 0])); // the part a step is about
        bricks.frustumCulled = fresh.frustumCulled = false;
        const outline = new T.LineSegments(new T.EdgesGeometry(k.box), new T.LineBasicMaterial({ color: k.AMBER }));
        scene.add(outline);
        const frame = (x, z, wd, h, d) => { outline.position.set(x, h / 2, z); outline.scale.set(wd, h, d); };

        // s: tokens (in slices), local (slices kept by most layers), layers, heads. box: the full size it sits in.
        let shape = { tokens: 1, local: 1, layers: LAYERS, heads: 8 }, drawn = '';
        function drawBlock(s, box, lit) {
            const [t, loc, L, h] = [s.tokens, s.local, s.layers, s.heads].map(x => Math.max(1, Math.round(x)));
            const key = [t, loc, L, h, box, lit].join();
            if (key === drawn) return;
            drawn = key;
            const from = l => l % 6 ? Math.max(0, t - loc) : 0; // layers that look back less keep only the newest slices
            const has = (x, l, z) => x < t && l >= 0 && l < L && z >= 0 && z < h && x >= from(l);
            let a = 0, b = 0;
            for (let l = 0; l < L; l++) for (let x = from(l); x < t; x++) for (let z = 0; z < h; z++) {
                if (has(x - 1, l, z) && has(x + 1, l, z) && has(x, l - 1, z) && has(x, l + 1, z) && has(x, l, z - 1) && has(x, l, z + 1)) continue;
                const hot = lit === 'brick' ? l === 20 && z === 0 : lit === 'newest' && x === t - 1;
                const at = [(x + .5 - box[0] / 2) * U, l * U, (box[1] / 2 - z - .5) * U, U * .86, U * .86, U * .86];
                if (hot) put(fresh, b++, at); else put(bricks, a++, at);
            }
            bricks.count = a; fresh.count = b;
            bricks.instanceMatrix.needsUpdate = fresh.instanceMatrix.needsUpdate = true;
        }

        // the GPU's memory, at the same scale as the block: 1 GB of bricks always takes up the same space
        const GB = 1e9 / BRICK / GROUP * U ** 3, DEEP = 20, wide = gb => gb * GB / (H * DEEP); // 1 slice = 128 tokens
        const TOTAL = wide(24 * .9), LEFT = -TOTAL / 2, chat = 2048 / GROUP * U, gpu = new T.Group();
        add(gpu, mat('tray', 0x23262d, .8, .1), 0, -.35, 0, TOTAL + 1, .3, DEEP + 1);
        const weights = add(gpu, mat('weights', 0x59667a, .6, .2), 0, 0, 0, 1, H - .1, DEEP - .1);
        const other = add(gpu, mat('other', 0x3a404c, .6, .2), 0, 0, 0, wide(1.5) - .1, H - .1, DEEP - .1);
        const chats = many(gpu, mat('chats', 0x7f8aa0, .5, .15), Array(60).fill([0, 0, 0, 0, 0, 0]));
        chats.frustumCulled = false;
        scene.add(gpu);
        let mem = { w: 16, users: 0 };
        function drawGpu({ w: gb, users }) {
            const a = wide(gb), start = LEFT + a + wide(1.5), row = 10; // 10 chats side by side, then the next row
            weights.scale.x = a - .1; weights.position.x = LEFT + a / 2;
            other.position.x = LEFT + a + wide(1.5) / 2;
            chats.count = Math.round(users);
            for (let i = 0; i < chats.count; i++) put(chats, i, [start + (Math.floor(i / row) + .5) * chat, 0, DEEP / 2 - (i % row + .5) * 2, chat - .2, H - .1, 1.8]);
            chats.instanceMatrix.needsUpdate = true;
        }

        const mix = (a, b, e) => Object.fromEntries(Object.keys(b).map(x => [x, a[x] + (b[x] - a[x]) * e]));
        const slices = FULL / GROUP;
        function block(to, box, lit, view, keep, ms) {
            const a = { ...shape };
            k.go(view, ['fresh'], { keep, ms, tween(e) { shape = mix(a, to, e); drawBlock(shape, box, lit); } });
        }
        const back = box => box[1] / 2 * U; // half the depth
        return {
            step(i, keep) {
                const s = w.state;
                bricks.visible = fresh.visible = i !== 3;
                gpu.visible = i === 3;
                outline.visible = i >= 2;
                if (i === 0) {
                    shape = { tokens: 1, local: 1, layers: LAYERS, heads: 8 };
                    block(shape, [1, 8], 'brick', [V(0, 4, 0), 19, .95, .3, [['32 layers', V(0, 8.3, 0)], ['One brick', V(0, 5.4, back([1, 8]))], ['8 KV heads', V(0, -.9, 0)]]]);
                } else if (i === 1) {
                    const t = s.tokens / GROUP, box = [slices, 8], end = (t - slices / 2) * U;
                    block({ tokens: t, local: t, layers: LAYERS, heads: 8 }, box, 'newest', [V(0, 4, 0), 24, .55, .38,
                        [['First token', V(-4, -.9, 1)], ...(t > 8 ? [['Newest tokens', V(end, 8.4, 0)]] : [])]], keep, keep ? 350 : 1500);
                } else if (i === 2) {
                    const h = HEADS[s.llm], box = [slices, 32];
                    frame(0, 0, 8, H, 8);
                    block({ tokens: slices, local: slices, layers: LAYERS, heads: h }, box, '', [V(0, 4, 0), 29, .75, .42,
                        [['4,096 tokens', V(0, -.9, 4)], [`${h} KV heads`, V(4, 8.4, 4 - h * U / 2)]]], keep, 1200);
                } else if (i === 3) {
                    const users = calc.users(+s.w), a = mem.users ? { ...mem } : { w: +s.w, users: 0 }, to = { w: +s.w, users };
                    const kv = LEFT + wide(+s.w + 1.5);
                    frame(0, 0, TOTAL, H, DEEP);
                    k.go([V(0, 2, 0), 68, -.45, .72, [['Weights', V(LEFT + wide(+s.w) / 2, H + .4, 0)], [`${users} chats`, V((kv + TOTAL / 2) / 2, H + .4, 0)]]], ['chats'],
                        { keep, tween(e) { mem = mix(a, to, e); drawGpu(mem); } });
                } else {
                    const c = calc.shape(s.cuts), box = [slices, 8];
                    frame(0, 0, 8, H, 2);
                    block({ tokens: slices, local: c.local / GROUP, layers: c.layers, heads: c.heads }, box, '', [V(0, 4, 0), 24, .55, .38,
                        [['Length: tokens', V(0, -.9, 1)], ['Height: layers', V(-4, 8.4, 1)], ['Depth: KV heads', V(4, 8.4, 0)]]], keep, 1200);
                }
            },
        };
    }

    globalThis.Scene3D?.register('kv-cache', {
        title: 'The KV cache, as a block you can measure', label: '3D model of an LLM KV cache.', img: 'kv-cache.jpg', steps: STEPS, build, tall: true,
        state: () => ({ tokens: 2048, llm: 'llama2', w: '16', cuts: { heads: false, window: false, share: false } }),
    });
    if (typeof module !== 'undefined') module.exports = calc;
})();
