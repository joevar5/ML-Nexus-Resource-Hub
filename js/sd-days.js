// System Design calendar (#system-design) and day pages (#system-design/19-url-shortener).
// Data: animations/system-design/days.json (49 days, 7 weeks of 7) + one <id>.day.json per written day, which links a
// Watch it scenes file (Learn) and a Design it game (Build). Progress: localStorage['sd-days'], keyed by day id.
// Day text can link another day with [[id]]; it renders as "Day NN · Title", so renumbering never breaks it.
// Note: the Tailwind CDN rescans the page on DOM changes, so this re-renders only on clicks, never per frame.
(function () {
    const QUESTIONS = 5, WEEK = 7, BOSS_WIN = 5; // weekly boss: 7 questions (one per day), 5 right beats it
    // Pure helpers, checked by scripts/check-animations.js.
    const logic = {
        // Stars for a day = first-try answers that were right (answers lock once picked).
        stars: (quiz, a = {}) => quiz.reduce((n, q, i) => n + (a[i] === q.answer ? 1 : 0), 0),
        answered: (quiz, a = {}) => quiz.every((_, i) => a[i] != null),
        // A day is done when every question is answered and, unless quiz-only, the build was won.
        done: (day, p = {}) => !!(p.quizDone && (day.quizOnly || p.built)),
        // Streak over 'YYYY-MM-DD' activity dates: days in a row ending today, or yesterday (it isn't lost until a whole day passes).
        streak: (dates, today) => {
            const set = new Set(dates), back = (d, k) => { const t = new Date(d + 'T12:00:00Z'); t.setUTCDate(t.getUTCDate() - k); return t.toISOString().slice(0, 10); };
            let start = set.has(today) ? 0 : set.has(back(today, 1)) ? 1 : -1, n = 0;
            if (start >= 0) while (set.has(back(today, start + n))) n++;
            let best = 0, run = 0, prev = null;
            for (const d of [...set].sort()) { run = prev && back(d, 1) === prev ? run + 1 : 1; best = Math.max(best, run); prev = d; }
            return { now: n, best };
        },
        // Warm-up question from an earlier day: a question you got wrong first, else one picked by the seed (stable for a day).
        // Display order of a question's choices: a fixed shuffle seeded by the question text, so the right answer
        // isn't always in the same slot (the files put most answers second) and stays put between visits.
        order: q => {
            const o = q.choices.map((_, i) => i);
            let h = [...q.q].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
            const rnd = () => { h = (h + 0x6D2B79F5) | 0; let t = Math.imul(h ^ (h >>> 15), 1 | h); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; // mulberry32
            for (let i = o.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; }
            return o;
        },
        warmPick: (quiz, a = {}, seed = 0) => {
            const wrong = quiz.map((q, i) => i).filter(i => a[i] != null && a[i] !== quiz[i].answer);
            const pool = wrong.length ? wrong : quiz.map((_, i) => i);
            return pool[seed % pool.length];
        },
        // Saved progress from older layouts. 28 days (keys are day numbers) → day ids; weekly boss scores follow
        // their week into today's 7-week layout. Layouts: 28 days in 4 weeks, then 40 in 5, now 49 in 7 (_v: 49).
        migrate: (prog, oldIds) => {
            if (prog._v === 49) return prog;
            const from28 = Object.keys(prog).some(k => /^\d+$/.test(k)), out = {};
            for (const [k, v] of Object.entries(prog)) {
                if (!/^\d+$/.test(k)) out[k] = v;
                else if (oldIds[k - 1] && !prog[oldIds[k - 1]]) out[oldIds[k - 1]] = v;
            }
            const map = from28 ? { 1: 1, 2: 4, 3: 6, 4: 7 } : { 1: 1, 2: 2, 3: 4, 4: 5, 5: 7 };
            if (prog._boss) out._boss = Object.fromEntries(Object.entries(prog._boss).filter(([w]) => map[w]).map(([w, v]) => [map[w], v]));
            out._v = 49;
            return out;
        },
    };
    if (typeof module !== 'undefined') { module.exports = logic; return; }

    const ANIM = 'animations/', DIR = ANIM + 'system-design/', KEY = 'sd-days';
    const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const fmt = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
        // unicode superscripts render too small in our fonts: use real <sup> with normal digits
        .replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, m => `<sup>${[...m].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'.indexOf(c)).join('')}</sup>`)
        .replace(/\[\[([a-z0-9-]+)\]\]/g, (m, id) => { const n = num(id); return n ? `<a class="sdd-ref" href="${dayHref(n)}">Day ${pad(n)} · ${esc(index.days[n - 1].title)}</a>` : m; });
    const ico = n => `<span class="material-symbols-outlined" aria-hidden="true">${n}</span>`;
    const pad = n => String(n).padStart(2, '0');
    // the old 28-day order, to carry saved progress over to day ids (logic.migrate)
    const OLD_IDS = 'zero-to-millions back-of-the-envelope interview-framework consistent-hashing key-value-store unique-id-generator url-shortener rate-limiter web-crawler notifications news-feed chat-system search-autocomplete video-streaming file-sync-storage proximity-service nearby-friends maps-navigation message-queue monitoring-alerting ad-click-aggregation hotel-reservation email-service object-storage game-leaderboard payment-system digital-wallet stock-exchange'.split(' ');
    // Basics days renamed on 2026-12-19 so the URL matches the title; carry their progress over
    const RENAMED = { edge: 'proxies-load-balancers-cdns', 'real-time': 'real-time-connections', databases: 'databases-indexes', replication: 'replication-consistency', 'delivery-guarantees': 'retries-idempotency', concurrency: 'concurrency-transactions' };
    const renamed = prog => { for (const [a, b] of Object.entries(RENAMED)) if (prog[a] && !prog[b]) { prog[b] = prog[a]; delete prog[a]; } return prog; };
    const load = () => { try { return renamed(logic.migrate(JSON.parse(localStorage.getItem(KEY)) || {}, OLD_IDS)); } catch (e) { return {}; } };
    const save = v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch (e) { /* private mode: progress isn't kept */ } };
    const today = () => { const t = new Date(); return `${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())}`; };
    const seedOf = s => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
    // Any answer, build or warm-up counts as activity for the streak (prog._log = sorted unique dates).
    const logActivity = prog => { const d = today(), L = prog._log = prog._log || []; if (!L.includes(d)) L.push(d); };
    const whyHead = (ok, text) => `<b>${text}</b>`;
    const keysHint = '<p class="sdd-keys">Press <kbd>A</kbd>–<kbd>D</kbd> to answer, <kbd>Enter</kbd> for next</p>';
    const niceDate = d => d ? new Date(d + 'T12:00:00').toLocaleDateString(undefined, { day: 'numeric', month: 'short' }) : '';

    // Line diagrams for the day cards (viewBox 86×50). .f = filled accent dot, .b = background-filled.
    const ICONS = {
        scale: '<rect x="4" y="18" width="14" height="14" rx="2"/><path d="M18 25h10"/><rect x="28" y="8" width="18" height="10" rx="2"/><rect x="28" y="22" width="18" height="10" rx="2"/><rect x="28" y="36" width="18" height="10" rx="2"/><path d="M46 13h10M46 27h10M46 41h10"/><ellipse cx="68" cy="16" rx="10" ry="4"/><path d="M58 16v18c0 2 4 4 10 4s10-2 10-4V16"/>',
        math: '<rect x="20" y="4" width="46" height="42" rx="3"/><rect x="26" y="10" width="34" height="9" rx="1"/><path d="M28 27h4M38 27h4M48 27h4M28 34h4M38 34h4M48 34h4M28 41h4M38 41h4M48 41h4M58 26v16"/>',
        method: '<rect x="6" y="8" width="16" height="10" rx="2"/><rect x="34" y="8" width="16" height="10" rx="2"/><rect x="62" y="8" width="16" height="10" rx="2"/><path d="M22 13h12M50 13h12M14 18v14h28v10M70 18v14H42"/><circle cx="42" cy="44" r="3"/>',
        ring: '<circle cx="43" cy="25" r="18"/><circle class="b" cx="43" cy="7" r="3"/><circle class="b" cx="59" cy="33" r="3"/><circle class="b" cx="27" cy="33" r="3"/><path d="M65 12l6-4M71 8l-1 5"/><circle cx="54" cy="10" r="1.5"/><circle cx="30" cy="12" r="1.5"/><circle cx="46" cy="43" r="1.5"/>',
        edge: '<rect x="4" y="19" width="12" height="12" rx="2"/><path d="M16 25h10M26 15h14v20H26zM40 25h6M46 11v28M46 11h8M46 25h8M46 39h8"/><rect x="54" y="6" width="22" height="10" rx="2"/><rect x="54" y="20" width="22" height="10" rx="2"/><rect x="54" y="34" width="22" height="10" rx="2"/>',
        lock: '<rect x="6" y="12" width="40" height="26" rx="3"/><path d="M12 20h16M12 26h22M12 32h10"/><rect x="56" y="24" width="22" height="18" rx="2"/><path d="M60 24v-6a7 7 0 0 1 14 0v6"/><circle class="f" cx="67" cy="33" r="2.5"/>',
        wave: '<rect x="6" y="8" width="18" height="34" rx="3"/><rect x="62" y="8" width="18" height="34" rx="3"/><path d="M24 18h38M56 14l6 4-6 4M62 32H24M30 28l-6 4 6 4"/><circle class="f" cx="43" cy="18" r="2.5"/>',
        layers: '<rect x="10" y="4" width="66" height="8" rx="2"/><rect x="16" y="15" width="54" height="8" rx="2"/><rect x="22" y="26" width="42" height="8" rx="2"/><ellipse cx="43" cy="40" rx="14" ry="4"/><path d="M29 40v4c0 2 6 4 14 4s14-2 14-4v-4"/>',
        redis: '<rect x="4" y="18" width="20" height="14" rx="2"/><path d="M24 25h8M32 9v32M32 9h6M32 25h6M32 41h6M38 5h40v8H38zM46 5v8M54 5v8M62 5v8M70 5v8M38 37h12v8H38zM50 39h14v6H50zM64 41h14v4H64z"/><circle cx="44" cy="25" r="3"/><circle cx="54" cy="25" r="3"/><circle cx="64" cy="25" r="3"/>',
        db: '<ellipse cx="20" cy="10" rx="14" ry="5"/><path d="M6 10v28c0 3 6 5 14 5s14-2 14-5V10M6 24c0 3 6 5 14 5s14-2 14-5"/><rect x="54" y="4" width="14" height="8" rx="1"/><rect x="44" y="24" width="12" height="8" rx="1"/><rect x="66" y="24" width="12" height="8" rx="1"/><path d="M61 12l-11 12M61 12l11 12M50 32v8M72 32v8"/><circle cx="50" cy="43" r="2"/><circle cx="72" cy="43" r="2"/>',
        replica: '<ellipse cx="43" cy="8" rx="12" ry="4"/><path d="M31 8v10c0 2 5 4 12 4s12-2 12-4V8M36 24l-14 8M50 24l14 8"/><ellipse cx="20" cy="36" rx="12" ry="4"/><path d="M8 36v8c0 2 5 4 12 4s12-2 12-4v-8"/><ellipse cx="66" cy="36" rx="12" ry="4"/><path d="M54 36v8c0 2 5 4 12 4s12-2 12-4v-8"/><circle class="f" cx="43" cy="14" r="2"/>',
        shard: '<rect x="4" y="8" width="22" height="34" rx="2"/><path d="M4 16h22M4 24h22M4 32h22M30 25h8M38 9v32M38 9h6M38 25h6M38 41h6"/><rect x="46" y="4" width="32" height="10" rx="2"/><rect x="46" y="20" width="32" height="10" rx="2"/><rect x="46" y="36" width="32" height="10" rx="2"/><path d="M52 9h10M52 25h14M52 41h8"/>',
        pipe: '<rect x="4" y="18" width="12" height="14" rx="2"/><path d="M16 25h6M22 16h42v18H22zM30 16v18M38 16v18M46 16v18M54 16v18M64 25h4M68 11v28M68 11h6M68 39h6"/><circle cx="78" cy="11" r="3"/><circle cx="78" cy="39" r="3"/><circle class="f" cx="58" cy="25" r="2"/>',
        retry: '<rect x="4" y="16" width="16" height="18" rx="2"/><rect x="66" y="16" width="16" height="18" rx="2"/><path d="M20 21h6M32 21h6M46 21h20M60 17l6 4-6 4M66 30H20M26 26l-6 4 6 4M27 8l4 4M31 8l-4 4M33 8l4 4M37 8l-4 4"/><circle class="f" cx="56" cy="10" r="2.5"/>',
        tx: '<rect x="4" y="8" width="26" height="34" rx="2"/><path d="M4 16h26M10 24h14M10 32h10"/><rect x="56" y="8" width="26" height="34" rx="2"/><path d="M56 16h26M62 24h14M62 32h10"/><rect x="36" y="24" width="14" height="12" rx="2"/><path d="M39 24v-4a4 4 0 0 1 8 0v4M30 30h6M50 30h6"/>',
        beat: '<circle cx="43" cy="10" r="6"/><circle cx="18" cy="40" r="6"/><circle cx="68" cy="40" r="6"/><path d="M39 15L22 35M47 15l17 20M24 40h38" stroke-dasharray="3 3"/><path d="M4 26h6l3-6 4 12 3-6h6"/><circle class="f" cx="43" cy="10" r="2.5"/>',
        net: '<rect x="4" y="18" width="14" height="14" rx="2"/><path d="M18 25h50M60 19l8 6-8 6"/><rect x="68" y="18" width="14" height="14" rx="2"/><path d="M26 15h8M38 15h8M50 15h8M26 35h4M34 35h4M42 35h4M50 35h4" stroke-dasharray="2 2"/><circle class="f" cx="43" cy="25" r="2.5"/>',
        mono: '<rect x="4" y="8" width="30" height="34" rx="3"/><path d="M4 19h30M4 30h30M38 25h10M44 21l4 4-4 4"/><rect x="52" y="6" width="14" height="10" rx="2"/><rect x="70" y="6" width="12" height="10" rx="2"/><rect x="52" y="20" width="12" height="10" rx="2"/><rect x="68" y="20" width="14" height="10" rx="2"/><rect x="58" y="34" width="18" height="10" rx="2"/>',
        photo: '<rect x="6" y="8" width="34" height="30" rx="3"/><circle cx="17" cy="18" r="3"/><path d="M6 32l10-9 8 7 6-5 10 8M44 23h8"/><rect x="56" y="6" width="12" height="10" rx="1"/><rect x="56" y="20" width="18" height="14" rx="1"/><rect x="56" y="38" width="24" height="8" rx="1"/>',
        doc: '<rect x="20" y="4" width="40" height="42" rx="3"/><path d="M27 14h26M27 21h20M27 28h24M27 35h14"/><path class="b" d="M47 19v6M51 33v6"/><circle class="f" cx="47" cy="18" r="2"/><circle cx="51" cy="32" r="2"/><path d="M8 16h8M8 28h8M64 22h10M64 34h10"/>',
        ride: '<rect x="10" y="4" width="66" height="42" rx="2" stroke-dasharray="2 3"/><path d="M18 36c10-2 14-18 26-18s14 10 24 6"/><circle class="f" cx="18" cy="36" r="3"/><path class="b" d="M68 24c-4-5-6-8-6-11a6 6 0 0 1 12 0c0 3-2 6-6 11z"/><rect x="38" y="30" width="12" height="7" rx="2"/><circle cx="41" cy="38" r="1.5"/><circle cx="47" cy="38" r="1.5"/>',
        topk: '<path d="M4 42h78"/><rect x="10" y="10" width="10" height="32"/><rect x="24" y="18" width="10" height="24"/><rect x="38" y="24" width="10" height="18"/><rect x="52" y="32" width="10" height="10" stroke-dasharray="2 2"/><rect x="66" y="36" width="10" height="6" stroke-dasharray="2 2"/><path d="M8 6h28"/><circle class="f" cx="15" cy="6" r="2"/>',
        cron: '<circle cx="22" cy="25" r="16"/><path d="M22 15v10l7 5"/><path d="M42 25h8"/><rect x="52" y="8" width="28" height="9" rx="2"/><rect x="52" y="21" width="28" height="9" rx="2"/><rect x="52" y="34" width="28" height="9" rx="2"/><circle class="f" cx="57" cy="25" r="2"/>',
        ticket: '<path d="M8 12h50v8a5 5 0 0 0 0 10v8H8v-8a5 5 0 0 0 0-10z"/><path d="M40 12v26" stroke-dasharray="2 2"/><path d="M14 20h18M14 27h12"/><rect x="62" y="10" width="7" height="7" rx="1"/><rect x="72" y="10" width="7" height="7" rx="1"/><rect class="f soft" x="62" y="20" width="7" height="7" rx="1"/><rect x="72" y="20" width="7" height="7" rx="1"/><rect x="62" y="30" width="7" height="7" rx="1"/><rect x="72" y="30" width="7" height="7" rx="1"/>',
        llm: '<rect x="6" y="12" width="28" height="26" rx="3"/><path d="M12 6v6M20 6v6M28 6v6M12 38v6M20 38v6M28 38v6M12 20h16M12 26h16M12 32h10"/><path d="M38 25h6"/><rect x="48" y="10" width="32" height="30" rx="3"/><path d="M54 18h18M54 25h12M54 32h6" stroke-dasharray="3 2"/><circle class="f" cx="64" cy="32" r="2"/>',
        kv: '<rect x="6" y="10" width="30" height="30" rx="2"/><path d="M6 20h30M6 30h30M18 10v30M40 25h10"/><ellipse cx="66" cy="12" rx="10" ry="4"/><path d="M56 12v8c0 2 4 4 10 4s10-2 10-4v-8"/><ellipse cx="66" cy="34" rx="10" ry="4"/><path d="M56 34v8c0 2 4 4 10 4s10-2 10-4v-8"/>',
        ids: '<rect x="4" y="18" width="78" height="14" rx="2"/><path d="M14 18v14M44 18v14M54 18v14M64 18v14"/><path d="M18 25h22M68 25h10" stroke-dasharray="2 2"/><path d="M24 40h8M48 40h4M68 40h6"/>',
        url: '<rect x="4" y="18" width="26" height="14" rx="2"/><path d="M9 25h16M30 25h8"/><circle cx="45" cy="25" r="7"/><path d="M42 25h6M52 25h8"/><rect x="60" y="18" width="20" height="14" rx="2"/>',
        bucket: '<path d="M24 14v26h34V14"/><circle cx="34" cy="34" r="2"/><circle cx="41" cy="34" r="2"/><circle cx="48" cy="34" r="2"/><circle cx="37" cy="28" r="2"/><path d="M41 2v8M41 8l-2-2M41 8l2-2M62 30l8 8M70 30l-8 8"/>',
        crawl: '<rect x="4" y="20" width="10" height="10" rx="1"/><path d="M14 25h6l6-12h8M20 25h14M20 25l6 12h8"/><rect x="34" y="9" width="10" height="8" rx="1"/><rect x="34" y="21" width="10" height="8" rx="1"/><rect x="34" y="33" width="10" height="8" rx="1"/><path d="M44 13h8M44 25h8M44 37h8"/><g stroke-dasharray="2 2"><rect x="52" y="6" width="10" height="6" rx="1"/><rect x="52" y="15" width="10" height="6" rx="1"/><rect x="52" y="28" width="10" height="6" rx="1"/><rect x="52" y="38" width="10" height="6" rx="1"/></g>',
        bell: '<rect x="4" y="20" width="8" height="10" rx="1"/><rect x="14" y="20" width="8" height="10" rx="1"/><rect x="24" y="20" width="8" height="10" rx="1"/><path d="M32 25h12M50 36V24a10 10 0 0 1 20 0v12l3 4H47zM57 44h6"/><circle class="f" cx="72" cy="12" r="3"/>',
        feed: '<circle cx="12" cy="25" r="6"/><path d="M18 25h12M30 10v30M30 10h10M30 25h10M30 40h10"/><rect x="40" y="5" width="36" height="10" rx="2"/><rect x="40" y="20" width="36" height="10" rx="2"/><rect x="40" y="35" width="36" height="10" rx="2"/><path d="M46 10h16M46 25h20M46 40h12"/>',
        chat: '<rect x="8" y="8" width="20" height="34" rx="3"/><rect x="58" y="8" width="20" height="34" rx="3"/><path d="M12 16h12M12 22h8M62 28h12M62 34h8M30 20h26M52 16l4 4-4 4M56 30H30M34 26l-4 4 4 4"/>',
        trie: '<rect x="6" y="6" width="74" height="12" rx="6"/><circle cx="14" cy="12" r="3"/><path d="M20 12h14"/><rect x="6" y="22" width="74" height="24" rx="2"/><path d="M12 29h40M12 35h30M12 41h36"/>',
        video: '<rect x="6" y="6" width="44" height="30" rx="3"/><path d="M24 14v14l12-7zM16 42h24M58 40h6V28h6V16h6M60 8h8"/>',
        sync: '<path d="M6 12h12l4 4h14v26H6zM50 12h12l4 4h14v26H50zM38 22c3-6 9-6 12 0M50 30c-3 6-9 6-12 0M48 18l2 4-4 1M40 34l-2-4 4-1"/>',
        pin: '<rect x="10" y="4" width="66" height="42"/><path d="M32 4v42M54 4v42M10 18h66M10 32h66" stroke-dasharray="2 3"/><path class="b" d="M43 30c-5-6-8-9-8-13a8 8 0 0 1 16 0c0 4-3 7-8 13z"/><circle cx="43" cy="17" r="2.5"/><circle cx="20" cy="40" r="1.5"/><circle cx="66" cy="10" r="1.5"/><circle cx="64" cy="40" r="1.5"/>',
        friends: '<circle cx="43" cy="25" r="20" stroke-dasharray="3 3"/><path d="M43 25L28 14M43 25l17-7M43 25l9 15"/><circle class="f" cx="43" cy="25" r="4"/><circle class="b" cx="28" cy="14" r="3"/><circle class="b" cx="60" cy="18" r="3"/><circle class="b" cx="52" cy="40" r="3"/><circle cx="76" cy="40" r="3"/>',
        map: '<path d="M6 10l20-6 22 6 20-6v36l-20 6-22-6-20 6zM26 4v36M48 10v36"/><path d="M12 34c8-2 6-14 16-14s8 12 18 10 10-14 18-16" stroke-dasharray="3 2"/>',
        queue: '<rect x="4" y="16" width="12" height="18" rx="2"/><path d="M16 25h6"/><rect x="22" y="14" width="40" height="22" rx="2"/><path d="M30 14v22M38 14v22M46 14v22M54 14v22M62 25h6"/><rect x="68" y="8" width="12" height="10" rx="2"/><rect x="68" y="32" width="12" height="10" rx="2"/>',
        chart: '<rect x="6" y="6" width="74" height="38" rx="3"/><path d="M12 34l10-8 8 4 10-14 10 6 8-10 10 12"/><path d="M12 14h68" stroke-dasharray="3 3"/><circle class="f" cx="58" cy="12" r="2.5"/>',
        agg: '<path d="M6 10h10M6 18h10M6 26h10M6 34h10M6 42h10M16 10l14 14M16 18l14 6M16 26h14M16 34l14-10M16 42l14-18M46 24h8M58 32h4v-8h4v12h4v-18h4v14"/><rect x="30" y="18" width="16" height="12" rx="2"/><rect x="54" y="8" width="26" height="32" rx="2"/>',
        hotel: '<rect x="8" y="8" width="70" height="34" rx="2"/><path d="M8 16h70M20 16v26M32 16v26M44 16v26M56 16v26M68 16v26M8 25h70M8 34h70"/><rect class="f soft" x="33" y="17" width="22" height="7"/>',
        mail: '<rect x="8" y="10" width="44" height="30" rx="2"/><path d="M8 12l22 16 22-16M58 18h20M58 25h20M58 32h14"/>',
        obj: '<path d="M14 14l14-8 14 8-14 8zM14 14v16l14 8V22M42 14v16l-14 8M48 26h6M56 16h8M56 24h8M66 20h8M66 30h8"/><rect x="56" y="8" width="8" height="34" rx="1"/><rect x="66" y="8" width="8" height="34" rx="1"/>',
        rank: '<rect x="32" y="14" width="18" height="30"/><rect x="14" y="24" width="18" height="20"/><rect x="50" y="30" width="18" height="14"/><path d="M41 4l2 4 4 .5-3 3 .8 4-3.8-2-3.8 2 .8-4-3-3 4-.5zM4 44h76"/>',
        pay: '<rect x="6" y="10" width="42" height="28" rx="3"/><path d="M6 18h42M12 30h10M59 24l4 4 7-8"/><circle cx="64" cy="24" r="11"/>',
        wallet: '<rect x="8" y="10" width="50" height="32" rx="4"/><path d="M58 20H46a6 6 0 0 0 0 12h12M64 16h12M64 26h12M64 36h12M72 12l4 4-4 4"/><circle cx="48" cy="26" r="1.5"/>',
        book: '<path d="M43 4v42"/><rect x="10" y="8" width="30" height="5"/><rect x="18" y="16" width="22" height="5"/><rect x="24" y="24" width="16" height="5"/><rect x="46" y="28" width="14" height="5"/><rect x="46" y="35" width="24" height="5"/><rect x="46" y="42" width="32" height="4"/>'
    };
    // Number each shape so the hover can redraw them in order (same trick as #deep-dives); dashed shapes keep their own units.
    const drawing = k => { let i = 0; return (ICONS[k] || '').replace(/<(path|rect|circle|ellipse|line)\b([^>]*)>/g, (m, tag, rest) => rest.includes('stroke-dasharray') ? m : `<${tag} pathLength="1" style="--i:${i++}"${rest}>`); };
    const svg = k => `<svg class="sdd-ico" viewBox="0 0 86 50" aria-hidden="true">${drawing(k)}</svg>`;

    let index = null;
    const dayCache = {};
    const getIndex = async () => index || (index = await (await fetch(DIR + 'days.json')).json());
    // a day's URL is its number and id: #system-design/01-zero-to-millions (bare #system-design/1 still works)
    const num = id => (index?.days.findIndex(d => d.id === id) ?? -1) + 1;
    const daySlug = n => index?.days[n - 1] ? pad(n) + '-' + index.days[n - 1].id : String(n);
    const dayHref = n => '#system-design/' + daySlug(n);
    async function getDay(d) {
        if (!d.file) return null;
        if (!dayCache[d.file]) {
            const r = await fetch(DIR + d.file);
            if (!r.ok) throw new Error(r.status);
            dayCache[d.file] = await r.json();
        }
        return dayCache[d.file];
    }
    const realDone = d => (d.real || []).some(r => window.CorePanel?.isDone?.(r.core));

    // ---------- skyline: the days as a city, one district per week ----------
    // A day's building rises when the day is done, its windows light amber for the gold star, and today's site blinks.
    const DISTRICT = ['#64748b', '#475569', '#334155', '#0e7490', '#0f766e', '#7c3aed', '#be185d'];
    function skyline(ix, p, next) {
        const days = ix.days, G = 262, GAP = 6, DGAP = 30;
        let x = 16;
        const parts = days.map((d, i) => {
            if (i && i % WEEK === 0) x += DGAP;
            const w = [30, 38, 34, 42][i % 4], h = Math.round(40 + i * 3.6 + [0, 14, 6, 20][(i * 3) % 4]);
            const b = { d, i, x, w, h, y: G - h };
            x += w + GAP;
            return b;
        });
        const W = x + 10;
        const bld = ({ d, i, x, w, h, y }) => {
            const n = i + 1, pr = p(n), done = logic.done(d, pr), gold = done && !d.quizOnly && pr.built, part = !done && (pr.quizDone || pr.a);
            const cls = done ? 'is-done' : part ? 'is-part' : 'is-plan';
            const roof = [
                '',
                `<path class="sk-ant" d="M${x + w / 2} ${y}v-14"/><circle class="sk-tip" cx="${x + w / 2}" cy="${y - 15}" r="2"/>`,
                `<rect class="sk-body" x="${x + w * .2}" y="${y - 10}" width="${w * .6}" height="10"/>`,
                `<path class="sk-body" d="M${x} ${y}L${x + w / 2} ${y - 16}L${x + w} ${y}z"/>`
            ][i % 4];
            let win = '';
            if (done) for (let yy = y + 8, r = 0; yy < G - 10; yy += 12, r++) for (let xx = x + 6, c = 0; xx < x + w - 8; xx += 9, c++)
                win += `<rect class="sk-win${(r * 7 + c * 3 + i) % 5 === 0 ? ' off' : ''}" x="${xx}" y="${yy}" width="4" height="5" style="--w:${(r + c) % 7}"/>`;
            const info = `Day ${pad(n)} · ${d.title}${done ? ` · built${pr.doneAt ? ' ' + niceDate(pr.doneAt) : ''}${gold ? ' · ◆ gold' : ''}` : part ? ' · in progress' : n === next ? ' · up next' : ''}`;
            return `<a class="sk-b ${cls}${gold ? ' is-gold' : ''}${n === next ? ' is-next' : ''}" href="${dayHref(n)}" style="--c:${DISTRICT[Math.floor(i / WEEK)]};--i:${i}" data-info="${esc(info)}" aria-label="${esc(info)}">
                <g class="sk-rise"><rect class="sk-body" x="${x}" y="${y}" width="${w}" height="${h}"/>${roof}${win}</g>
                ${n === next ? `<circle class="sk-beacon" cx="${x + w / 2}" cy="${y - (i % 4 === 1 ? 15 : i % 4 ? 20 : 8)}" r="4"/>` : ''}
                <text class="sk-n" x="${x + w / 2}" y="${G + 16}" text-anchor="middle">${pad(n)}</text></a>`;
        };
        const boss = prog => prog._boss || {};
        const districts = ix.weeks.map((wk, k) => {
            const a = parts[k * WEEK], z = parts[Math.min(k * WEEK + WEEK, parts.length) - 1], cx = (a.x + z.x + z.w) / 2, beaten = (boss(load())[k + 1] || 0) >= BOSS_WIN;
            return `<text class="sk-d${beaten ? ' won' : ''}" x="${cx}" y="${G + 36}" text-anchor="middle">${beaten ? '★ ' : ''}${esc(wk.name)}</text>`;
        }).join('');
        return `<section class="sk" aria-label="Your ${days.length} days as a city">
            <div class="sk-weeks">${ix.weeks.map((w, k) => `<button type="button" data-sk-week="${k}">W${k + 1} · ${esc(w.name)}</button>`).join('')}</div>
            <div class="sk-scroll"><svg class="sk-map" viewBox="0 0 ${W} 306" role="group" aria-label="Skyline: one building per day">
                <circle class="sk-moon" cx="${Math.round(W * .36)}" cy="46" r="16"/>
                <path class="sk-ground" d="M0 ${G}H${W}"/>
                ${parts.map(bld).join('')}${districts}
            </svg></div>
            <p class="sk-info" aria-hidden="true">Every building is a day. Finish a day to raise it; the gold star lights its windows.</p>
        </section>`;
    }

    // ---------- calendar ----------
    function calendar(view, ix) {
        const prog = load(), days = ix.days;
        const p = n => prog[days[n - 1].id] || {};
        const starsOf = n => p(n).stars || 0;
        const streak = logic.streak(prog._log || [], today());
        const bossCard = (w, wk) => {
            const best = (prog._boss || {})[w], won = best >= BOSS_WIN;
            const written = days.slice((w - 1) * WEEK, w * WEEK).filter(d => d.file).length;
            if (written < BOSS_WIN) return `<div class="sdd-boss is-soon"><span><b>Week ${w} boss · ${esc(wk.name)}</b><small>Opens once this week's days are written.</small></span><em>Soon</em></div>`;
            return `<a class="sdd-boss${won ? ' won' : ''}" href="#system-design/boss-${w}">
                <span><b>Week ${w} boss · ${esc(wk.name)}</b><small>${WEEK} questions, one from each day. Get ${BOSS_WIN} right to light the district.</small></span>
                <em>${best == null ? 'Fight' : won ? `Beaten · ${best} / ${WEEK}` : `Best ${best} / ${WEEK} · Retry`} ${ico('arrow_forward')}</em></a>`;
        };
        const totals = {
            stars: days.reduce((s, _, i) => s + starsOf(i + 1), 0), maxStars: days.length * QUESTIONS,
            gold: days.filter((d, i) => !d.quizOnly && p(i + 1).built).length, maxGold: days.filter(d => !d.quizOnly).length,
            done: days.filter((d, i) => logic.done(d, p(i + 1))).length
        };
        // Continue: the first written day that isn't done
        const next = days.findIndex((d, i) => d.file && !logic.done(d, p(i + 1))) + 1;
        const card = (d, i) => {
            const n = i + 1, pr = p(n), done = logic.done(d, pr), cur = n === next, soon = !d.file;
            const star = Array.from({ length: QUESTIONS }, (_, k) => `<s class="${k < (pr.stars || 0) ? 'on' : ''}"></s>`).join('');
            const foot = soon ? `<span class="m">Soon</span>${d.real ? `<span class="b">Case study</span>` : ''}`
                : done ? `<span class="sdd-stars">${star}</span><span class="b">${d.quizOnly ? '' : '◆ Built'}</span>`
                : pr.a ? `<span>${pr.stars || 0} / ${QUESTIONS} ★</span><span class="b">${d.quizOnly ? '' : pr.quizDone ? '◆ Build' : '◆ Locked'}</span>`
                : `<span>Play</span><span class="${d.quizOnly ? 'm' : 'b'}">${d.quizOnly ? 'Quiz day' : '◆ Build'}</span>`;
            return `<a class="sdd-card${done ? ' is-done' : ''}${cur ? ' is-cur' : ''}${soon ? ' is-soon' : ''}" href="${dayHref(n)}" aria-label="Day ${n}: ${esc(d.title)}${done ? ', done' : ''}">
                <span class="sdd-glow" aria-hidden="true"><i></i></span>
                ${done ? `<span class="sdd-check">${ico('check')}</span>` : ''}
                <span class="sdd-h"><b>${pad(n)}</b><em>${cur ? 'Up next' : esc(d.tag)}</em></span>
                <span class="sdd-t">${esc(d.title)}</span>${svg(d.icon)}
                ${d.real ? `<span class="sdd-badge" title="Real-world case study">+ ${esc(d.real[0].team)}</span>` : ''}
                <span class="sdd-f">${foot}</span></a>`;
        };
        view.innerHTML = `<div class="sdd">
            <header class="sdd-head">
                <div><h1 class="sdd-h1">System Design, one system a day</h1>
                    <p class="sdd-lede">${days.length} days, from one server to a stock exchange. Weeks 1–2 teach the building blocks every system reuses; weeks 3–5 put them to work, one system a day. Each day: read the brief, learn it, answer five questions for stars, and on system days build the architecture for a gold star.</p></div>
                <div class="sdd-stats"><div><b>${totals.stars}<small> / ${totals.maxStars}</small></b><span>Stars</span></div>
                    <div><b class="g">${totals.gold}<small> / ${totals.maxGold}</small></b><span>Gold</span></div>
                    <div><b>${totals.done}<small> / ${days.length}</small></b><span>Days done</span></div></div>
            </header>
            ${skyline(ix, p, next)}
            <div class="sdd-bar">
                <span class="sdd-streak${streak.now ? ' on' : ''}"><b>${streak.now}</b> day streak<small>${streak.best > streak.now ? ` · best ${streak.best}` : ''}</small></span>
                <span class="sdd-lbl">${totals.done} / ${days.length} built</span>
                ${next ? `<a class="sdd-btn acc sdd-go" href="${dayHref(next)}">${totals.stars || totals.done ? 'Continue' : 'Start'} · Day ${next} ${ico('arrow_forward')}</a>` : `<span class="sdd-lbl">Every day is built</span>`}</div>
            ${ix.weeks.map((w, wi) => {
                const ds = days.slice(wi * WEEK, wi * WEEK + WEEK);
                return `<section class="sdd-week ct-section"><div class="sdd-wk"><span class="n">Week ${wi + 1}</span><h3 class="ct-title">${esc(w.name)}</h3><p>${esc(w.blurb)}</p>
                    <span class="c">${ds.filter((d, k) => logic.done(d, p(wi * WEEK + k + 1))).length} / ${ds.length} done</span></div>
                    <div class="sdd-grid">${ds.map((d, k) => card(d, wi * WEEK + k)).join('')}</div>
                    ${bossCard(wi + 1, w)}</section>`;
            }).join('')}
            <p class="sdd-note">Every day is open. Progress is saved in this browser.</p></div>`;
        // Skyline: hovering/focusing a building names it; week chips scroll the city; phones open on the current district.
        const sk = view.querySelector('.sk'), scroller = sk.querySelector('.sk-scroll'), infoEl = sk.querySelector('.sk-info');
        const say = e => { const b = e.target.closest?.('.sk-b'); if (b) infoEl.textContent = b.dataset.info; };
        sk.addEventListener('pointerover', say);
        sk.addEventListener('focusin', say);
        const toWeek = (k, smooth) => {
            const first = sk.querySelectorAll('.sk-b')[k * WEEK], svgEl = sk.querySelector('.sk-map');
            if (!first) return;
            const r = first.getBoundingClientRect(), s0 = svgEl.getBoundingClientRect();
            scroller.scrollTo({ left: r.left - s0.left - 12, behavior: smooth ? 'smooth' : 'auto' });
        };
        sk.querySelector('.sk-weeks').addEventListener('click', e => { const b = e.target.closest('[data-sk-week]'); if (b) toWeek(+b.dataset.skWeek, true); });
        if (next) requestAnimationFrame(() => toWeek(Math.floor((next - 1) / WEEK), false));
        // Card glow follows the cursor, same as the #deep-dives cards: one update per frame, transform only.
        if (!view.dataset.sddfx) {
            view.dataset.sddfx = '1';
            let raf = 0, last = null;
            view.addEventListener('pointermove', e => {
                last = e;
                if (raf) return;
                raf = requestAnimationFrame(() => {
                    raf = 0;
                    const c = last.target.closest?.('.sdd-card');
                    if (!c) return;
                    const r = c.getBoundingClientRect();
                    c.style.setProperty('--gx', `${last.clientX - r.left}px`);
                    c.style.setProperty('--gy', `${last.clientY - r.top}px`);
                });
            });
        }
    }

    // ---------- day page ----------
    const TABS = [['brief', 'Brief'], ['learn', 'Learn'], ['play', 'Play'], ['build', 'Build'], ['real', 'Real world']];

    async function dayPage(view, ix, n) {
        const d = ix.days[n - 1];
        let c = null;
        try { c = await getDay(d); } catch (e) { console.warn('System Design: could not load day', n, e); }
        const id = d.id, prog = load(), pr = prog[id] = prog[id] || {};
        const st = { tab: c ? 'brief' : 'real', q: null };
        const week = ix.weeks[Math.floor((n - 1) / WEEK)];
        const tabs = TABS.filter(([id]) => c ? (id !== 'build' || !d.quizOnly) && (id !== 'real' || d.real) : id === 'real' && d.real);

        const persist = () => {
            if (!pr.doneAt && logic.done(d, pr)) pr.doneAt = today(); // the day's building shows this date
            prog[id] = pr; logActivity(prog); save(prog);
        };
        const nav = `<nav class="sdd-pn">${n > 1 ? `<a href="${dayHref(n - 1)}">${ico('arrow_back')} Day ${pad(n - 1)} · ${esc(ix.days[n - 2].title)}</a>` : '<span></span>'}
            ${n < ix.days.length ? `<a href="${dayHref(n + 1)}">Day ${pad(n + 1)} · ${esc(ix.days[n].title)} ${ico('arrow_forward')}</a>` : ''}</nav>`;

        function parts() {
            if (!c) return '';
            const stars = c.quiz ? logic.stars(c.quiz, pr.a) : 0;
            return `<div class="sdd-parts">
                <button type="button" class="sdd-part${st.tab === 'play' ? ' on' : ''}${pr.quizDone ? ' ok' : ''}" data-tab="play"><b>Part 1 · Play</b><span>${pr.a && !logic.answered(c.quiz, pr.a) && (pr.quizDone || Object.keys(pr.a).length) ? `${stars} ★ so far` : pr.quizDone ? `${pr.stars ?? stars} / ${c.quiz.length} ★ earned` : `${c.quiz.length} questions`}</span></button>
                ${d.quizOnly ? '' : `<button type="button" class="sdd-part${st.tab === 'build' ? ' on' : ''}${pr.built ? ' ok' : ''}" data-tab="build"><b>Part 2 · Build</b><span>${pr.built ? '◆ Gold star' : pr.quizDone ? '◆ Ready' : '◆ Opens after part 1'}</span></button>`}
            </div>`;
        }

        function shell() {
            view.innerHTML = `<div class="sdd sdd-day">
                <div class="sdd-crumb"><a href="#system-design">System Design</a> / Week ${Math.ceil(n / WEEK)} · ${esc(week.name)} / Day ${pad(n)}</div>
                <header class="sdd-dayhead"><div class="sdd-big">${pad(n)}</div>
                    <div><span class="sdd-eyebrow">${esc(d.tag)}</span><h2 class="sdd-h1">${esc(d.title)}</h2>
                    <div class="sdd-meta">${c ? `<span>~${c.minutes} min</span><span>${c.quiz.length} questions</span>${d.quizOnly ? '' : '<span>1 build</span>'}` : '<span>Coming soon</span>'}${d.real ? `<span>Real world: ${esc(d.real.map(r => r.team).join(', '))}</span>` : ''}</div>
                    ${d.uses?.length ? `<div class="sdd-uses"><span>Builds on</span>${[...d.uses].sort((x, y) => num(x) - num(y)).map(u => num(u) ? `<a href="${dayHref(num(u))}">${pad(num(u))} · ${esc(ix.days[num(u) - 1].title)}</a>` : '').join('')}</div>` : ''}</div>
                    <div class="sdd-partslot">${parts()}</div></header>
                <div class="sdd-tabs" role="tablist">${tabs.map(([id, label], i) => `<button type="button" role="tab" data-tab="${id}" aria-selected="${id === st.tab}">${label}<em>${pad(i + 1)}</em></button>`).join('')}</div>
                <div class="sdd-body"><div class="sdd-main"></div><aside class="sdd-side"></aside></div>${nav}</div>`;
            view.querySelector('.sdd-day').addEventListener('click', e => {
                const t = e.target.closest('[data-tab]');
                if (t) { go(t.dataset.tab); return; }
                const wp = e.target.closest('[data-warm]');
                if (wp && st.warm) { st.warm.picked = +wp.dataset.warm; pr.warmOn = today(); persist(); brief(); return; }
                // Skip folds the warm-up away; it comes back on this page tomorrow
                if (e.target.closest('[data-sdd="warm-skip"]')) { st.warm = null; pr.warmOn = today(); persist(); brief(); return; }
                if (e.target.closest('[data-sdd="explain"]')) {
                    const v = view.querySelector('.sdd-explain textarea')?.value.trim();
                    if (v) { pr.explain = v.slice(0, 400); persist(); play(); }
                    return;
                }
                if (e.target.closest('[data-sdd="explain-edit"]')) { delete pr.explain; persist(); play(); return; }
                const pick = e.target.closest('[data-pick]');
                if (pick) answer(+pick.dataset.pick);
                const act = e.target.closest('[data-sdd]')?.dataset.sdd; // not data-act: the Design it game inside uses that
                if (act === 'next') { st.q = null; st.just = null; play(); top(); }
                if (act === 'review') { st.q = 'review'; play(); }
                if (act === 'retake') { pr.best = Math.max(pr.best || 0, pr.stars || 0); pr.a = {}; st.q = null; st.just = null; persist(); play(); side(); view.querySelector('.sdd-partslot').innerHTML = parts(); top(); }
            });
        }
        const top = () => { const m = view.querySelector('.sdd-tabs'); if (m.getBoundingClientRect().top < 0) m.scrollIntoView({ block: 'start' }); };

        function go(tab) {
            if (tab === st.tab && view.querySelector('.sdd-main').childElementCount) return;
            window.LessonUI?.stopScenes?.();
            st.tab = tab;
            view.querySelectorAll('.sdd-tabs [data-tab]').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === tab));
            view.querySelector('.sdd-partslot').innerHTML = parts();
            ({ brief, learn, play, build, real })[tab]();
            side();
        }

        function side() {
            const box = (h, body) => `<div class="sdd-box"><h4>${h}</h4>${body}</div>`;
            if (!c) { view.querySelector('.sdd-side').innerHTML = box('About this day', `<p class="sdd-p">${esc(d.blurb)}</p>`); return; }
            const given = c.brief.given.map(([k, v, after]) => {
                const shown = after == null || pr.a?.[after] != null;
                return `<div><span>${esc(k)}</span><b class="${shown ? '' : 'g'}">${shown ? esc(v) : `answer Q${after + 1}`}</b></div>`;
            }).join('');
            view.querySelector('.sdd-side').innerHTML = box('Given', `<div class="sdd-calc">${given}</div>`)
                + box('Requirements', `<ul>${c.brief.requirements.map(r => `<li>${fmt(r)}</li>`).join('')}</ul>`)
                + (d.real ? box('Real world', d.real.map(r => `<button type="button" class="sdd-rwmini" data-core="${esc(r.core)}">${ico(realDone(d) ? 'check_circle' : 'auto_stories')}<span><b>${esc(r.title)}</b><small>${esc(r.team)} · Learn the core</small></span></button>`).join('')) : '');
        }

        const main = html => { view.querySelector('.sdd-main').innerHTML = html; };

        // Warm-up: one question from an earlier day you've played, once per day page per date (spaced repetition)
        async function warmUp() {
            if (st.warm !== undefined) return;
            st.warm = null;
            const t = today(), seed = seedOf(t + n);
            const earlier = ix.days.map((x, k) => [x, k + 1]).filter(([x, k]) => k < n && x.file && prog[x.id]?.quizDone);
            if (!earlier.length || pr.warmOn === t) return;
            earlier.sort((A, B) => (prog[A[0].id].stars || 0) - (prog[B[0].id].stars || 0)); // weakest days first
            const [wd, wn] = earlier[seed % Math.min(3, earlier.length)];
            let wc;
            try { wc = await getDay(wd); } catch (e) { return; }
            const qi = logic.warmPick(wc.quiz, prog[wd.id].a, seed);
            st.warm = { n: wn, title: wd.title, q: wc.quiz[qi], picked: null };
            if (st.tab === 'brief') brief();
        }
        function warmHtml() {
            const w = st.warm;
            if (!w) return '';
            const L = 'ABCD', q = w.q;
            return `<div class="sdd-warm${w.picked != null ? ' answered just' : ''}"><div class="sdd-warmhead"><b>Warm-up</b><span>From Day ${pad(w.n)} · ${esc(w.title)}</span>${w.picked == null ? '<button type="button" class="sdd-link sdd-warmskip" data-sdd="warm-skip">Skip</button>' : ''}</div>
                <h3>${fmt(q.q)}</h3>
                <div class="sdd-opts">${logic.order(q).map((j, pos) => { const ch = q.choices[j];
                    const cls = w.picked == null ? '' : j === q.answer ? ' right' : j === w.picked ? ' wrong' : ' dim';
                    return `<button type="button" class="sdd-opt${cls}" ${w.picked == null ? `data-warm="${j}"` : 'disabled'}><kbd>${L[pos]}</kbd><span>${fmt(ch)}</span></button>`;
                }).join('')}</div>
                ${w.picked == null ? '<p class="sdd-crumb">30 seconds, no stars at stake. It keeps earlier days fresh.</p>' : `<div class="sdd-why ${w.picked === q.answer ? 'ok' : 'bad'}">${whyHead(w.picked === q.answer, w.picked === q.answer ? 'Still got it' : `It's ${L[logic.order(q).indexOf(q.answer)]}`)}<p>${fmt(q.why)}</p></div>`}</div>`;
        }

        function brief() {
            main(`${warmHtml()}<p class="sdd-scn">${fmt(c.brief.scenario)}</p>
                <h3 class="sdd-h3">Pin down the scope</h3>
                <div class="sdd-qa">${c.brief.scope.map(([q, a]) => `<div><b>${ico('help')} ${esc(q)}</b><p>${fmt(a)}</p></div>`).join('')}</div>
                <div class="sdd-ctarow"><button type="button" class="sdd-btn" data-tab="learn">Learn the design ${ico('arrow_forward')}</button>
                <button type="button" class="sdd-btn ghost" data-tab="play">Skip to the questions</button></div>`);
        }

        function learn() {
            const L = c.learn;
            main(`${L.scenes ? '<div class="sdd-scenes"></div>' : ''}
                ${L.sections.map((s, i) => `<section class="sdd-sec"><h3 class="sdd-h3"><span>${pad(i + 1)}</span>${esc(s.title)}</h3>
                    ${(s.body || []).map(p => `<p class="sdd-p">${fmt(p)}</p>`).join('')}
                    ${s.steps ? `<ol class="sdd-steps">${s.steps.map(x => `<li>${fmt(x)}</li>`).join('')}</ol>` : ''}
                    ${s.table ? `<table class="sdd-table"><thead><tr>${s.table[0].map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${s.table.slice(1).map(r => `<tr>${r.map(x => `<td>${fmt(x)}</td>`).join('')}</tr>`).join('')}</tbody></table>` : ''}
                    ${s.after ? `<p class="sdd-p sdd-after">${fmt(s.after)}</p>` : ''}
                    ${s.check ? `<details class="sdd-self"><summary><b>Check yourself</b> ${fmt(s.check[0])}</summary><p class="sdd-p">${fmt(s.check[1])}</p></details>` : ''}
                </section>`).join('')}
                <div class="sdd-ctarow"><button type="button" class="sdd-btn" data-tab="play">Test yourself · ${c.quiz.length} questions ${ico('arrow_forward')}</button></div>`);
            if (L.scenes) window.LessonUI?.mountScenes?.(view.querySelector('.sdd-scenes'), ANIM + L.scenes);
        }

        function play() {
            const Q = c.quiz, a = pr.a || {};
            const first = Q.findIndex((_, i) => a[i] == null);
            const i = st.q === 'review' ? null : st.q ?? (first < 0 ? null : first);
            const dots = `<div class="sdd-qdots">${Q.map((q, k) => `<i class="${a[k] == null ? (k === i ? 'cur' : '') : a[k] === q.answer ? 'ok' : 'bad'}"></i>`).join('')}</div>`;
            const L = 'ABCD';
            const qhtml = (q, k, open) => {
                const picked = a[k];
                return `<div class="sdd-q${open && st.just === k ? ' just' : ''}"><span class="sdd-kind">${esc(q.kind)}</span><h3>${fmt(q.q)}</h3>${q.ctx ? `<p class="sdd-ctx">${fmt(q.ctx)}</p>` : ''}
                    <div class="sdd-opts">${logic.order(q).map((j, pos) => { const ch = q.choices[j];
                        const cls = picked == null ? '' : j === q.answer ? ' right' : j === picked ? ' wrong' : ' dim';
                        return `<button type="button" class="sdd-opt${cls}" ${picked == null && open ? `data-pick="${j}"` : 'disabled'}><kbd>${L[pos]}</kbd><span>${fmt(ch)}</span></button>`;
                    }).join('')}</div>
                    ${picked == null ? (open ? keysHint : '') : `<div class="sdd-why ${picked === q.answer ? 'ok' : 'bad'}">${whyHead(picked === q.answer, picked === q.answer ? 'Right, +1 star' : `Not quite. It's ${L[logic.order(q).indexOf(q.answer)]}`)}<p>${fmt(q.why)}</p></div>`}</div>`;
            };
            if (i == null) {
                const stars = logic.stars(Q, a);
                main(`<div class="sdd-qhead">${dots}<span class="sdd-crumb">All ${Q.length} answered</span></div>
                    <div class="sdd-done"><div class="sdd-bigstar">${stars}<small> / ${Q.length} ★</small></div>
                    <div><h3>${stars === Q.length ? 'A perfect round.' : stars >= 3 ? 'Good round.' : 'Worth another read.'}</h3>
                    <p class="sdd-p">${d.quizOnly ? 'That was today\'s whole challenge.' : 'Part 2 is open: build the architecture yourself for the gold star.'} ${pr.stars > stars ? ` Your best is ${pr.stars} ★, and a retake never lowers it.` : ''}</p>
                    <div class="sdd-ctarow">${d.quizOnly ? '' : `<button type="button" class="sdd-btn acc" data-tab="build">${pr.built ? 'Build again' : 'Start Part 2 · Build'} ${ico('arrow_forward')}</button>`}
                    ${st.q === 'review' ? '' : '<button type="button" class="sdd-btn ghost" data-sdd="review">Review answers</button>'}
                    <button type="button" class="sdd-btn ghost" data-sdd="retake">Retake quiz</button></div></div></div>
                    <div class="sdd-explain">${ico('record_voice_over')}<div><h3>Explain it back</h3>
                    ${pr.explain ? `<div class="sdd-cmp"><div><span class="sdd-kind">You said</span><p>${esc(pr.explain)}</p></div><div><span class="sdd-kind">The one-line design</span><p>${fmt(d.blurb)}</p></div></div>
                        <p class="sdd-crumb">Did you name the same parts? Say it out loud once more and it sticks. <button type="button" class="sdd-link" data-sdd="explain-edit">Try again</button></p>`
                    : `<p class="sdd-p">In one sentence, how does this design work? Write it before you peek.</p>
                        <textarea rows="2" maxlength="400" placeholder="e.g. A load balancer spreads requests over…" aria-label="Explain the design in one sentence"></textarea>
                        <button type="button" class="sdd-btn" data-sdd="explain">Compare with the design ${ico('compare_arrows')}</button>`}</div></div>
                    ${st.q === 'review' ? Q.map((q, k) => qhtml(q, k, false)).join('') : ''}`);
                return;
            }
            let combo = 0; // right answers in a row, counting back from the latest one
            for (let k = Object.keys(a).length - 1; k >= 0 && a[k] === Q[k].answer; k--) combo++;
            main(`<div class="sdd-qhead">${dots}<span class="sdd-crumb">${combo >= 2 ? `<span class="sdd-combo">${combo} right in a row</span>` : ''}Question ${i + 1} of ${Q.length} · first try counts</span></div>
                ${qhtml(Q[i], i, true)}
                ${a[i] != null ? `<div class="sdd-qfoot"><span class="sdd-crumb">Answers lock once picked.</span><button type="button" class="sdd-btn" data-sdd="next">${Object.keys(a).length < Q.length ? 'Next question' : 'See your stars'} ${ico('arrow_forward')}</button></div>` : ''}`);
            st.cur = i;
        }

        function answer(j) {
            const i = st.cur, Q = c.quiz;
            pr.a = pr.a || {};
            if (pr.a[i] != null) return;
            pr.a[i] = j;
            pr.stars = Math.max(pr.best || 0, logic.stars(Q, pr.a)); // retakes keep the best score
            pr.quizDone = pr.quizDone || logic.answered(Q, pr.a);
            persist();
            st.q = i; // stay on this question to read the explanation
            st.just = i; // animate this answer once
            play(); side();
            view.querySelector('.sdd-partslot').innerHTML = parts();
        }

        function build() {
            if (!pr.quizDone) {
                main(`<div class="sdd-lock">${ico('lock')}<div><h3>Part 2 opens after Part 1</h3><p class="sdd-p">Answer the ${c.quiz.length} questions first. Then build the whole architecture yourself, one decision at a time, for the gold star.</p>
                    <button type="button" class="sdd-btn" data-tab="play">Go to Part 1 ${ico('arrow_forward')}</button></div></div>`);
                return;
            }
            main(`<p class="sdd-p">Each stage brings more traffic or a new problem. Pick the part that fixes it and watch the architecture grow. ${pr.built ? '<b>◆ Gold star earned.</b> Play again any time.' : 'Finish every stage for the gold star.'}</p><div class="sdd-game"></div>
                ${d.real ? `<div class="sdd-ctarow"><button type="button" class="sdd-btn" data-tab="real">See how a real team did it ${ico('arrow_forward')}</button></div>` : ''}`);
            window.LessonUI?.mountGame?.(view.querySelector('.sdd-game'), ANIM + c.build, won => {
                if (!won || pr.built) return;
                pr.built = true; persist();
                view.querySelector('.sdd-partslot').innerHTML = parts();
            });
        }

        function real() {
            main(`${c ? '' : `<div class="sdd-lock">${ico('edit_note')}<div><h3>Day ${n} is being written</h3><p class="sdd-p">${esc(d.blurb)}</p>${d.real ? '<p class="sdd-p">Meanwhile, here is the same problem as a real team solved it.</p>' : ''}</div></div>`}
                ${(d.real || []).map(r => `<div class="sdd-rw">
                    <div class="sdd-rw-ico">${ico(realDone(d) ? 'check_circle' : 'auto_stories')}</div>
                    <div><span class="sdd-kind">${esc(r.team)}</span><h3>${esc(r.title)}</h3>
                    <p class="sdd-p">How a production team built this, in six short tabs: the problem, the animated design, takeaways, trade-offs and a 3-question quiz.</p>
                    <div class="sdd-ctarow"><button type="button" class="sdd-btn" data-core="${esc(r.core)}">Learn the core ${ico('arrow_forward')}</button><a class="sdd-btn ghost" href="${esc(r.link)}" target="_blank" rel="noopener">Read the original ${ico('north_east')}</a></div></div></div>`).join('')}`);
        }

        shell();
        go(st.tab);
        if (c) warmUp();
    }

    // ---------- weekly boss: one question from each day of the week ----------
    async function bossPage(view, ix, w) {
        const wk = ix.weeks[w - 1], prog = load();
        const ds = ix.days.slice((w - 1) * WEEK, w * WEEK).map((d, k) => [d, (w - 1) * WEEK + k + 1]).filter(([d]) => d.file);
        let qs;
        try { qs = await Promise.all(ds.map(async ([d, n]) => { const c = await getDay(d); return { n, title: d.title, q: c.quiz[Math.floor(Math.random() * c.quiz.length)] }; })); }
        catch (e) { view.innerHTML = '<p class="sdd-note">The boss did not load. Refresh to try again.</p>'; return; }
        const st = { i: 0, a: [] }, L = 'ABCD';
        view.innerHTML = `<div class="sdd sdd-day sdd-bosspage">
            <div class="sdd-crumb"><a href="#system-design">System Design</a> / Week ${w} · ${esc(wk.name)} / Boss</div>
            <header class="sdd-dayhead"><div class="sdd-big">W${w}</div>
                <div><span class="sdd-eyebrow">Week ${w} boss</span><h2 class="sdd-h1">${esc(wk.name)}</h2>
                <div class="sdd-meta"><span>${qs.length} questions</span><span>one from each day</span><span>${BOSS_WIN} right lights the district</span></div></div></header>
            <div class="sdd-main sdd-bossmain"></div></div>`;
        const box = view.querySelector('.sdd-bossmain');
        const LIVES = qs.length - BOSS_WIN; // misses you can afford
        const draw = () => {
            const hits = qs.filter((x, k) => st.a[k] === x.q.answer).length, misses = qs.filter((x, k) => st.a[k] != null && st.a[k] !== x.q.answer).length;
            const hud = `<div class="sdd-hud">
                <div class="sdd-meter"><span>Hits</span><div class="sdd-track"><i style="width:${Math.min(hits, BOSS_WIN) / BOSS_WIN * 100}%"></i></div><b>${hits} / ${BOSS_WIN}</b></div>
                <div class="sdd-meter miss"><span>Misses</span><div class="sdd-track"><i style="width:${Math.min(misses, LIVES + 1) / (LIVES + 1) * 100}%"></i></div><b>${misses} / ${LIVES + 1}</b></div></div>`;
            const over = hits >= BOSS_WIN || misses > LIVES;
            if (st.end || st.i >= qs.length) {
                const score = hits, won = score >= BOSS_WIN;
                const P = load(); P._boss = P._boss || {}; const best = Math.max(P._boss[w] || 0, score); P._boss[w] = best; logActivity(P); save(P);
                const played = qs.map((x, k) => ({ ...x, k, picked: st.a[k] })).filter(x => x.picked != null);
                box.innerHTML = `<div class="sdd-result ${won ? 'won' : 'lost'}">
                    <div class="sdd-rhead"><div class="sdd-rscore"><b>${score}</b><span>/ ${BOSS_WIN} hits</span></div>
                        <div><h3>${won ? `Beaten. ${esc(wk.name)} is lit on your skyline.` : `Not yet. You needed ${BOSS_WIN} hits before ${LIVES + 1} misses.`}</h3>
                        <p class="sdd-p">${won ? `${misses ? `${misses} miss${misses > 1 ? 'es' : ''} on the way.` : 'No misses.'} Your best is ${best} hits.` : `Each fight draws new questions. Review the misses below first. Your best is ${best} hits.`}</p></div></div>
                    <ol class="sdd-rounds">${played.map(x => `<li class="${x.picked === x.q.answer ? 'hit' : 'miss'}">
                        <span class="sdd-rn">${pad(x.k + 1)}</span>
                        <span class="sdd-rq"><b>${fmt(x.q.q)}</b><small>Day ${pad(x.n)} · ${esc(x.title)}${x.picked === x.q.answer ? '' : ` · answer: ${fmt(x.q.choices[x.q.answer])}`}</small></span>
                        <span class="sdd-rv">${x.picked === x.q.answer ? 'Hit' : `<a href="${dayHref(x.n)}">Review day ${pad(x.n)}</a>`}</span></li>`).join('')}</ol>
                    <div class="sdd-ctarow"><button type="button" class="sdd-btn${won ? ' ghost' : ' acc'}" data-boss="again">Fight again</button><a class="sdd-btn${won ? ' acc' : ' ghost'}" href="#system-design">Back to System Design</a></div></div>`;
                return;
            }
            const x = qs[st.i], picked = st.a[st.i];
            box.innerHTML = `${hud}<div class="sdd-qhead"><span class="sdd-crumb">Round ${st.i + 1} · from Day ${pad(x.n)} · ${esc(x.title)}</span></div>
                <div class="sdd-q${picked != null ? ' just' : ''}"><span class="sdd-kind">${esc(x.q.kind)}</span><h3>${fmt(x.q.q)}</h3>${x.q.ctx ? `<p class="sdd-ctx">${fmt(x.q.ctx)}</p>` : ''}
                <div class="sdd-opts">${logic.order(x.q).map((j, pos) => { const ch = x.q.choices[j];
                    const cls = picked == null ? '' : j === x.q.answer ? ' right' : j === picked ? ' wrong' : ' dim';
                    return `<button type="button" class="sdd-opt${cls}" ${picked == null ? `data-boss-pick="${j}"` : 'disabled'}><kbd>${L[pos]}</kbd><span>${fmt(ch)}</span></button>`;
                }).join('')}</div>
                ${picked == null ? keysHint : `<div class="sdd-why ${picked === x.q.answer ? 'ok' : 'bad'}">${whyHead(picked === x.q.answer, picked === x.q.answer ? 'Hit!' : `Miss. It's ${L[logic.order(x.q).indexOf(x.q.answer)]}`)}<p>${fmt(x.q.why)}</p></div>`}</div>
                ${picked == null ? '' : `<div class="sdd-qfoot"><span></span><button type="button" class="sdd-btn${over ? ' acc' : ''}" data-boss="next">${over ? (hits >= BOSS_WIN ? 'Finish the boss' : 'See the result') : 'Next round'} ${ico('arrow_forward')}</button></div>`}`;
        };
        box.addEventListener('click', e => {
            const pk = e.target.closest('[data-boss-pick]');
            if (pk && st.a[st.i] == null) { st.a[st.i] = +pk.dataset.bossPick; draw(); return; }
            const act = e.target.closest('[data-boss]')?.dataset.boss;
            if (act === 'next') {
                const hits = qs.filter((x, k) => st.a[k] === x.q.answer).length, misses = qs.filter((x, k) => st.a[k] != null && st.a[k] !== x.q.answer).length;
                if (hits >= BOSS_WIN || misses > LIVES) st.end = true; // the fight ends as soon as it's decided
                else st.i++;
                draw(); window.scrollTo({ top: 0 });
            }
            if (act === 'again') bossPage(view, ix, w);
        });
        draw();
    }

    async function show(view, section) {
        let ix;
        try { ix = await getIndex(); } catch (e) { view.innerHTML = '<p class="sdd-note">The System Design calendar did not load. Refresh to try again.</p>'; return; }
        window.LessonUI?.stopScenes?.();
        // the id wins over the number, so old links (#system-design/07-url-shortener) still open the right day
        const m = /^(\d+)(?:-(.+))?$/.exec(section || ''), boss = /^boss-(\d+)$/.exec(section || '');
        const n = m ? (m[2] && num(m[2])) || +m[1] : 0;
        if (boss && +boss[1] >= 1 && +boss[1] <= ix.weeks.length) await bossPage(view, ix, +boss[1]);
        else if (n >= 1 && n <= ix.days.length) {
            if (section !== daySlug(n)) history.replaceState(null, '', dayHref(n)); // canonical name in the address bar
            await dayPage(view, ix, n);
        }
        else calendar(view, ix);
    }

    // Keyboard: A–D or 1–4 picks an answer, Enter goes on, in the day quiz, the warm-up and the boss
    document.addEventListener('keydown', e => {
        const view = document.getElementById('system-design-view');
        if (!view || view.style.display === 'none' || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, textarea, select, [contenteditable]')) return;
        const k = e.key.toLowerCase(), pos = 'abcd'.indexOf(k) >= 0 ? 'abcd'.indexOf(k) : '1234'.indexOf(k);
        if (pos >= 0) { const o = view.querySelectorAll('.sdd-opts .sdd-opt:not([disabled])')[pos]; if (o) { o.click(); e.preventDefault(); } }
        else if (k === 'enter' && !e.target.closest?.('button, a')) { const nx = view.querySelector('[data-sdd="next"], [data-boss="next"]'); if (nx) { nx.click(); e.preventDefault(); } }
    });

    window.SDDays = { show };
})();
