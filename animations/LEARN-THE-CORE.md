# Learn the core: design guide and authoring prompt

**Learn the core** turns a card that links somewhere else (a blog post, a paper, a talk) into a short lesson people can take **without leaving the page**. The card keeps **Read ↗**, which opens the original, and gains **Learn the core →**, which slides a side panel in over the list. The panel has six tabs:

| # | Tab | What it answers |
|---|---|---|
| 1 | About | What is this, who wrote it, when, and what will I learn? |
| 2 | Problem | What was breaking, with the before numbers? |
| 3 | How they solved it | An animated diagram (the Watch it player) plus numbered steps |
| 4 | Takeaways | 3–5 ideas worth remembering, plus a strip of key numbers |
| 5 | In production | How to apply it at work, the trade-offs, and when not to |
| 6 | Quiz | 3 questions with instant answers. All right puts a ✓ on the card |

Reference implementation: the Spotify, Netflix and Uber cards on `#dissections` →
`animations/dissections/spotify-wrapped-2025.core.json` + `.scenes.json`.

---

## 1. How the pieces fit

| Piece | File | Notes |
|---|---|---|
| Panel code | `js/core-panel.js` | `window.CorePanel.open(id)`. Any element with `data-core="<id>"` opens it, so it works in every view. |
| Panel styles | `css/styles.css`, block `"Learn the core" cards + side panel` | Classes start with `cp-` (panel) and `ct-` (cards). |
| Card | `coreCardHtml()` in `js/app.js` | Used automatically by `codingToolCardHtml()` when a card has `core`. |
| Content | `animations/<section>/<id>.core.json` | One file per card. Schema below. |
| Animation | `animations/<section>/<id>.scenes.json` | Same format as every Watch it scene file (see `animations/README.md`). Optional. |
| Validator | `npm run check:animations` | Checks every `*.core.json`: required fields, quiz answer in range, scenes file exists. |
| Progress | `localStorage['core_done']` | `{ "<id>": timestamp }`, set when all quiz answers are right on the first try. |

The scene player is shared with lesson pages through `window.LessonUI.mountScenes(slot, url)` and `stopScenes()` (in `js/lesson-ui.js`).

## 2. Add Learn the core to a card

1. **Pick the source and read all of it.** Prefer 2025–2026 work; keep older items only if they are true foundations. Write down every concrete number. If the site blocks automated reading, use a solid summary and say so in `sourceNote`.
2. **Write `animations/<section>/<id>.core.json`** (schema in §3). `<id>` is short kebab-case, such as `uber-ray-on-kubernetes`.
3. **Write `animations/<section>/<id>.scenes.json`** (rules in §4) and point `how.scenes` at it (path relative to `animations/`).
4. **Add two fields to the card's data** in `js/app.js`:
   ```js
   core: 'dissections/uber-ray-on-kubernetes',             // animations/<core>.core.json
   peek: 'Job federation, filter-then-score, idle GPUs'    // hover line: "You'll learn: …" (≤ 50 chars)
   ```
5. **Run `npm run check:animations`** and fix anything it reports.
6. **Bump `?v=`** in `index.html` for every JS or CSS file you changed.
7. **Test it:** hover the card, open the panel, play every scene, answer the quiz, press Esc. Check both light and dark themes and a phone width.

### Using it in a new section (papers, projects, anything)

- If the section renders cards with `codingToolCardHtml()`, just add `core` and `peek` to its data (step 4).
- If it renders its own markup (for example, the `#papers` rows), add a button:
  `<button type="button" class="ct-cta ct-learn" data-core="papers/flash-attention">Learn the core</button>`.
  `js/core-panel.js` handles the click. To show the ✓, put `data-card-core="<id>"` on the row and toggle `is-done` from `CorePanel.isDone(id)` when rendering.
- Keep content files in `animations/<section>/`, so the validator covers them.

## 3. `*.core.json` schema

```jsonc
{
  "title": "Exact title of the source",
  "team": "Spotify",                       // company, lab or first author
  "date": "Mar 2026",
  "read": "12 min",                        // optional: reading time of the original
  "link": "https://…",                     // the original, for Read ↗
  "sourceNote": "…",                       // optional: say when the panel was written from a summary
  "hook": "One question the source answers, under 20 words",
  "learn": ["3–4 bullets, **bold** the key term"],
  "about": ["1–2 short paragraphs: what this is and what it covers"],
  "problem": {
    "text": ["3–4 bullets, each starting with a **bold label:**"],
    "numbers": [["~350M", "eligible users"]]          // optional, 2–3 before numbers
  },
  "how": {
    "scenes": "dissections/<id>.scenes.json",          // optional
    "steps": ["**Short verb phrase.** One or two sentences."]   // 4–7 steps, in order
  },
  "takeaways": ["3–5 bullets, each a **bold rule** plus a short reason"],
  "numbers": [["1.4B", "reports generated"]],          // 3–6 numbers that are in the source
  "production": {
    "apply": ["3–4 things a reader can do at work next week"],
    "tradeoffs": ["2–3 costs of the approach"],        // optional
    "avoid": ["1–2 cases where it is the wrong tool"]  // optional
  },
  "quiz": [
    { "q": "Question about a decision, not trivia", "options": ["…", "…", "…", "…"], "answer": 1, "why": "One sentence" }
  ]
}
```

Text fields support `**bold**`, `*italic*` and `` `code` ``. No HTML.

### Optional extras (used by `#papers`, work anywhere)

```jsonc
"predict": [ { "q": "…", "options": ["…", "…", "…"], "answer": 2, "why": "…" } ],
// Shown at the top of Takeaways; the numbers and takeaways stay blurred until every guess is made.
// Guesses never count toward the ✓. Use the source's most surprising numbers.

"math": {                                   // adds a "Do the math" tab after "How they solved it"
  "intro": "…", "formula": "plain-text formula", "legend": "what the symbols mean",
  "inputs": [ { "id": "P", "label": "Model size", "unit": "B", "min": 1, "max": 200, "step": 0.5, "value": 7.5 },
              { "id": "G", "label": "GPU", "options": ["40 GB", "80 GB"], "value": 0 } ],   // a select gives its index
  "values": { "mem": "[40, 80][G]" },       // named steps, in order; each may use inputs and earlier values
  "bars":   [ { "label": "Plain DP", "expr": "16 * P", "unit": "GB" } ],
  "limit":  { "label": "GPU memory", "expr": "mem" },        // optional line; bars over it turn red
  "verdict": [ { "when": "16 * P <= mem", "text": "Fits: **{b0} GB**" }, { "when": "true", "text": "…" } ],
  "note": "assumptions"                     // {b0} = bar 0, {limit}, or any input/value name
},
// Expressions are JavaScript. check:animations evaluates them at the defaults and at every input's extremes.
// Every formula must come from the source; say what is assumed in "legend" or "note".

"production": { …, "today": { "where": "where it runs now", "rows": [ { "what": "…", "paper": "…", "now": "…" } ] } }
// "Paper → production today" table at the end of In production.
```

Reading paths: on `#papers`, `PAPER_PATHS` in `js/app.js` lists chains of arXiv ids. They render as chips on the page and fill a "Reading path" (read before / read next) block in each paper's About tab through `CorePanel.lineage`. `PAPER_SHORT` gives chip names to papers without a short `Name:` title.

## 4. Content rules

**Accuracy first**
- Every number and claim must come from the source. Write "about" or "~" where the source does. Never invent metrics.
- Simplify the architecture, but never change what talks to what.
- If you could not read the original, say so in `sourceNote`.

**Writing**
- Plain words and short sentences. Explain each term the first time it appears.
- The hook is a question a practitioner would ask, not a summary.
- "In production" is about the reader's job, not the source company: concrete, doable steps.
- The first `quiz` question (or `predict` for papers) is also the "Guess first" slide of the 60-second story, shown right after the problem. Don't lead with one that the hook or the problem already answers.
- Quiz: 3 questions about **why** a decision was made. 4 options, one right, and the wrong ones are plausible mistakes. `why` teaches; it doesn't just restate the answer.

**The animation (`*.scenes.json`)**
- 5–7 scenes: **Before / the problem** → one scene per step of the solution → **Result**.
- Canvas `width: 1000`, `height: 540`. Use two rows of parts at `y ≈ 130` and `y ≈ 370`, with x between 100 and 900. Keep the top-right corner clear above row 1 for the counters.
- At most 8 parts. Use `hidden: true` on parts that arrive later and `show` them in the scene where they matter. Use `dim` on parts that are done.
- 2–3 counters that change across scenes (users, cost, speed and so on), using numbers from the source.
- Flows: `kind: "obs"` for results, `kind: "err"` for failures, and short labels (≤ 18 chars).
- Each scene has a `caption` (one line, under 90 chars) and 2 `explain` paragraphs.
- Set `"note": "Simplified from the post's description."` on the file.
- Skip callouts inside the panel; the stage is narrow.

## 5. Authoring prompt

Paste this to Claude to add a new one:

> Add a **Learn the core** panel for `<card title>` in `<section>` (`js/app.js` → `<data array>`), following `animations/LEARN-THE-CORE.md`.
> Source: `<url>`. Read the whole source first and list every number in it. Then write `animations/<section>/<id>.core.json` and `<id>.scenes.json`, add `core` and `peek` to the card, run `npm run check:animations`, bump the cache tags in `index.html`, and test the panel in a browser (every tab, every scene, the quiz, Esc).
