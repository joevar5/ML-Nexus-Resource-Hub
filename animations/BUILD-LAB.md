# Build Lab: design guide and authoring prompt

A **Build Lab** replaces a module's written exercises with one interactive page: a **level map**. Each level is a simulation in the Watch it isometric style. The learner answers one question per mission: a wrong answer **plays out what breaks**, the right one **builds the system** on the stage. Files (Dockerfile, compose, configs) grow from level to level.

Reference implementation: Docker, `mod-005-docker-containers/build-lab/docker-build-lab.md` → `animations/infra/docker-build-lab.sim.json`.

---

## 1. Design rules

**The page**
- One Build Lab per module. The markdown file is only front matter plus an H1; all teaching happens inside the lab.
- Old exercises are archived with an `exercises/.draft` file (hidden from the site, kept on disk). Never delete them.
- The module README's exercise list becomes one link to the Build Lab.

**The map**
- 4–6 levels, in the order a real project happens (run → build → connect → persist → compose → ship).
- Each level has a one-line goal, a `builds` line ("what you'll have at the end") and 3–5 missions.
- Together the levels must cover every topic of the exercises they replace. Make a table *old exercise → level* before writing.

**A mission**
- One real decision a practitioner faces. Ask it as a concrete situation with a symptom: "`curl localhost:8000` gets *connection refused*. Why?" Avoid "What is X?"
- Exactly 3 choices, exactly 1 correct. Wrong choices are **plausible mistakes people actually make**, never jokes.
- Every choice has a `why` (1–2 sentences) and a `scene` that shows its consequence on the stage:
  - wrong: red flows (`kind: "err"`), `warn` on the failing part, an error tag, a red counter (`badCounters`)
  - right: the fix in action, an `ok` tag, a counter improving, `adds` new parts
- The right answer writes a `decision` (one line, shown in the level recap) and usually updates `files`.
- No score, no lives. Wrong answers stay clickable so learners can explore every outcome.

**The stage**
- Each level has its own cast (`parts`) and links: 5–9 parts, not more.
- 3–4 counters per level, measuring the level's requirements (startup time, image size, open ports…). Values are short: "4 MB", "0.6 s", "redis:6379".
- Every `requirements` item must be visibly satisfied by some counter or tag by the end of the level.
- Numbers are realistic and consistent across missions (if the image is 1.38 GB in mission 3, mission 4 starts from 1.38 GB). Add a `note` saying the figures are typical, not measured.

**Writing**
- Plain, direct sentences. Commands and file names in backticks. Captions under 70 characters.
- Use the learner's world: their laptop, their API, their 3 a.m. outage.
- Each level's finale caption points to the next level ("Next: …").

---

## 2. Data format (`animations/<track>/<module>-build-lab.sim.json`)

```jsonc
{
  "title": "Docker: from laptop to production",
  "note": "Sizes and times are typical for a CPU/GPU PyTorch API",
  "levels": [{
    "id": "run",                       // stable: saved progress uses it
    "name": "Run it",
    "icon": "play_circle",             // Material Symbols name
    "color": "sky",                    // lime | violet | sky | peach | teal | slate
    "goal": "run a ready-made model API on your laptop and call it from your browser.",
    "builds": "A running container you can reach, read logs from and replace safely.",
    "brief": "Someone handed you `sentiment-api:1.0`…",
    "requirements": ["`curl localhost:8000` answers", "It runs in the background"],
    "counters": [{ "id": "reach", "label": "From your laptop" }],
    "parts": [
      { "id": "dev", "label": "You", "kind": "person", "x": 90, "y": 430, "color": "slate" },
      { "id": "eng", "label": "Docker Engine", "sub": "dockerd", "icon": "settings", "x": 470, "y": 320, "color": "violet" },
      { "id": "ctr", "label": "Container", "kind": "tool", "icon": "deployed_code", "x": 720, "y": 250, "color": "lime", "hidden": true }
    ],
    "links": [["dev", "eng"], ["eng", "ctr", "optional label"]],
    "intro":  { "active": ["dev"], "caption": "…" },
    "missions": [{
      "name": "Reach it",
      "ask": "The container logs *listening on :8000*, but `curl localhost:8000` gets **connection refused**. Why?",
      "scene": { "show": ["ctr"], "flows": [{ "from": "dev", "to": "eng", "label": "docker run" }], "counters": { "reach": "refused" }, "badCounters": ["reach"], "caption": "…" },
      "adds": ["ctr"],                 // parts that stay on stage after the right answer
      "removes": [],                   // parts that leave for good
      "files": { "run.sh": "docker run -p 8000:8000 sentiment-api:1.0" },   // full file text after this mission
      "decision": "Publish the port with `-p 8000:8000`…",
      "choices": [
        { "label": "The image is broken", "why": "…", "scene": { "warn": ["web"], "flows": [{ "from": "web", "to": "ctr", "label": "GET :8000", "kind": "err" }], "tags": [{ "on": "web", "text": "connection refused", "kind": "err" }] } },
        { "label": "Ports are private until published: `-p 8000:8000`", "correct": true, "why": "…", "scene": { "counters": { "reach": "200 OK" }, "caption": "…" } },
        { "label": "You need `sudo curl`", "why": "…", "scene": { } }
      ]
    }],
    "finale": { "heading": "Level 1 done: …", "adds": [], "files": {}, "flows": [], "tags": [], "caption": "Next: …" }
  }]
}
```

**How scenes combine.** The stage shows `parts without hidden` + everything `adds`-ed so far + the scene's `show`, minus `removes` and `hide`.
A choice's scene is merged onto its mission's `scene`: `show` lists and `counters` are combined, while every other field (`flows`, `tags`, `warn`, `caption`, …) is replaced if the choice sets it.
To clear a mission-level `warn` in the right answer, set `"warn": []`.

**Scene fields:** `show`, `hide`, `active`, `warn`, `dim`, `flows[{from,to,label,kind:call|obs|err,delay}]`, `tags[{on,text,kind:ok|err}]`, `callouts[{on,title,code,width,dx,dy}]`, `counters{}`, `badCounters[]`, `caption`.
**Part kinds:** default (big block), `tool` (medium), `chip` (small/flat; stack chips 19px apart for layers), `db` (cylinder), `person`.

Files: `files` holds the **whole file** after the mission; new lines are highlighted automatically. Files from earlier levels carry into later ones.

---

## 3. Layout rules (learned the hard way)

The canvas is 1000 wide; its height is fitted to the level's parts automatically (130 above the top part, 190 below the bottom one).

- Keep x between 90 and 930. A part at x ≥ 950 gets its flow labels cut off.
- Leave ≥ 200 horizontally and ≥ 150 vertically between parts. Labels and subtitles sit about 60–100 below a part.
- Tags float about 86 above their part: don't put another part's label there.
- Link labels sit at the midpoint of the link, 22 lower. Don't label a link that runs past another part's subtitle; let a flow label carry that text instead.
- Callouts: short title (≤ 24 characters), ≤ 3 code lines of ≤ 26 characters, `width` 220. Place them in empty space with `dx`/`dy` and check they don't cover a part.
- Subtitles ≤ 22 characters (`app.py + model.pkl`, not a file list).
- Flows between parts with no link draw a temporary line: make sure it doesn't cross a label (move the part, for example a "Users" person near the service it calls).
- Counter values are animated only when they are plain quantities ("4 MB", "~40 ms"); names and versions ("redis:6379", "1.2.0-a1b2c3d") are shown as written.

---

## 4. Workflow

1. **Read** the module's lecture notes and every exercise. List the decisions each exercise teaches.
2. **Outline** a table: level → goal → missions → which old exercise each covers → counters → files produced. Check nothing from the exercises is lost.
3. **Write the JSON.** For long labs, a small generator script (Python with `P()`, `F()`, `T()`, `C()` helpers) keeps coordinates and repeated text consistent; commit only the JSON.
4. **Create the page** `lessons/<module>/build-lab/<module>-build-lab.md`:
   ```
   ---
   sim: <track>/<module>-build-lab.sim.json
   level: Beginner to Advanced
   ---

   # <Topic> Build Lab: <Promise>
   ```
5. **Archive** the old exercises: add `exercises/.draft`. Point the module README's exercise section at the Build Lab.
6. **Check:** `npm run check:animations` (unknown parts, exactly one correct answer), then `npm run build-index`.
7. **Bump** the `?v=` tags in `index.html` if `lesson-ui.js` or `styles.css` changed.
8. **Play every state in a browser.** For each mission, screenshot one wrong and the right outcome, plus each finale and the map after each level. Look for overlapping labels, clipped tokens, counters that reset, and red highlighting left on after a fix.

---

## 5. QA checklist

- [ ] Every old exercise topic appears in some mission
- [ ] Each mission: 3 choices, 1 correct, every choice has `why` and a `scene`
- [ ] Every wrong scene shows a visible failure (red flow, warn, error tag or red counter)
- [ ] Every right scene clears the failure (`"warn": []` if the mission set one)
- [ ] Counters never fall back to "—" after a right answer
- [ ] All requirements are visibly met by the finale
- [ ] No label, tag or callout overlaps another; nothing clipped at the edges or under the caption
- [ ] Files only grow in ways that make sense; the final files are runnable
- [ ] Map: completing a level draws the road and unlocks the next level; replay works
- [ ] No console errors

---

## 6. Prompt to reuse

Paste this into a new session (in this repo or another one that has the Build Lab engine), and fill in the module:

> Build a **Build Lab** for `<module path>` following `animations/BUILD-LAB.md`.
> Read the module's lecture notes and every exercise first. Then show me an outline table (level → goal → missions → old exercise covered → counters → files) and wait for my OK.
> After I approve: write `animations/<track>/<module>-build-lab.sim.json` (4–6 levels, 3–5 missions each, Watch it isometric style), create `build-lab/<module>-build-lab.md`, archive the old exercises with `exercises/.draft`, point the module README at the lab, run `npm run check:animations` and `npm run build-index`, then play every level in the browser and fix any layout problems against the QA checklist. Finish with the link to open it.

**Porting to another repo.** The engine lives in `lesson-ui.js`: `mountScenes` runs the simulation when the data has `levels` or `missions`, using `shape`, `draw` and `tween` from the Watch it player. The styles are the `.sp-*`, `.dz-*`, `.sim-*` and `.map-*` rules in `styles.css`. Copy those, and the `sim:` front matter hook in `render()`, then follow the workflow above.
