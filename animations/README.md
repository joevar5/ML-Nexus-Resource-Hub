# Animations

Every lesson animation lives here, one file per lesson, named after the lesson.

```
animations/
  agents/         GenAI Atlas · Agents track      → *.scenes.json  ("Watch it" player)
  system-design/  ML & GenAI System Design         → *.game.json    ("Design it" game)
  infra/          AI Infrastructure Engineer       → *.scenes.json
  dissections/    Engineering Blog Dissections     → *.core.json + *.scenes.json  ("Learn the core" panel, see LEARN-THE-CORE.md)
```

## Add one to a lesson

1. Create `animations/<track>/<lesson-file-name>.scenes.json` (copy `agents/02-the-agent-loop.scenes.json` as a template).
2. Point the lesson at it in the header at the top of its README:
   ```yaml
   ---
   level: Beginner
   scenes: agents/02-the-agent-loop.scenes.json   # path is relative to animations/
   ---
   ```
   A Design-it game uses `game:` instead of `scenes:`.
3. Run `npm run check:animations`. It catches unknown part names, missing counter values and broken lesson links.

This folder is skipped by the site index, so nothing here shows up as a page.

## Infra extras (optional fields in *.scenes.json)

**Parts that come and go.** Give a part `"hidden": true` and it only shows in scenes that list it in `"show"`.
Any scene can remove a part with `"hide"`. Arriving parts pop in (several at once are staggered), leaving parts shrink away.
Links to a hidden part are hidden too. `show`/`hide` also work for grids and meters.

```json
{ "id": "pod4", "label": "pod 4", "icon": "deployed_code", "hidden": true, "x": 700, "y": 300 }
"scenes": [{ "name": "Scale out", "show": ["pod2", "pod3", "pod4"], ... },
           { "name": "Node dies", "hide": ["node2"], ... }]
```

**Meters** fill from last scene's value to this scene's and turn red at `warnAt` (default 90% of `max`).
Put one under a part with `on`, or anywhere with `x`/`y`. A scene with no value for a meter hides it.

```json
"meters": [{ "id": "vram", "label": "GPU memory", "on": "gpu", "max": 80, "unit": " GB", "warnAt": 76 }]
"scenes": [{ "meters": { "vram": 62 }, ... }]
```
Also `width` (default 140), `dx`/`dy`, `color` (defaults to the part's).

**Grids** of small isometric cells: GPU SMs, warps, batch slots, KV-cache blocks. `x`/`y` is the centre.
A scene gives either a number (that many cells lit) or a pattern, one character per cell, row by row
(spaces ignored): `.` off, `a`–`f` lit in palette colours 1–6, `!` failing. Cells that change light up with a pop.

```json
"grids": [{ "id": "kv", "label": "KV cache", "sub": "16 blocks", "x": 500, "y": 300, "rows": 4, "cols": 4,
            "cell": 14, "color": "lime", "palette": ["lime", "violet", "sky"] }]
"scenes": [{ "grids": { "kv": "aab. bcc. a... ...." }, ... }]
```
Flows, tags and callouts can point at a grid id like a part.
