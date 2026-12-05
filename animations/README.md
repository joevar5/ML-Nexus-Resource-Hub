# Animations

Every lesson animation lives here, one file per lesson, named after the lesson.

```
animations/
  agents/         GenAI Atlas · Agents track      → *.scenes.json  ("Watch it" player)
  system-design/  ML & GenAI System Design         → *.game.json    ("Design it" game)
  infra/          AI Infrastructure Engineer       → *.scenes.json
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
