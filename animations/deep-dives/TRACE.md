# Deep Dives trace files

Each `<id>.trace.json` here is one code trace on `#deep-dives/<id>`. The list of topics lives in `LAYERS` in `js/deep-dives.js`: 4 tracks of 7, numbered 01–28 in order (a new topic needs a track, a `tag` and a line drawing in `ICONS`, 86×50; the validator checks it). Run `npm run check:animations` after any edit, and bump `DATA_V` in `js/deep-dives.js` so browsers refetch.

```jsonc
{
  "title": "Inside X: …", "hook": "The question the trace answers", "minutes": 11,
  "brief": { "learn": ["3–4 plain outcomes"], "scenario": "One concrete story the page follows, **bold** key terms",
             "cast": [{ "node": "<node id>", "text": "What this box is, in one line" }] },   // one cast entry per node
  "source": { "label": "…", "date": "2025", "link": "https://…" },   // main source
  "extra":  [ { "label", "date", "link" } ],                          // optional, more sources
  "papers": [ { "title", "link" } ],                                  // optional, "Read before" chips
  "repo": "owner/name", "ref": "v1.2.3",   // pin a tag or commit from around the source's date
  "note": "What is simplified, and where the numbers come from",
  "height": 500,                            // optional diagram height (viewBox is 640 × height)
  "nodes": { "id": { "x": 20, "y": 30, "label": "…", "sub": "…", "z": 0 } },  // 140×56 boxes; z = zoom level 0–2
  "edges": [ ["from", "to"] ],
  "stops": [ {
    "title": "…", "file": "path/in/repo.py",
    "repo": "other/repo", "ref": "…",       // optional: this stop quotes a different repo
    "on": ["node ids lit"], "flow": [["a", "b"]],   // each flow must be an edge
    "zoom": 0, "code": "…", "hl": [1, 3],    // hl = 1-based highlighted lines
    "cap": "One-line caption (**bold** ok)", "why": "Why it matters",
    "check": { "q": "…", "options": ["…", "…", "…"], "answer": 1, "why": "…" }
  } ],                                      // at least 4 stops
  "result": { "cap": "…", "takeaways": ["…"], "production": ["…"], "avoid": ["…"] },
  "instrument": { /* same schema as a core panel's "math": intro, formula, legend, inputs, values, bars, verdict, note */ }
}
```

Rules: "Open the real file" links go to `github.com/<repo>/blob/<ref>/<file>`, so check that the file exists at that ref. When an excerpt is paraphrased or illustrative rather than quoted, say so in `note`. ML topics use 2025–26 sources. Core concepts may cite older canonical ones.
