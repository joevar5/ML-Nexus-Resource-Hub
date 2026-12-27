---
arena: infra/project-01.arena.json
level: Beginner to Intermediate
---

# Project 1 Arena: Simple Model API

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop with Python and Docker. No GPU, no cloud account.

1. Read the [brief](brief/1.0-README.md) and the [requirements](brief/1.1-requirements.md).
2. Start the stub: `python app.py` in `src/`. `/health` already answers.
3. Fill in the TODOs in `src/model_loader.py`, then in `src/app.py`.
4. Send it a photo, a text file, an empty file and a huge file. Each one should get a clear answer.
5. Write a `Dockerfile` and check that the container gives the same answers.
6. Compare with the [reference solution](solution/README.md).

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| What you measured | Your number |
|---|---|
| Median and p95 time for one `/predict` call |  |
| Image size, before and after you trimmed it |  |
| What happens when you send a text file |  |
