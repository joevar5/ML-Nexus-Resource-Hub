---
sim: infra/project-01-arena.sim.json
arena: NexusAI's mobile team needs image tagging by next week. Boot the API, load the model, survive launch day.
level: Beginner to Intermediate
---

# Project 1 Arena

**What you ship.** A FastAPI service that loads ResNet-50 once, takes an image on `POST /predict` and returns the top 5 labels, with `/health` and `/info`, packaged in a Docker container. Each Arena level is one milestone: play it, then build it for real in `src/`.

## Build it for real

```bash
cd src
python3 -m venv venv && source venv/bin/activate
pip install -r requirement.txt
uvicorn app:app --host 0.0.0.0 --port 5000 --reload
curl http://localhost:5000/health     # in a second terminal
```

The files in `src/` are stubs with `TODO` comments: `app.py` (routes), `model_loader.py` (model and preprocessing), `config.py` (settings from env vars). You add the `Dockerfile`, `.dockerignore`, `.env.example` and `tests/`. The Arena's file panel shows where each one ends up.

## Grade yourself

Score your work with the [Project 1 rubric](../../assessments/rubrics/project-rubrics.md): functionality 40, code quality 25, documentation 20, best practices 15. **75% passes.**

**Finished?** Mission 1 is complete. In Mission 2 you add metrics, dashboards and alerts to this same service, starting with [Linux essentials](../../lessons/mod-002-linux-essentials/README.md).
