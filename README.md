# InfraDojo: A Hands-On Path to AI Infrastructure

[![Learn with Claude](https://img.shields.io/badge/Learn_with-AI_Skill-ffb224?logo=anthropic&logoColor=black)](#learn-inside-your-ai-agent)

Welcome to **InfraDojo**—a curated, open-source repository designed to help you survive and thrive in the wild worlds of Machine Learning, MLOps, and Generative AI.

Most ML resources out there are either purely theoretical (which won't help you when your Kubernetes pod is in a crash loop at 3 AM) or locked behind absurd paywalls. I built this repo by collaborating with AI assistants and burning real API tokens to synthesize, structure, and share deep infrastructure knowledge.

Think of this as a premium, hands‑on path to building true production confidence (without breaking your cloud budget).

---

## Learn inside your AI agent

InfraDojo ships as an **agent skill**: a tutor that always uses the latest lessons from [the website](https://infradojo.joel-varghese.top/). It teaches you from these lessons step by step, quizzes you, builds study plans, and walks you through the labs on your own machine.

**Claude Code:** one command:

```
/plugin install infradojo --marketplace joevar5/ML-Nexus-Resource-Hub
```

On older versions, run `/plugin marketplace add joevar5/ML-Nexus-Resource-Hub`, then `/plugin install infradojo@infradojo`.

**Codex:** run this, then restart Codex:

```
curl -sL https://infradojo.joel-varghese.top/plugin/dist/infradojo-skill.zip -o /tmp/infradojo.zip && unzip -oq /tmp/infradojo.zip -d ~/.codex/skills
```

**IBM Bob:** same, into Bob's skills folder, then check *Settings → Skills*:

```
curl -sL https://infradojo.joel-varghese.top/plugin/dist/infradojo-skill.zip -o /tmp/infradojo.zip && unzip -oq /tmp/infradojo.zip -d ~/.bob/skills
```

**Other agents:** copy [`plugin/infradojo/skills/infradojo`](./plugin/infradojo/skills/infradojo) into any agent that reads `SKILL.md` files.

Then try *"teach me the KV cache"*, *"quiz me on Kubernetes"*, *"make me a 4-week MLOps plan"*, or `/infradojo:start`.

---

## What's Inside the Hub?

Here is the actual structure of what you'll find as you explore:

### 1. [AI Infrastructure Engineer](./AI%20Infrastructure%20Engineer)

My flagship curriculum designed to turn you into the backbone of any AI team. Because let's face it: training a model is cool, but keeping it running for millions of users without it bursting into flames is where the magic happens.
* **Phase 1 (Foundations)**: Hand‑crafted modules covering Python DevOps, Linux Essentials, Docker, Kubernetes, Web APIs (FastAPI/Flask), Databases (SQL/SQLAlchemy), and Observability (Prometheus/Grafana).
* **Phase 2 (Advanced)**: Provisioning GPU clusters, multi‑cloud setups, and distributed training configurations (coming soon!).
* *Includes: Interactive exercises, quiz modules, and project blueprints.*

### 2. [ML and GenAI System Design](./ML%20and%20GenAI%20System%20Design)
System Design is the difference between "It works on my local machine" and "It scales dynamically to 100M users." This folder houses deep‑dives and indexes covering:
* Recommendation & Personalization Systems.
* Search & Retrieval (RAG architectures, vector databases).
* Ranking, Predictions, Trust & Safety, and computer‑vision pipelines.

### 3. [ML and GenAI Projects](http://infradojo.joel-varghese.top/#projects)
Real‑world, end‑to‑end projects. No toy datasets, no hello‑world models. Check out projects like **RecommedX** to see production‑ready implementations.

### 4. [Research Paper Analysis](http://infradojo.joel-varghese.top/#papers)
Summaries and breakdowns of cutting‑edge research. I read the math‑heavy papers so you don't have to fall asleep on page 12 of a LaTeX PDF.

---
## License

This project is licensed under the MIT License.