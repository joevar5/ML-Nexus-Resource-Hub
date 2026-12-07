---
level: Beginner
read: 2
scenes: infra/mod-007-apis-web-services.scenes.json
knows:
  - basic Python: functions, dictionaries, installing packages
  - what JSON looks like
---

# APIs and Web Services

**Why this module.** A model nobody can call is useless. An API gives it an address any app can reach, a contract for what goes in and out, and a lock on the door. This module teaches you to build, secure and harden the API that will serve your model in production.

**By the end you can:**

- Explain REST: methods, URLs, headers, JSON bodies and status codes
- Build a validated, documented model API with FastAPI
- Protect it with API keys and JWT tokens
- Add rate limiting, caching, versioning and background tasks
- Build the same API in Flask and choose between the two

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-api-fundamentals-rest.md"><b>API fundamentals and REST</b><span>HTTP methods, request and response structure, status codes, RESTful design.</span></a></li>
  <li><a href="lecture-notes/02-fastapi-framework.md"><b>FastAPI framework</b><span>Routing, Pydantic models, validation and automatic <code>/docs</code>.</span></a></li>
  <li><a href="lecture-notes/03-authentication-security.md"><b>Authentication and security</b><span>API keys, JWT, OAuth2, password hashing, 401 vs 403.</span></a></li>
  <li><a href="lecture-notes/04-advanced-api-patterns.md"><b>Advanced API patterns</b><span>Versioning, rate limiting, caching, gRPC, gateways and background tasks.</span></a></li>
  <li><a href="lecture-notes/05-flask-framework.md"><b>Flask framework</b><span>Flask routing and requests, Gunicorn, and Flask vs FastAPI.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, six levels, played on a map: **Define it → Serve and secure → Protect it → Go async → Document it → Ship it**. Each level asks you to make the decisions a real API needs, and shows what breaks when you get one wrong.

<ol class="step-list">
  <li><a href="build-lab/apis-build-lab.md"><b>APIs Build Lab: from function to production ML API</b><span>Validation, auth, rate limits, CORS, background jobs, OpenAPI and production ops, one level at a time.</span><em>6 levels · ~40 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-apis-web-services.md"><b>Module quiz</b><span>Already know APIs? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

APIs is the third of four modules for **Mission 1**, after [Python](../mod-001-python-fundamentals/README.md) and [ML basics](../mod-004-ml-basics/README.md), and before [Docker](../mod-005-docker-containers/README.md). Together they prepare you for [**Simple Model API**](../../projects/project-01-simple-model-api/arena.md).
