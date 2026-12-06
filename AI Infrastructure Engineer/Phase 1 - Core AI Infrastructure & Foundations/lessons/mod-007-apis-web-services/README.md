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

## 2. Exercises

Hands-on, in your own terminal.

<ol class="step-list">
  <li><a href="exercises/exercise-01-basic-rest-api.md"><b>Basic REST API</b><span>Build your first set of REST endpoints.</span></a></li>
  <li><a href="exercises/exercise-02-model-serving-api.md"><b>Model serving API with authentication</b><span>Serve a model behind an API key.</span></a></li>
  <li><a href="exercises/exercise-03-rate-limiting-cors.md"><b>Rate limiting and CORS</b><span>Limit abusive clients and control which sites may call you.</span></a></li>
  <li><a href="exercises/exercise-04-background-tasks-async.md"><b>Background tasks and async</b><span>Move slow work out of the request.</span></a></li>
  <li><a href="exercises/exercise-05-api-documentation.md"><b>API documentation and OpenAPI</b><span>Make your API easy for others to use.</span></a></li>
  <li><a href="exercises/exercise-06-production-ml-api.md"><b>Production-ready ML API</b><span>Put it all together into one service.</span></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-apis-web-services.md"><b>Module quiz</b><span>Already know APIs? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

APIs is the third of four modules for **Mission 1**, after [Python](../mod-001-python-fundamentals/README.md) and [ML basics](../mod-004-ml-basics/README.md), and before [Docker](../mod-005-docker-containers/README.md). Together they prepare you for [**Simple Model API**](../../projects/project-01-simple-model-api/1.0-README.md).
