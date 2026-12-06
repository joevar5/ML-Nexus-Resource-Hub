---
level: Beginner
read: 2
scenes: infra/mod-001-python-fundamentals.scenes.json
knows:
  - how to open a terminal and run a command
  - what a variable, a loop and a function are
---

# Python Fundamentals

**Why this module.** Python drives almost everything in AI infrastructure: serving models, automating pipelines, scripting servers and writing tests. This module teaches the production side of Python, code that runs the same on every machine, not just in a notebook.

**By the end you can:**

- Set up isolated Python environments with `venv` and pinned packages
- Write clean, typed code driven by config files
- Script files, shell commands and logs for DevOps jobs
- Use `asyncio` to handle many requests at once
- Test your code with `pytest` and a linter

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-python-environment.md"><b>Environments and isolation</b><span>Virtual environments, dependencies and reproducible setups.</span></a></li>
  <li><a href="lecture-notes/02-advanced-python.md"><b>Advanced Python and configs</b><span>Classes, type hints, decorators and config files.</span></a></li>
  <li><a href="lecture-notes/03-python-devops.md"><b>DevOps scripting</b><span>Files, shell commands, logging and system operations.</span></a></li>
  <li><a href="lecture-notes/04-async-programming.md"><b>Asynchronous operations</b><span>Run many tasks at once with <code>asyncio</code>.</span></a></li>
  <li><a href="lecture-notes/05-testing-code-quality.md"><b>Testing and code quality</b><span>Unit tests, linting and formatting.</span></a></li>
</ol>

---

## 2. Exercises

Hands-on, in your own terminal.

<ol class="step-list">
  <li><a href="exercises/exercise-01-environment-setup.md"><b>Environment setup</b><span>Create and manage isolated environments.</span></a></li>
  <li><a href="exercises/exercise-02-data-structures.md"><b>Data structures</b><span>Lists, dicts and sets for real data.</span></a></li>
  <li><a href="exercises/exercise-03-functions-modules.md"><b>Functions and modules</b><span>Organise code into reusable pieces.</span></a></li>
  <li><a href="exercises/exercise-04-file-io.md"><b>File I/O</b><span>Read and write files, JSON and YAML.</span></a></li>
  <li><a href="exercises/exercise-05-error-handling.md"><b>Error handling</b><span>Catch failures and recover safely.</span></a></li>
  <li><a href="exercises/exercise-06-async-programming.md"><b>Async programming</b><span>Concurrent requests with <code>asyncio</code>.</span></a></li>
  <li><a href="exercises/exercise-07-testing.md"><b>Unit testing</b><span>Write tests with <code>pytest</code>.</span></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/module-001-quiz.md"><b>Module quiz</b><span>Already know Python? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

Python is the first of four modules for **Mission 1**, followed by [ML basics](../mod-004-ml-basics/README.md), [APIs](../mod-007-apis-web-services/README.md) and [Docker](../mod-005-docker-containers/README.md). Together they prepare you for [**Simple Model API**](../../projects/project-01-simple-model-api/1.0-README.md).
