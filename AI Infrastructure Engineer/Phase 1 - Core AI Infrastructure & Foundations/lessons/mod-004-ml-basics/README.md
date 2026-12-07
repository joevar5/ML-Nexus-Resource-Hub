---
level: Beginner
read: 2
scenes: infra/mod-004-ml-basics.scenes.json
knows:
  - basic Python: run a script, install a package with pip
  - what a model is, in one sentence
---

# ML Basics

**Why this module.** You do not need to invent models, but you must know how to run them. This module teaches what an infrastructure engineer needs from ML: how training differs from inference, how PyTorch and TensorFlow load and run a model, and which file format to ship.

**By the end you can:**

- Explain training versus inference, and what each needs from hardware
- Load a pre-trained model in PyTorch and run it on CPU or GPU
- Save a TensorFlow model and serve it with TF Serving
- Convert a model to ONNX and run it with ONNX Runtime
- Choose a model format and prepare a model for production

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="lecture-notes/01-ml-overview.md"><b>Machine learning overview</b><span>What ML is, the workflow, training vs inference, and what it means for infrastructure.</span></a></li>
  <li><a href="lecture-notes/02-pytorch-basics.md"><b>PyTorch basics</b><span>Tensors, CPU vs GPU, loading a pre-trained model and running inference.</span></a></li>
  <li><a href="lecture-notes/03-tensorflow-basics.md"><b>TensorFlow basics</b><span>SavedModel format, running inference and TensorFlow Serving.</span></a></li>
  <li><a href="lecture-notes/04-model-formats.md"><b>Model formats and deployment preparation</b><span>ONNX, conversion, ONNX Runtime, optimisation and packaging.</span></a></li>
</ol>

---

## 2. Build Lab

One lab, five levels, played on a map: **Load it → Switch frameworks → Convert it → Generate text → Use the GPU**. Each level asks you to make the decisions real inference code needs, and shows what breaks when you get one wrong.

<ol class="step-list">
  <li><a href="build-lab/ml-basics-build-lab.md"><b>ML Basics Build Lab: from model file to fast inference</b><span>PyTorch, TensorFlow, ONNX, an LLM endpoint and GPU tuning, one level at a time.</span><em>5 levels · ~35 min</em></a></li>
</ol>

---

## 3. Check yourself

<ol class="step-list">
  <li><a href="quizzes/quiz-01-ml-basics.md"><b>Module quiz</b><span>Already know ML basics? Take this first and skip ahead if you pass.</span><em>Quiz</em></a></li>
</ol>

---

## What this module unlocks

ML basics is the second of four modules for **Mission 1**, after [Python](../mod-001-python-fundamentals/README.md) and before [APIs](../mod-007-apis-web-services/README.md) and [Docker](../mod-005-docker-containers/README.md). Together they prepare you for [**Simple Model API**](../../projects/project-01-simple-model-api/arena.md).
