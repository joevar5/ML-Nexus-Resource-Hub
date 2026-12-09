---
level: Intermediate
read: 2
knows:
  - Python and pandas
  - basic SQL (Phase 1)
---

# Data Quality

**Why this module.** A fine-tuned model learns whatever is in its data, mistakes included. Duplicate questions leak into the test set and wrong SQL labels teach wrong SQL. This module covers checking data automatically before it ever reaches training.

**By the end you can:**

- Write data checks (schema, ranges, nulls, uniqueness) as code
- Run them with Great Expectations and read the report
- Handle schema changes without breaking the pipeline
- Decide what to do when a check fails: block, quarantine or alert

---

## 1. Lessons

Read these in order. Each one is split into short sections, so you see one idea at a time.

<ol class="step-list">
  <li><a href="01-data-quality-validation.md"><b>Data quality and validation</b><span>Validation frameworks, Great Expectations, schema evolution, monitoring and handling bad data.</span></a></li>
</ol>

---

## 2. Guided labs

Short, step-by-step runs. Do each one right after the lesson it builds on.

<ol class="step-list">
  <li><a href="labs/lab-01-data-quality.md"><b>Validate data with Great Expectations</b><span>Write a suite of checks and fail a bad batch.</span><em>After lesson 1</em></a></li>
</ol>

---

## 3. Exercises

Bigger builds with less hand-holding. Pick the ones that match your project.

<ol class="step-list">
  <li><a href="exercises/exercise-01-data-quality-great-expectations/README.md"><b>Data quality with Great Expectations</b><span>A full validation pipeline with reports and alerts.</span><em>After the lab</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 2: [**Project 102: Text-to-SQL Fine-Tuning**](../../projects/project-102-text-to-sql-finetuning/README.md), where you fine-tune a model to write safe SQL and prove it beats the base model.
