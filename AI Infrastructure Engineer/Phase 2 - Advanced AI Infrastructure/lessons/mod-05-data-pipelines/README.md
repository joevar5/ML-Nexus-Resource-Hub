---
level: Intermediate
read: 2
scenes: infra/mod-05-data-pipelines.scenes.json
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

## 2. Build Lab

One lab, 3 levels, played on a map: **Catch bad data → Gate the pipeline → Watch it over time**. Each mission is a real decision: a wrong answer plays out what breaks, the right one builds the system.

<ol class="step-list">
  <li><a href="build-lab/p2-data-quality-build-lab.md"><b>Data Quality Build Lab: Stop Bad Data at the Door</b><span>Great Expectations suites, tolerances, quarantine gates, severity levels, schema contracts, drift and freshness.</span><em>3 levels · ~30 min</em></a></li>
</ol>

---

## Keep open while you work

- [Resources](resources.md): docs, tools and articles to go deeper.

## What this module unlocks

This module feeds Mission 2: [**Project 102: Text-to-SQL Fine-Tuning**](../../projects/project-102-text-to-sql-finetuning/README.md), where you fine-tune a model to write safe SQL and prove it beats the base model.
