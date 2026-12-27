---
arena: infra/project-03.arena.json
level: Intermediate
---

# Project 3 Arena: ML Pipeline & Tracking

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop with Docker and about 8 GB of free memory, because Airflow, MLflow and Postgres run together.

1. Read the [brief](brief/3.0-README.md) and follow the [run guide](brief/3.3-how-to-execute-this-solution-and-run-pipeline.md).
2. Fill in the TODOs in `src/`, one stage at a time: ingest, preprocess, train, evaluate.
3. Run the tests after each stage. They skip or fail until that stage works.
4. Run the whole pipeline from Airflow, twice, with different settings.
5. Find the better run in MLflow, and rebuild its exact data with DVC.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| What you measured | Your number |
|---|---|
| Tests passing |  |
| Accuracy of run 1 and run 2 |  |
| Time for one full pipeline run |  |
| Could you rebuild run 1 exactly? How do you know? |  |
