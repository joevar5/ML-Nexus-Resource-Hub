---
arena: infra/project-04.arena.json
level: Intermediate
---

# Project 4 Arena: Monitoring & Alerting

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop with Docker and about 8 GB of free memory, because Elasticsearch is hungry.

1. Read the [brief](brief/4.0-README.md) and follow the [run guide](brief/4.3-how-to-execute-this-solution.md).
2. Fill in the TODOs in `src/`, then in the Prometheus and Alertmanager files.
3. Write the tests in `tests/test_metrics.py`. They show as skipped until you do.
4. Stop the API on purpose and time how long the alert takes to reach you.
5. Follow your own [runbook](runbooks/README.md) to fix it, and correct the step that was wrong.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| What you measured | Your number |
|---|---|
| Tests written and passing |  |
| Time from failure to alert |  |
| Time from alert to fix |  |
| Alerts that fired without a real problem |  |
