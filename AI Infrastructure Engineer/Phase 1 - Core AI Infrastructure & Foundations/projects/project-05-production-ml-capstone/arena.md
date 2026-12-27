---
arena: infra/project-05.arena.json
level: Advanced
---

# Capstone Arena: Production-Ready ML System

## Now run it for real

The Arena taught you the decisions. Its numbers are examples. Do the work once yourself, and you have something of your own to show in an interview.

**You need:** a laptop and a local cluster for most of it. The Terraform part needs a cloud account, and an EKS cluster costs money for every hour it runs, so destroy it the same day.

1. Read the [brief](brief/5.0-README.md) and follow the [run guide](brief/5.3-how-to-execute-and-deploy.md).
2. Join Projects 1 to 4 on your local cluster first.
3. Write the end-to-end tests in `tests/integration/`. They show as skipped until you do.
4. Turn the workflow files in `cicd/` into a real pipeline that builds, tests and scans.
5. Break a release on purpose, and let the pipeline stop it.
6. Optional: create the cloud version with Terraform, take screenshots, then run `terraform destroy`.

### Your results

Copy this table into your own README. Fill it only with numbers you measured, and say which machine you used.

| What you measured | Your number |
|---|---|
| End-to-end tests written and passing |  |
| Time from `git push` to running in staging |  |
| Time to roll back a bad release |  |
| Cloud cost, if you used one |  |
