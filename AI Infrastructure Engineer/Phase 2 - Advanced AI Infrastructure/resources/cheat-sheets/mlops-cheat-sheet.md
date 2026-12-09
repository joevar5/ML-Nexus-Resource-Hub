---
deck: infra/p2-mlops.deck.json
read: 6
---

# MLOps Cheat Sheet

Quick reference for MLflow tracking, the model registry, CI/CD for models and rollout strategies. Covers Module 06.

## Mental Model

- **Track** every training attempt as a run: params in, metrics out, artifacts saved.
- **Register** good models. Each registration is a new version.
- **Gate** promotion in CI: the challenger must beat the champion on the same test set.
- **Roll out** gradually and keep rollback one command away.

## Experiment Tracking

```python
import mlflow

mlflow.set_tracking_uri("http://mlflow.internal:5000")   # or MLFLOW_TRACKING_URI
mlflow.set_experiment("fraud-detection")

with mlflow.start_run(run_name="xgb-depth6") as run:
    mlflow.set_tags({"git_sha": GIT_SHA, "data_version": "2026-12-01"})
    mlflow.log_params({"max_depth": 6, "lr": 0.1, "n_estimators": 400})
    for epoch, loss in enumerate(losses):
        mlflow.log_metric("val_loss", loss, step=epoch)
    mlflow.log_metrics({"val_auc": 0.94, "val_f1": 0.81})
    mlflow.log_artifact("plots/confusion.png")
    mlflow.log_dict(config, "config.json")
    mlflow.xgboost.log_model(model, "model", registered_model_name="fraud")
```

| Call | Logs |
|---|---|
| `log_param` / `log_params` | Settings (immutable per run) |
| `log_metric(..., step=)` / `log_metrics` | Numbers, over steps |
| `set_tag` / `set_tags` | Searchable metadata (git SHA, data version) |
| `log_artifact` / `log_dict` / `log_figure` / `log_text` | Files |
| `<flavor>.log_model` | Model + environment + signature |
| `mlflow.autolog()` | All of the above for supported libraries |

```python
best = mlflow.search_runs(
    experiment_names=["fraud-detection"],
    filter_string="metrics.val_auc > 0.9 and tags.data_version = '2026-12-01'",
    order_by=["metrics.val_auc DESC"], max_results=5)
```

## Model Registry

```python
from mlflow import MlflowClient
client = MlflowClient()

mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", "fraud")
client.set_registered_model_alias("fraud", "challenger", mv.version)
# after the gate passes
client.set_registered_model_alias("fraud", "champion", mv.version)

model = mlflow.pyfunc.load_model("models:/fraud@champion")   # current pick
model = mlflow.pyfunc.load_model("models:/fraud/7")          # fixed version
client.get_model_version_by_alias("fraud", "champion")
```

| URI | Points at |
|---|---|
| `runs:/<run_id>/model` | A model inside one run |
| `models:/fraud/7` | Version 7, always |
| `models:/fraud@champion` | Whatever version the alias names now |
| `models:/fraud/Production` | Stage-based (older MLflow; deprecated since 2.9) |

## CI/CD for Models

| Stage | Checks |
|---|---|
| Code | Lint, unit tests, type checks |
| Data | Schema, nulls, ranges, row count, drift vs reference |
| Train | Reproducible: pinned data version, seed, git SHA tag |
| Model | Beats champion on frozen test set by a margin; no slice regresses |
| Perf | p95 latency and memory under budget |
| Deploy | Canary, automated rollback on error/latency SLO breach |

```yaml
# .github/workflows/train.yml
on:
  push:
    paths: ["src/**", "data/**", "configs/**"]
jobs:
  train-and-gate:
    runs-on: ubuntu-latest
    env:
      MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements.txt
      - run: pytest tests/data tests/unit
      - run: python train.py --register
      - run: python gate.py --model fraud --min-gain 0.005   # exits 1 if challenger loses
```

## Serving Patterns

| Pattern | Latency | Use when |
|---|---|---|
| Real-time REST (FastAPI) | ms | User-facing predictions |
| gRPC | lower ms | Service-to-service, high volume |
| Batch (Spark / Airflow) | hours | Scores for reports, emails, nightly jobs |
| Streaming (Kafka consumer) | seconds | Event-driven scoring |
| Multi-model router | ms | Many models or tenants behind one API |

```bash
mlflow models serve -m "models:/fraud@champion" -p 5001 --env-manager local
curl -X POST localhost:5001/invocations -H 'Content-Type: application/json' \
  -d '{"dataframe_records": [{"amount": 120.5, "country": "US"}]}'
mlflow models build-docker -m "models:/fraud/7" -n fraud:7
```

## Rollout Strategies

| Strategy | How | Risk | Cost |
|---|---|---|---|
| Shadow | Copy traffic to new model, discard answers | None to users | Double compute |
| Canary | 5% → 25% → 100% while metrics hold | Small slice | Low |
| Blue-green | Two environments, flip the router | All at once, instant rollback | Double while both run |
| A/B test | Random split, measure business metric | Split share | Needs time for significance |

## MLflow Server

```bash
mlflow server \
  --backend-store-uri postgresql://mlflow:***@db:5432/mlflow \
  --artifacts-destination s3://ml-mlflow-artifacts \
  --host 0.0.0.0 --port 5000
```

## Common Gotchas

- **No git SHA or data version tag** means you can't reproduce the run.
- **Comparing on different test sets** makes the gate meaningless. Freeze the test set.
- **Logging metrics without `step`** gives you a dot, not a curve.
- **Local `./mlruns` on a laptop** isn't shared. Use a server with a DB and a bucket.
- **Stages are deprecated.** Use aliases in new code.
- **Better on average, worse on a slice.** Always check slice metrics.

## See Also

- Module 06 lessons: [Tracking](../../lessons/mod-06-mlops/01-mlflow-experiment-tracking.md) · [Registry](../../lessons/mod-06-mlops/02-model-registry-versioning.md) · [CI/CD](../../lessons/mod-06-mlops/03-cicd-ml-models.md) · [Deployment](../../lessons/mod-06-mlops/04-model-deployment-strategies.md)
- MLflow docs: https://mlflow.org/docs/latest/
