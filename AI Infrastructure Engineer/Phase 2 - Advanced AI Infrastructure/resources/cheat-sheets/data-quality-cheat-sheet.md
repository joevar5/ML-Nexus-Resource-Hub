---
deck: infra/p2-data-quality.deck.json
read: 5
---

# Data Quality Cheat Sheet

Quick reference for validating ML data before it reaches training. Covers Module 05.

## Mental Model

- **Check at the door.** Every new batch is validated before anything uses it.
- **Fail loudly.** A failed check stops the pipeline and quarantines the batch.
- **Rows and batches.** Check each value *and* the batch as a whole (counts, means, distributions).
- **Watch after.** Drift checks compare live data with training data.

## The Six Dimensions

| Dimension | Question | Example check |
|---|---|---|
| Completeness | Is anything missing? | `id` never null, `price` ≥ 99% filled |
| Validity | Is it the right type, range, format? | `age` 0–120, `email` matches a pattern |
| Uniqueness | Any duplicates? | `order_id` unique |
| Consistency | Does it agree with itself? | `end_date >= start_date` |
| Timeliness | Is it fresh? | Latest `event_time` < 1 h old |
| Accuracy | Does it match reality? | Spot-check against a source of truth |

## Quick Checks with pandas

```python
df.shape                                   # rows, columns
df.dtypes
df.isna().mean().sort_values(ascending=False)    # null share per column
df.duplicated(subset=["id"]).sum()
df.describe()                              # look at min and max first
df["status"].value_counts(dropna=False)

assert df["id"].notna().all(), "null ids"
assert not df["id"].duplicated().any(), "duplicate ids"
assert df["amount"].between(0, 1_000_000).all(), "amount out of range"
assert df["event_time"].max() > pd.Timestamp.now() - pd.Timedelta("1h"), "stale data"
```

## Great Expectations

```python
import great_expectations as gx

context = gx.get_context()
batch = context.data_sources.pandas_default.read_csv("data/orders.csv")

batch.expect_column_values_to_not_be_null("order_id")
batch.expect_column_values_to_be_unique("order_id")
batch.expect_column_values_to_be_between("amount", min_value=0, max_value=1_000_000)
batch.expect_column_values_to_be_in_set("status", ["new", "paid", "shipped", "refunded"])
batch.expect_table_row_count_to_be_between(min_value=1_000, max_value=10_000_000)
batch.expect_column_mean_to_be_between("amount", min_value=20, max_value=80)
```

The API differs between GX versions. The expectation names stay the same.

| Expectation | Catches |
|---|---|
| `expect_column_to_exist` | Dropped column |
| `expect_table_columns_to_match_ordered_list` | Added, removed or reordered columns |
| `expect_column_values_to_be_of_type` | Strings where numbers should be |
| `expect_column_values_to_not_be_null` | Missing values (`mostly=0.99` for tolerance) |
| `expect_column_values_to_be_unique` | Duplicate IDs |
| `expect_compound_columns_to_be_unique` | Duplicate multi-column keys |
| `expect_column_values_to_be_between` | Out-of-range numbers |
| `expect_column_values_to_be_in_set` | Unknown categories |
| `expect_column_values_to_match_regex` | Bad formats |
| `expect_table_row_count_to_be_between` | Empty or half-loaded batches |
| `expect_column_mean_to_be_between` / `stdev` | Shifted distributions |
| `expect_column_kl_divergence_to_be_less_than` | Distribution drift vs a reference |

**Workflow:** build a suite → wrap it in a checkpoint → run the checkpoint in your pipeline → fail the task if `success` is `False` → publish Data Docs.

## Schema with pandera

```python
import pandera as pa

schema = pa.DataFrameSchema({
    "order_id": pa.Column(str, unique=True, nullable=False),
    "amount":   pa.Column(float, pa.Check.in_range(0, 1_000_000)),
    "status":   pa.Column(str, pa.Check.isin(["new", "paid", "shipped", "refunded"])),
}, strict=True)                       # strict = no unexpected columns

schema.validate(df)                   # raises on the first failure
schema.validate(df, lazy=True)        # collects every failure
```

### Schema evolution rules

| Change | Safe? |
|---|---|
| Add a nullable column with a default | ✅ Safe |
| Widen a type (int32 → int64) | ✅ Usually safe |
| Rename a column | ❌ Breaking |
| Remove a column | ❌ Breaking |
| Change a type (str → int) | ❌ Breaking |

## Drift Detection

```python
import numpy as np
from scipy.stats import ks_2samp

def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

psi(train["amount"], live["amount"])
ks_2samp(train["amount"], live["amount"])        # statistic, pvalue
```

| PSI | Meaning |
|---|---|
| < 0.1 | Stable |
| 0.1–0.2 | Moderate change, investigate |
| > 0.2 | Significant drift, consider retraining |

Use **KS** for numeric features and **chi-square** for categorical ones. With large samples, p-values flag tiny shifts, so check the effect size too.

## LLM Training Data

- **Deduplicate** exact (hash) and near (normalized text, MinHash) duplicates.
- **Split first, then dedupe across splits** so no test question appears in training.
- **Validate labels:** run every gold SQL query and drop rows that error.
- **Filter length:** drop empty, truncated or very long examples.
- **Hold out a frozen test set** and never tune on it.

## Common Gotchas

- **Nulls in disguise:** `""`, `"N/A"`, `-1`, `0`.
- **A 0-row batch passes every column check.** Always check row count.
- **Timezones:** compare timestamps in UTC.
- **Thresholds that are too tight** cause alert fatigue. Use `mostly`.
- **Validating after transformation only** hides where the bad data came from. Validate raw *and* processed data.

## See Also

- Module 05 lesson: [Data quality & validation](../../lessons/mod-05-data-pipelines/01-data-quality-validation.md)
- Great Expectations: https://docs.greatexpectations.io/
- pandera: https://pandera.readthedocs.io/
