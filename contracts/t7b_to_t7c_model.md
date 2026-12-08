# Contract v1: T7-B → T7-C — fraud model and decision thresholds

**Producer:** T7-B (models) · **Consumer:** T7-C (real-time scoring service, analyst feedback)
**Status:** v1 proposed by T7-B on 2026-12-08 · **Concrete values of the current model:** `results/handoff.json`

## 1. What is delivered

| Item | Value |
|---|---|
| Registry | MLflow model registry (tracking server `http://<mlflow-host>:5000`) |
| Model name | `t7b-fraud-detector` |
| Alias to serve | `champion` → `models:/t7b-fraud-detector@champion` |
| Flavour | MLflow `pyfunc` (pure Python, no Spark needed at serving time) |
| Model version tags | `threshold_review`, `threshold_block`, `feature_version`, `val_pr_auc`, `test_pr_auc`, `test_recall_at_1pct_fpr`, `trained_on` |

## 2. Input

A pandas DataFrame with one row per transaction and exactly the feature columns listed in
`schemas/features_v1.json` (`feature_columns`), as double. Extra columns are ignored; missing
columns raise an error. The MLflow model signature enforces this.

## 3. Output

A pandas DataFrame with:

| Column | Type | Meaning |
|---|---|---|
| `fraud_score` | double in [0, 1] | estimated fraud probability (corrected for undersampling when used) |
| `decision` | string | `approve` if score < `threshold_review`; `review` if `threshold_review` ≤ score < `threshold_block`; `block` if score ≥ `threshold_block` |

## 4. How the thresholds are chosen

- `threshold_review` minimises the **expected cost** on the validation period:
  `cost = c_review × (number of alerts) + Σ amount of missed frauds`, with `c_review` from
  `config/*.yaml` (default 10 currency units per reviewed alert).
- `threshold_block` is the lowest score whose precision on the validation period is ≥ 0.95, so
  automatic blocks are almost always real fraud.
- Both thresholds are re-chosen every time a new model version is registered.

## 5. Guarantees (producer)

- Every registered version was trained on the past and tested on a later period (time-based
  split), and its test metrics are tags on the version.
- Single-transaction scoring latency of the pyfunc model is measured by T7-B
  (`results/latency_*.json`) and must leave room for T7-C's 50 ms budget.
- A new `champion` is announced by moving the alias; T7-C can roll back by pointing the alias to
  the previous version.

## 6. Feedback from T7-C to T7-B (planned v2)

Analyst decisions (`txn_id`, `analyst_label`, `decided_at`) stored by T7-C in a Delta table
`feedback` are used by T7-B as extra labels in retraining.
