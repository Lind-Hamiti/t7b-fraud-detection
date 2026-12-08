# Demo runbook – 9 December (T7-B part, ~4 minutes inside the 10-minute topic demo)

Both students present; each one shows the part they wrote and can answer questions on it.

## Before the lab (at home, ~10 min)

1. Start Docker Desktop.
2. `docker compose up -d mlflow` and check <http://localhost:5000> shows the experiments `t7b-fraud-paysim` and `t7b-fraud-paysim_sample`
   and the registered model `t7b-fraud-detector` (these are kept in the Docker volume `t7b-fraud_mlflow`).
3. Open in tabs: MLflow UI, `results/paysim/model_comparison.csv`, `results/paysim/pr_curves_test.png`, `contracts/README.md`.

## Live (in this order)

| # | Show | Say (one line) |
|---|---|---|
| 1 | `docker compose up` (sample run starts; Spark UI on :4040 while it runs) | "The whole environment starts with one command: Spark 3.5 + Delta + MLflow in Docker." |
| 2 | `contracts/README.md`, `contracts/t7a_to_t7b_features.md` | "Our input and output interfaces are written down; until T7-A delivers we build their tables ourselves from the same public data." |
| 3 | MLflow → experiment `t7b-fraud-paysim` → compare runs (sort by `test_pr_auc`) | "3 models × 3 imbalance strategies + a rule baseline, time-based split, all tracked." |
| 4 | `results/paysim/pr_curves_test.png`, feature importance | "PR-AUC and recall at 1 % FPR, not accuracy, because fraud is 0.13 % of the data." |
| 5 | MLflow → Models → `t7b-fraud-detector` → version tags (thresholds) | "The best model and its cost-based thresholds are registered for T7-C under the alias `champion`." |
| 6 | `results/paysim/latency.json` | "Loaded like T7-C would, one transaction is scored in a few ms, well inside the 50 ms budget." |

## If something fails live

- No network needed: images, data and MLflow state are local.
- If the sample run is slow, stop it (Ctrl+C) and show the finished runs in MLflow instead.
- Fallback with no data at all: `docker compose run --rm pipeline python -m fraud.pipeline --config config/synthetic.yaml`.
