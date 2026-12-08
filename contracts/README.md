# Data contracts – Topic 7 (Real-time fraud detection)

Every interface between two sub-topics is written down here (course rule, Section 2).
A contract changes only through a pull request approved by both groups it connects.

| Contract | From → To | Status | Owner |
|---|---|---|---|
| [`t7a_to_t7b_features.md`](t7a_to_t7b_features.md) | T7-A (stream + feature pipeline) → T7-B (models) | **v1 proposed by T7-B**, awaiting T7-A approval | T7-A (producer) |
| [`t7b_to_t7c_model.md`](t7b_to_t7c_model.md) | T7-B (models) → T7-C (scoring service) | **v1 proposed by T7-B**, awaiting T7-C approval | T7-B (producer) |
| [`schemas/transactions_v1.json`](schemas/transactions_v1.json) | machine-readable schema of the transaction table | v1 | T7-A |
| [`schemas/features_v1.json`](schemas/features_v1.json) | machine-readable schema of the feature table (also the model input) | v1 | T7-A / T7-B |

## How T7-B works without waiting (course rule "No waiting")

Until T7-A delivers its Delta feature tables, T7-B runs a **stand-in** that builds exactly the
tables described in `t7a_to_t7b_features.md` from the same public data sets
(`src/fraud/ingest.py` and `src/fraud/features.py`). Switching to T7-A's real tables is a
one-line change of `lake_path` / table names in `config/*.yaml`; the training code reads only
the contract columns.

Until T7-C exists, `src/fraud/score_demo.py` plays the role of the scoring service: it loads
the registered model exactly as described in `t7b_to_t7c_model.md` and measures single
transaction latency.

## Change log

| Version | Date | Change | Approved by |
|---|---|---|---|
| v1 | 2026-12-08 | First version, written by T7-B from the course specification | T7-B (T7-A, T7-C pending) |
