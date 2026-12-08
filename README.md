# T7-B · Detecting Fraud at Scale: Imbalanced Classification with Spark MLlib and Gradient Boosting

Big Data and Cloud Computing, MSc Data Science & AI, course project 2026/27 · Topic 7 (real-time fraud detection), sub-topic **B (analyse and model)**.
Group: Arlind Hamiti, Arvin Braho.

**Goal:** train models that find rare fraud with few false alarms, and hand the best model and its decision thresholds to T7-C (scoring service).

```
 public data (PaySim, ULB)          T7-A stand-in (this repo)                 T7-B (this repo)                         T7-C
 ───────────────────────►  ingest.py ─► Delta `transactions` ─► features.py ─► Delta `features` ─► dataset.py (time split)
                                                                                     │
                                         train.py: Spark LR · Spark GBT · LightGBM × {none, class weights, undersampling}
                                                                                     │   MLflow tracking (params, metrics, curves)
                                         register.py: best servable model + thresholds ─► MLflow registry
                                                                                     │   models:/t7b-fraud-detector@champion ──► scoring service
                                         score_demo.py: loads the model like T7-C, measures latency (stand-in for T7-C)
```

## Quick start (one command)

Requirements: Docker Desktop (8 GB RAM for Docker is enough), ~2 GB disk.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_data.ps1   # once: PaySim + ULB from Kaggle (public, no login)
docker compose up --build                                            # MLflow + full pipeline on the PaySim sample
```

- MLflow UI (experiments, runs, model registry): <http://localhost:5000>
- Spark UI while the pipeline runs: <http://localhost:4040>
- Results (tables, figures, measurements): `results/<config>/`

Other runs:

```powershell
$env:PIPELINE_CONFIG="config/paysim.yaml"; docker compose up            # full PaySim, 6.36M transactions
docker compose run --rm pipeline python -m fraud.pipeline --config config/synthetic.yaml   # no download needed
docker compose run --rm pipeline python -m fraud.pipeline --config config/paysim.yaml --stages train,register,score
docker compose run --rm --no-deps pipeline pytest -q tests              # unit tests
```

## Pipeline stages

| Stage | Code | Output |
|---|---|---|
| `generate` (synthetic only) | `src/fraud/datagen/synthetic.py` | PaySim-format CSV |
| `ingest` (T7-A stand-in) | `src/fraud/ingest.py` | Delta `transactions` (contract v1): event time, delayed labels, quality checks |
| `features` (T7-A stand-in) | `src/fraud/features.py` | Delta `features`: 36 point-in-time features, payer and receiver sliding windows (1 h / 24 h / 7 d) |
| `datasets` | `src/fraud/dataset.py` | time-based train / validation / test / shifted sets, gap = label delay |
| `train` | `src/fraud/train.py` | 3 models × 3 imbalance strategies + rule baseline, all in MLflow |
| `register` | `src/fraud/register.py` | best servable model → `models:/t7b-fraud-detector@champion`, `results/<config>/handoff.json` |
| `score` | `src/fraud/score_demo.py` | single-transaction latency and batch throughput, `results/<config>/latency.json` |

## Method in short

- **Time-based split** (train on the past, test on the future). PaySim covers 31 days: train days 0–9, *gap* days 10–12
  (labels arrive up to 3 days late, so the newest days cannot be used for training), validation days 13–14, test days 15–16.
  Days 17–30 are reported separately as a **shifted period**: PaySim's legitimate volume drops by ~95 % there while fraud stays constant.
- **Class imbalance** (0.13 % fraud): no correction, class weights (positive weight = #neg/#pos), and undersampling of
  legitimate rows (5 % kept). Scores are mapped back to the true prior with the correction of Dal Pozzolo et al. (2015).
- **Thresholds by expected cost**, chosen on validation only: `cost = 10 × alerts + Σ amount of missed fraud` →
  `threshold_review`; `threshold_block` = lowest score with ≥ 95 % precision. Decision: approve / review / block.
- **Metrics:** PR-AUC (average precision), ROC-AUC, recall at 1 % FPR, cost savings vs. approving everything, error analysis by type and amount.
- **Baseline:** PaySim's own rule (flag TRANSFER > 200 000).

## First results (full PaySim, 8 December 2026)

Laptop with 14 hardware threads, Docker (7.5 GB), Spark local mode. Details: `results/paysim/`.

| Step | Result |
|---|---|
| Ingest 6 362 620 rows → Delta | 30.2 s (210 k rows/s) |
| 36 point-in-time features → Delta | 78.8 s (81 k rows/s) |
| Whole pipeline incl. 13 training runs | 881 s |
| Champion: LightGBM + undersampling | test PR-AUC 1.000, recall 99.7 %, precision 100 % (570 alerts, 572 frauds) |
| Same model without balance features | test PR-AUC 0.416, recall at 1 % FPR 0.76 |
| Scoring one transaction (pyfunc) | p50 1.4 ms, p95 3.0 ms |

PaySim's balance columns almost reveal the label (a simulator artefact), so the runs without them are the realistic estimate.
Full table: `results/paysim/model_comparison.csv`; PR curves: `results/paysim/pr_curves_test.png`.

## Working independently of T7-A and T7-C

The course rules let sub-topic B work on "a sample or a synthetic stand-in built from the contract" and grade a group
on its own part when its interfaces were ready on time. So this repo:

1. writes both interfaces down in [`contracts/`](contracts/) (input from T7-A, output to T7-C, machine-readable schemas);
2. builds T7-A's tables itself from the same public data (`ingest.py`, `features.py`); switching to T7-A's real tables means changing `lake_path` in the config;
3. delivers the model through the MLflow registry exactly as the T7-C contract says, and tests that delivery with `score_demo.py`.

## Repository layout

```
config/          run configurations (paysim.yaml, paysim_sample.yaml, synthetic.yaml)
contracts/       data contracts with T7-A and T7-C (+ JSON schemas)
docker/          Dockerfile (Python 3.11, Java 17, Spark 3.5.3, Delta 3.2.1, LightGBM 4.5, MLflow 2.17)
reports/         progress report (9 Dec) and final report
results/         measurements, comparison tables, figures, handoff.json (small files, committed)
scripts/         data download
src/fraud/       pipeline code
tests/           unit tests (metrics, point-in-time features, split)
```

## Data and licences

PaySim (CC BY-SA 4.0) and ULB credit card fraud (ODbL), both public on Kaggle; see [`data/README.md`](data/README.md). No personal data.

## AI tool use

Claude Code (Anthropic) was used to help write code, configuration and report drafts. All results come from running the code in this repository.
