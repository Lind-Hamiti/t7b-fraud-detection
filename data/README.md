# Data (not in git)

Run `scripts/download_data.ps1` (Windows) or `scripts/download_data.sh` (Linux/macOS) to fill `data/raw/`:

| Data set | Source | Licence | Size | Used for |
|---|---|---|---|---|
| PaySim synthetic mobile money (Lopez-Rojas et al., 2016) | Kaggle `ealaxi/paysim1` | CC BY-SA 4.0 | 6 362 620 rows, 8 213 frauds, 494 MB | main data set |
| Credit card fraud, ULB (Dal Pozzolo et al., 2015) | Kaggle `mlg-ulb/creditcardfraud` | ODbL | 284 807 rows, 492 frauds, 151 MB | second data set (planned) |
| IEEE-CIS Fraud Detection | Kaggle competition | competition rules | 590 540 rows | optional, needs Kaggle rules accepted |

Delta tables and training sets are written to the Docker volume `t7b-fraud_lake` (mounted at `/data/lake`).
`config/synthetic.yaml` needs no download: it generates a PaySim-format stand-in.
