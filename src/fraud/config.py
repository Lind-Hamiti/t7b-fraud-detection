"""Configuration loading and the feature list from the data contract."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

APP_ROOT = Path(os.environ.get("APP_ROOT", "/app"))
CONTRACTS_DIR = APP_ROOT / "contracts"
RESULTS_DIR = APP_ROOT / "results"

DEFAULTS: dict = {
    "name": "run",
    "dataset": "paysim",                  # paysim | synthetic
    "raw_path": "/data/raw/paysim/PS_20174392719_1491204439457_log.csv",
    "lake_path": "/data/lake/paysim",
    "sample_pct": 100,                    # keep all txns of this % of receivers (hash), 100 = all
    "base_time": "2026-01-01 00:00:00",   # UTC time of PaySim step 1
    "fraud_label_delay_days": [1, 3],
    "legit_label_delay_days": 3,
    "split": {                            # [start_day, end_day) since base_time
        "train_days": [0, 10],
        "val_days": [13, 15],             # days 10-12: gap = maximum label delay
        "test_days": [15, 17],
        "shifted_days": [17, 31],         # PaySim artefact: legit volume drops ~95% after day 16
    },
    "spark": {
        "shuffle_partitions": 200,
        "driver_memory": os.environ.get("SPARK_DRIVER_MEMORY", "4g"),
    },
    "cost": {"review_cost": 10.0, "block_min_precision": 0.95},
    "experiments": {
        "models": ["spark_lr", "spark_gbt", "lightgbm"],
        "strategies": ["none", "class_weight", "undersample"],
        "undersample_neg_fraction": 0.05,  # keep 5% of legitimate training rows
        # PaySim's balance columns nearly reveal the label (simulator artefact), so we also measure
        # models without them: an honest estimate for real data, where balances behave normally
        "ablations": [
            {"name": "no_balances", "model": "lightgbm", "strategy": "undersample", "drop_groups": ["balances"]},
            {"name": "no_balances", "model": "spark_gbt", "strategy": "undersample", "drop_groups": ["balances"]},
            {"name": "windows_only", "model": "lightgbm", "strategy": "undersample",
             "drop_groups": ["balances", "transaction"]},
        ],
        "seed": 42,
        "spark_gbt": {"maxIter": 60, "maxDepth": 5, "stepSize": 0.1, "subsamplingRate": 0.8},
        "spark_lr": {"maxIter": 100, "regParam": 0.001, "elasticNetParam": 0.0},
        # num_threads capped: on this 14-thread laptop (WSL2) 14 threads ran ~180x slower than 8
        "lightgbm": {"num_threads": 8, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 50,
                     "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
                     "num_boost_round": 1000, "early_stopping_rounds": 50},
    },
    "registry": {"model_name": "t7b-fraud-detector", "alias": "champion",
                 "servable_models": ["lightgbm"]},
    "score_demo": {"n_single": 2000},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = APP_ROOT / p
    with open(p, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, user)
    cfg["config_path"] = str(p)
    return cfg


def feature_schema() -> dict:
    with open(CONTRACTS_DIR / "schemas" / "features_v1.json", encoding="utf-8") as f:
        return json.load(f)


def feature_columns() -> list[str]:
    return list(feature_schema()["feature_columns"])


def results_dir(cfg: dict) -> Path:
    d = RESULTS_DIR / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d
