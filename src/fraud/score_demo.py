"""Stand-in for T7-C: load the champion model exactly as the contract says and measure latency.

Shows that the handoff works without T7-C and that one transaction is scored well within the
50 ms budget of T7-C's service.
"""
from __future__ import annotations

import json
import time

import mlflow.pyfunc
import numpy as np
import pyarrow.parquet as pq

from .config import feature_columns, results_dir


def run(cfg: dict) -> dict:
    name, alias = cfg["registry"]["model_name"], cfg["registry"]["alias"]
    uri = f"models:/{name}@{alias}"
    t0 = time.time()
    model = mlflow.pyfunc.load_model(uri)
    load_s = time.time() - t0

    feats = feature_columns()
    test = pq.read_table(f"{cfg['lake_path']}/datasets/test", columns=feats + ["label"]).to_pandas()
    n = min(int(cfg["score_demo"]["n_single"]), len(test))
    sample = test.sample(n=n, random_state=7)

    model.predict(sample[feats].head(1))        # warm-up
    lat = []
    for i in range(n):
        t = time.perf_counter()
        model.predict(sample[feats].iloc[i:i + 1])
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.asarray(lat)

    t = time.perf_counter()
    out = model.predict(test[feats])
    batch_s = time.perf_counter() - t
    decisions = out["decision"].value_counts().to_dict()
    frauds_by_decision = out.loc[test["label"].values == 1, "decision"].value_counts().to_dict()

    res = {
        "stage": "score_demo", "model_uri": uri, "model_load_seconds": round(load_s, 2),
        "single_txn_latency_ms": {"n": int(n), "p50": float(np.percentile(lat, 50)),
                                  "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
                                  "max": float(lat.max())},
        "batch": {"rows": int(len(test)), "seconds": round(batch_s, 3),
                  "rows_per_second": round(len(test) / max(batch_s, 1e-9), 1)},
        "decisions_test": {k: int(v) for k, v in decisions.items()},
        "frauds_by_decision_test": {k: int(v) for k, v in frauds_by_decision.items()},
        "within_50ms_budget_p95": bool(np.percentile(lat, 95) < 50.0),
    }
    with open(results_dir(cfg) / "latency.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
