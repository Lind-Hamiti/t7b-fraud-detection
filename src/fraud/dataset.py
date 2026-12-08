"""Time-based split of the feature table into train / validation / test (+ shifted) sets.

Train on the past, test on the future. Between train and validation there is a gap of
`max(label delay)` days: at the time a model is built, the most recent days have no confirmed
labels yet and cannot be used for training.
"""
from __future__ import annotations

import json
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from .config import feature_columns, results_dir
from .spark import delta_version

META_COLUMNS = ["txn_id", "event_time", "txn_type", "amount", "label", "label_available_time"]


def dataset_columns(feats: list[str]) -> list[str]:
    """Meta columns + features, without duplicates (`amount` is both)."""
    return META_COLUMNS + [c for c in feats if c not in META_COLUMNS]


def check_split(cfg: dict) -> None:
    s = cfg["split"]
    tr, va, te = s["train_days"], s["val_days"], s["test_days"]
    if not (tr[0] < tr[1] <= va[0] < va[1] <= te[0] < te[1]):
        raise ValueError(f"split must be ordered and disjoint: {s}")
    max_delay = max(cfg["fraud_label_delay_days"][1], cfg["legit_label_delay_days"])
    if va[0] - tr[1] < max_delay:
        raise ValueError(f"gap between train and validation ({va[0] - tr[1]} d) < max label delay ({max_delay} d)")


def run(spark: SparkSession, cfg: dict) -> dict:
    check_split(cfg)
    t0 = time.time()
    lake = cfg["lake_path"]
    path = f"{lake}/features"
    version = delta_version(spark, path)
    feats = spark.read.format("delta").load(path)
    base = F.unix_timestamp(F.lit(cfg["base_time"]).cast("timestamp"))
    feats = feats.withColumn("_day", F.floor((F.unix_timestamp("event_time") - base) / 86400).cast("int"))

    cols = dataset_columns(feature_columns())
    s = cfg["split"]
    train_cutoff = F.timestamp_seconds(base + s["val_days"][0] * 86400)   # time the model is built
    parts = {"train": s["train_days"], "val": s["val_days"], "test": s["test_days"]}
    if s.get("shifted_days"):
        parts["shifted"] = s["shifted_days"]

    summary = {"features_delta_version": version, "feature_version": "v1", "parts": {}}
    for name, (a, b) in parts.items():
        df = feats.where((F.col("_day") >= a) & (F.col("_day") < b))
        out = f"{lake}/datasets/{name}"
        df.select(*cols).write.mode("overwrite").parquet(out)
        st = spark.read.parquet(out).agg(
            F.count(F.lit(1)).alias("rows"), F.sum("label").alias("frauds"),
            F.sum(F.col("amount") * F.col("label")).alias("fraud_amount"),
            F.min("event_time").alias("start"), F.max("event_time").alias("end"),
            F.sum(F.when(F.col("label_available_time") > train_cutoff, 1).otherwise(0)).alias("labels_unknown_at_training"),
        ).collect()[0].asDict()
        st = {k: (str(v) if k in ("start", "end") else (float(v) if k == "fraud_amount" else int(v or 0)))
              for k, v in st.items()}
        st["fraud_rate"] = st["frauds"] / max(st["rows"], 1)
        if name != "train":      # only meaningful for the training period
            st.pop("labels_unknown_at_training")
        st["days"] = [a, b]
        summary["parts"][name] = st
    if summary["parts"]["train"]["labels_unknown_at_training"] != 0:
        raise AssertionError("training rows with labels not yet available at training time (leakage)")

    summary["seconds"] = round(time.time() - t0, 2)
    with open(results_dir(cfg) / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return {"stage": "datasets", **summary}
