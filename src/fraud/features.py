"""Stand-in for T7-A, part 2: point-in-time feature table (contract v1).

Every window feature of a transaction at time t uses only events of the same key with
event_time in [t - W, t): strictly before the transaction, exactly what an online store
(Redis) holds at scoring time. This keeps offline training and online scoring consistent.
"""
from __future__ import annotations

import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from .config import feature_columns, feature_schema
from .ingest import TXN_TYPES

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
NO_PREVIOUS_SECS = 2_592_000.0   # 30 days: default when a key has no earlier event
KEY_COLUMNS = ["txn_id", "event_time", "event_date", "account_id", "counterparty_id",
               "txn_type", "amount", "label", "label_available_time"]


def _win(key: str, back_ms: int) -> Window:
    # rangeBetween(-W, -1) on epoch milliseconds = events in [t - W, t), current one excluded
    return Window.partitionBy(key).orderBy("ts_ms").rangeBetween(-back_ms, -1)


def build_features(tx: DataFrame) -> DataFrame:
    df = tx.withColumn("ts_ms", (F.col("event_time").cast("double") * 1000).cast("long"))
    amt = F.col("amount")
    old_o = F.coalesce(F.col("old_balance_orig"), F.lit(0.0))
    new_o = F.coalesce(F.col("new_balance_orig"), F.lit(0.0))
    old_d = F.coalesce(F.col("old_balance_dest"), F.lit(0.0))
    new_d = F.coalesce(F.col("new_balance_dest"), F.lit(0.0))

    o1h, o24, o7 = _win("account_id", HOUR_MS), _win("account_id", DAY_MS), _win("account_id", 7 * DAY_MS)
    d1h, d24, d7 = (_win("counterparty_id", HOUR_MS), _win("counterparty_id", DAY_MS),
                    _win("counterparty_id", 7 * DAY_MS))
    o_seq = Window.partitionBy("account_id").orderBy("ts_ms")
    d_seq = Window.partitionBy("counterparty_id").orderBy("ts_ms")

    def cnt(w):
        return F.count(F.lit(1)).over(w)

    def ssum(w):
        return F.coalesce(F.sum("amount").over(w), F.lit(0.0))

    def since_last(seq):
        return F.coalesce((F.col("ts_ms") - F.lag("ts_ms").over(seq)) / 1000.0, F.lit(NO_PREVIOUS_SECS))

    dest_mean_7d = F.coalesce(F.avg("amount").over(d7), F.lit(0.0))

    feats = {
        "amount": amt,
        "log_amount": F.log1p(amt),
        **{f"type_{t}": (F.col("txn_type") == t) for t in TXN_TYPES},
        "hour_of_day": F.hour("event_time"),
        "day_of_week": F.dayofweek("event_time"),
        "dest_is_merchant": F.coalesce(F.col("counterparty_id").startswith("M"), F.lit(False)),
        "old_balance_orig": old_o,
        "new_balance_orig": new_o,
        "old_balance_dest": old_d,
        "new_balance_dest": new_d,
        "err_balance_orig": new_o + amt - old_o,
        "err_balance_dest": old_d + amt - new_d,
        "orig_balance_emptied": (old_o > 0) & (new_o == 0),
        "dest_balance_zero": (old_d == 0) & (new_d == 0),
        "amount_to_orig_balance": amt / (old_o + 1.0),
        "orig_txn_count_1h": cnt(o1h),
        "orig_txn_count_24h": cnt(o24),
        "orig_txn_count_7d": cnt(o7),
        "orig_amount_sum_24h": ssum(o24),
        "orig_amount_sum_7d": ssum(o7),
        "orig_amount_mean_7d": F.coalesce(F.avg("amount").over(o7), F.lit(0.0)),
        "orig_distinct_dest_7d": F.size(F.collect_set("counterparty_id").over(o7)),
        "orig_secs_since_last": since_last(o_seq),
        "dest_txn_count_1h": cnt(d1h),
        "dest_txn_count_24h": cnt(d24),
        "dest_txn_count_7d": cnt(d7),
        "dest_amount_sum_24h": ssum(d24),
        "dest_amount_sum_7d": ssum(d7),
        "dest_distinct_orig_24h": F.size(F.collect_set("account_id").over(d24)),
        "dest_distinct_orig_7d": F.size(F.collect_set("account_id").over(d7)),
        "dest_secs_since_last": since_last(d_seq),
        "amount_to_dest_mean_7d": amt / (dest_mean_7d + 1.0),
    }
    expected = feature_columns()
    missing = set(expected) ^ set(feats)
    if missing:
        raise ValueError(f"feature code and contract disagree on: {sorted(missing)}")

    version = feature_schema()["version"]
    return df.select(
        *[F.col(c) for c in KEY_COLUMNS],
        # contract order; `amount` is both a key column and a feature, so it appears once
        *[feats[c].cast("double").alias(c) for c in expected if c not in KEY_COLUMNS],
        F.lit(version).alias("feature_version"),
        F.current_timestamp().alias("computed_at"),
    )


def run(spark: SparkSession, cfg: dict) -> dict:
    t0 = time.time()
    lake = cfg["lake_path"]
    tx = spark.read.format("delta").load(f"{lake}/transactions")
    out = f"{lake}/features"
    (build_features(tx).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .partitionBy("event_date").save(out))
    elapsed = time.time() - t0
    rows = spark.read.format("delta").load(out).count()
    return {
        "stage": "features",
        "output": out,
        "rows": rows,
        "n_features": len(feature_columns()),
        "shuffle_partitions": int(spark.conf.get("spark.sql.shuffle.partitions")),
        "seconds": round(elapsed, 2),
        "rows_per_second": round(rows / max(elapsed, 1e-9), 1),
    }
