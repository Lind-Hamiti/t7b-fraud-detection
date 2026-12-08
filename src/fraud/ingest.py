"""Stand-in for T7-A, part 1: raw PaySim-format CSV -> `transactions` Delta table (contract v1).

T7-A's real job is to replay the data sets into Kafka and land them in Delta. Until that table
exists, T7-B builds the same table in batch, following contracts/t7a_to_t7b_features.md.
"""
from __future__ import annotations

import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

TXN_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

PAYSIM_SCHEMA = T.StructType([
    T.StructField("step", T.IntegerType()),
    T.StructField("type", T.StringType()),
    T.StructField("amount", T.DoubleType()),
    T.StructField("nameOrig", T.StringType()),
    T.StructField("oldbalanceOrg", T.DoubleType()),
    T.StructField("newbalanceOrig", T.DoubleType()),
    T.StructField("nameDest", T.StringType()),
    T.StructField("oldbalanceDest", T.DoubleType()),
    T.StructField("newbalanceDest", T.DoubleType()),
    T.StructField("isFraud", T.IntegerType()),
    T.StructField("isFlaggedFraud", T.IntegerType()),
])


def read_paysim_csv(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.csv(path, header=True, schema=PAYSIM_SCHEMA)


def to_transactions(raw: DataFrame, cfg: dict, source: str) -> DataFrame:
    """Map PaySim columns to the contract schema, with event time and delayed labels."""
    df = raw.withColumn("_file_order", F.monotonically_increasing_id())

    pct = int(cfg.get("sample_pct", 100))
    if pct < 100:
        # Keep ALL transactions of a pct% subset of receivers, so receiver windows stay correct
        df = df.where((F.abs(F.hash("nameDest")) % 100) < pct)

    # Spread the transactions of one PaySim hour ("step") uniformly over that hour, in file order
    w_step = Window.partitionBy("step").orderBy("_file_order")
    df = (df.withColumn("_rank", F.row_number().over(w_step))
            .withColumn("_n", F.count(F.lit(1)).over(Window.partitionBy("step"))))
    base = F.unix_timestamp(F.lit(cfg["base_time"]).cast("timestamp")).cast("double")
    secs = base + (F.col("step") - 1) * 3600.0 + 3600.0 * (F.col("_rank") - 0.5) / F.col("_n")
    df = df.withColumn("event_time", F.timestamp_seconds(secs))

    prefix = {"paysim": "ps", "synthetic": "sy"}.get(source, source[:2])
    txn_id = F.format_string(f"{prefix}%04d_%06d", F.col("step"), F.col("_rank"))

    # Label delay: fraud is confirmed 1-3 days later (deterministic per txn), legit after a fixed window
    lo, hi = cfg["fraud_label_delay_days"]
    u = (F.abs(F.hash(txn_id, F.lit("label_delay"))) % 10_000) / 10_000.0
    fraud_delay_s = (lo + u * (hi - lo)) * 86400.0
    legit_delay_s = float(cfg["legit_label_delay_days"]) * 86400.0
    delay_s = F.when(F.col("isFraud") == 1, fraud_delay_s).otherwise(F.lit(legit_delay_s))

    return df.select(
        txn_id.alias("txn_id"),
        F.lit(source).alias("source"),
        F.col("event_time"),
        F.to_date("event_time").alias("event_date"),
        F.col("nameOrig").alias("account_id"),
        F.col("nameDest").alias("counterparty_id"),
        F.col("type").alias("txn_type"),
        F.col("amount"),
        F.col("oldbalanceOrg").alias("old_balance_orig"),
        F.col("newbalanceOrig").alias("new_balance_orig"),
        F.col("oldbalanceDest").alias("old_balance_dest"),
        F.col("newbalanceDest").alias("new_balance_dest"),
        F.col("isFraud").cast("int").alias("label"),
        F.timestamp_seconds(F.col("event_time").cast("double") + delay_s).alias("label_available_time"),
    )


def quality_report(tx: DataFrame) -> dict:
    """Data quality rules of the contract, as counts of failing rows."""
    row = tx.agg(
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.when(F.col("amount") < 0, 1).otherwise(0)).alias("negative_amount"),
        F.sum(F.when(F.col("account_id").isNull() | F.col("txn_id").isNull(), 1).otherwise(0)).alias("null_ids"),
        F.sum(F.when(~F.col("txn_type").isin(TXN_TYPES), 1).otherwise(0)).alias("unknown_type"),
        F.sum(F.when(F.col("label").isNull(), 1).otherwise(0)).alias("null_label"),
        F.countDistinct("txn_id").alias("distinct_txn_id"),
        F.sum("label").alias("frauds"),
    ).collect()[0].asDict()
    row["duplicate_txn_id"] = row["rows"] - row["distinct_txn_id"]
    return {k: int(v or 0) for k, v in row.items()}


def run(spark: SparkSession, cfg: dict) -> dict:
    t0 = time.time()
    source = cfg["dataset"]
    raw = read_paysim_csv(spark, cfg["raw_path"])
    tx = to_transactions(raw, cfg, source)
    valid = (F.col("amount") >= 0) & F.col("account_id").isNotNull() & F.col("txn_type").isin(TXN_TYPES)
    out = f"{cfg['lake_path']}/transactions"
    (tx.where(valid).write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .partitionBy("event_date").save(out))
    elapsed = time.time() - t0

    written = spark.read.format("delta").load(out)
    dq = quality_report(written)
    return {
        "stage": "ingest",
        "output": out,
        "rows": dq["rows"],
        "frauds": dq["frauds"],
        "fraud_rate": dq["frauds"] / max(dq["rows"], 1),
        "quality": dq,
        "seconds": round(elapsed, 2),
        "rows_per_second": round(dq["rows"] / max(elapsed, 1e-9), 1),
    }
