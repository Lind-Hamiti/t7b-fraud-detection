"""Point-in-time correctness of the stand-in feature pipeline (contract v1)."""
from datetime import datetime, timedelta

import pytest

from fraud.config import feature_columns


@pytest.fixture(scope="module")
def spark():
    from fraud.spark import get_spark

    s = get_spark("t7b-tests", shuffle_partitions=2, driver_memory="1g")
    yield s
    s.stop()


def _tx(spark, rows):
    cols = ["txn_id", "event_time", "account_id", "counterparty_id", "txn_type", "amount", "label"]
    df = spark.createDataFrame(rows, cols)
    from pyspark.sql import functions as F

    return (df.withColumn("event_date", F.to_date("event_time"))
              .withColumn("old_balance_orig", F.lit(1000.0)).withColumn("new_balance_orig", F.lit(0.0))
              .withColumn("old_balance_dest", F.lit(0.0)).withColumn("new_balance_dest", F.lit(0.0))
              .withColumn("label_available_time", F.col("event_time")))


def test_windows_use_only_past_events(spark):
    from fraud.features import NO_PREVIOUS_SECS, build_features

    t0 = datetime(2026, 1, 1, 12, 0, 0)
    rows = [
        ("a", t0, "C1", "M1", "PAYMENT", 10.0, 0),
        ("b", t0 + timedelta(minutes=30), "C1", "M1", "PAYMENT", 20.0, 0),
        ("c", t0 + timedelta(hours=2), "C1", "M2", "TRANSFER", 30.0, 1),
        ("d", t0 + timedelta(days=2), "C1", "M1", "PAYMENT", 40.0, 0),   # future of a, b, c
        ("e", t0 + timedelta(minutes=10), "C2", "M1", "PAYMENT", 5.0, 0),
    ]
    out = {r.txn_id: r for r in build_features(_tx(spark, rows)).collect()}

    # first event of C1: nothing before it
    assert out["a"].orig_txn_count_24h == 0
    assert out["a"].orig_secs_since_last == NO_PREVIOUS_SECS
    # b sees only a (1h window), never itself or later events
    assert out["b"].orig_txn_count_1h == 1
    assert out["b"].orig_amount_sum_24h == 10.0
    assert out["b"].orig_secs_since_last == 1800.0
    # c: a and b are > 1h ago but inside 24h
    assert out["c"].orig_txn_count_1h == 0
    assert out["c"].orig_txn_count_24h == 2
    assert out["c"].orig_distinct_dest_7d == 1          # only M1 before c
    # d: 2 days later, 24h window empty, 7d window has a, b, c
    assert out["d"].orig_txn_count_24h == 0
    assert out["d"].orig_txn_count_7d == 3
    assert out["d"].orig_amount_mean_7d == pytest.approx(20.0)
    # receiver M1 before b: a (C1) and e (C2) -> two distinct payers
    assert out["b"].dest_distinct_orig_24h == 2
    assert out["b"].dest_txn_count_1h == 2
    # transaction-level features
    assert out["c"].type_TRANSFER == 1.0 and out["c"].type_PAYMENT == 0.0
    assert out["a"].dest_is_merchant == 1.0
    assert out["a"].orig_balance_emptied == 1.0


def test_feature_columns_match_contract(spark):
    from fraud.features import KEY_COLUMNS, build_features

    t0 = datetime(2026, 1, 1)
    df = build_features(_tx(spark, [("a", t0, "C1", "M1", "PAYMENT", 1.0, 0)]))
    assert len(df.columns) == len(set(df.columns))                 # no duplicate column names
    feats = feature_columns()
    assert set(feats) <= set(df.columns)
    extra = set(df.columns) - set(feats) - set(KEY_COLUMNS) - {"feature_version", "computed_at"}
    assert not extra, f"columns outside the contract: {extra}"
    assert all(dict(df.dtypes)[c] == "double" for c in feats)
    assert df.where("`" + "` is null or `".join(feats) + "` is null").count() == 0
