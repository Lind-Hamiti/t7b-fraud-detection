"""SparkSession with Delta Lake, configured for local mode inside Docker."""
from __future__ import annotations

import os

from pyspark.sql import SparkSession


def get_spark(app_name: str = "t7b-fraud", shuffle_partitions: int = 200,
              driver_memory: str | None = None) -> SparkSession:
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.databricks.delta.schema.autoMerge.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def delta_version(spark: SparkSession, path: str) -> int:
    from delta.tables import DeltaTable

    hist = DeltaTable.forPath(spark, path).history(1).select("version").collect()
    return int(hist[0]["version"])
