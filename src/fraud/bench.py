"""Benchmark: feature pipeline wall time vs. spark.sql.shuffle.partitions (before/after tuning).

The window features shuffle the data twice (by payer and by receiver). Spark's default of 200
shuffle partitions makes many tiny tasks on a 14-core laptop; this measures the effect.

    python -m fraud.bench --config config/paysim.yaml --partitions 200,56,28,14 --repeats 2
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from .config import load_config, results_dir
from .features import build_features
from .spark import get_spark


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--partitions", default="200,56,28,14")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    spark = get_spark("t7b-bench", 200, cfg["spark"]["driver_memory"])
    lake = cfg["lake_path"]
    # no .cache(): caching 6.4M rows plus the window state ran out of a 3 GB heap; reading from
    # Delta each time is also what the real pipeline stage does
    tx = spark.read.format("delta").load(f"{lake}/transactions")
    n = tx.count()
    # warm-up (JIT, file system caches) so the first measured setting is not penalised
    build_features(tx).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
        .save(f"{lake}/bench/warmup")

    rows = []
    for p in [int(x) for x in args.partitions.split(",")]:
        spark.conf.set("spark.sql.shuffle.partitions", str(p))
        times = []
        for r in range(args.repeats):
            t0 = time.time()
            build_features(tx).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
                .partitionBy("event_date").save(f"{lake}/bench/features_p{p}")
            times.append(time.time() - t0)
            print(f"[bench] shuffle_partitions={p} repeat={r} {times[-1]:.1f}s", flush=True)
        rows.append({"shuffle_partitions": p, "seconds": times, "median_seconds": statistics.median(times),
                     "rows_per_second": n / statistics.median(times)})
    res = {"rows": n, "default_parallelism": spark.sparkContext.defaultParallelism, "results": rows}
    with open(results_dir(cfg) / "bench_shuffle_partitions.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
