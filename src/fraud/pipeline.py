"""End-to-end T7-B pipeline: ingest -> features -> datasets -> train -> register -> score_demo.

Usage (inside the container):
    python -m fraud.pipeline --config config/paysim_sample.yaml
    python -m fraud.pipeline --config config/paysim.yaml --stages train,register,score
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone

from .config import load_config, results_dir

ALL_STAGES = ["generate", "ingest", "features", "datasets", "train", "register", "score"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="all", help="comma list of " + ",".join(ALL_STAGES))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    stages = ALL_STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    if cfg["dataset"] != "synthetic":
        stages = [s for s in stages if s != "generate"]

    if "ingest" in stages and "generate" not in stages and not os.path.exists(cfg["raw_path"]):
        print(f"Raw data not found: {cfg['raw_path']}\nRun scripts/download_data.ps1 (or .sh) first, "
              "or use config/synthetic.yaml.", file=sys.stderr)
        return 2

    pipeline_run = uuid.uuid4().hex[:12]
    print(f"=== T7-B pipeline {pipeline_run} | config {cfg['name']} | stages {stages}", flush=True)
    report = {"pipeline_run": pipeline_run, "config": cfg["name"],
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stages": {}}
    out_path = results_dir(cfg) / "measurements.json"
    if out_path.exists():   # keep earlier stage results when only some stages are re-run
        with open(out_path, encoding="utf-8") as f:
            report["stages"] = json.load(f).get("stages", {})

    spark = None
    needs_spark = {"ingest", "features", "datasets", "train"} & set(stages)
    if needs_spark:
        from .spark import delta_version, get_spark

        spark = get_spark(f"t7b-{cfg['name']}", cfg["spark"]["shuffle_partitions"], cfg["spark"]["driver_memory"])
        report["spark"] = {"version": spark.version, "master": spark.sparkContext.master,
                           "default_parallelism": spark.sparkContext.defaultParallelism,
                           "shuffle_partitions": cfg["spark"]["shuffle_partitions"],
                           "driver_memory": cfg["spark"]["driver_memory"]}

    t_all = time.time()
    try:
        for stage in stages:
            t0 = time.time()
            print(f"--- stage {stage}", flush=True)
            if stage == "generate":
                from .datagen import synthetic
                res = synthetic.run(cfg)
            elif stage == "ingest":
                from . import ingest
                res = ingest.run(spark, cfg)
            elif stage == "features":
                from . import features
                res = features.run(spark, cfg)
            elif stage == "datasets":
                from . import dataset
                res = dataset.run(spark, cfg)
            elif stage == "train":
                from . import train
                v = delta_version(spark, f"{cfg['lake_path']}/features")
                res = train.run(spark, cfg, pipeline_run, v)
            elif stage == "register":
                from . import register
                res = register.run(cfg, pipeline_run)
            elif stage == "score":
                from . import score_demo
                res = score_demo.run(cfg)
            else:
                raise ValueError(f"unknown stage {stage}")
            res["wall_seconds"] = round(time.time() - t0, 2)
            report["stages"][stage] = res
            print(json.dumps(res, indent=2, default=str), flush=True)
    finally:
        report["total_seconds"] = round(time.time() - t_all, 2)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        if spark is not None:
            spark.stop()
    print(f"=== done in {report['total_seconds']} s. Results: results/{cfg['name']}/  MLflow: http://localhost:5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
