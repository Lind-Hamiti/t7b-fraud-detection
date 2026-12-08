"""Register the best servable model in the MLflow registry and write the handoff file for T7-C."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient

from .config import results_dir


def run(cfg: dict, pipeline_run: str) -> dict:
    client = MlflowClient()
    exp = client.get_experiment_by_name(f"t7b-fraud-{cfg['name']}")
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=f"tags.pipeline_run = '{pipeline_run}' and tags.servable = 'true'",
        order_by=["metrics.val_pr_auc DESC"], max_results=1)
    if not runs:
        raise RuntimeError("no servable run found for this pipeline run")
    best = runs[0]
    m = best.data.metrics
    name, alias = cfg["registry"]["model_name"], cfg["registry"]["alias"]

    mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", name)
    tags = {
        "threshold_review": m["threshold_review"], "threshold_block": m["threshold_block"],
        "feature_version": "v1", "trained_on": cfg["name"],
        "val_pr_auc": round(m["val_pr_auc"], 4), "test_pr_auc": round(m["test_pr_auc"], 4),
        "test_recall_at_1pct_fpr": round(m["test_recall_at_1pct_fpr"], 4),
        "model": best.data.tags.get("model"), "strategy": best.data.tags.get("strategy"),
    }
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, str(v))
    client.set_registered_model_alias(name, alias, mv.version)
    client.update_model_version(name, mv.version, description=(
        f"T7-B fraud model ({tags['model']}, {tags['strategy']}), trained on {cfg['name']}. "
        "Input: feature columns of contracts/schemas/features_v1.json. "
        "Output: fraud_score + decision (approve/review/block)."))

    handoff = {
        "contract": "contracts/t7b_to_t7c_model.md",
        "model_uri": f"models:/{name}@{alias}",
        "model_name": name, "version": int(mv.version), "alias": alias,
        "run_id": best.info.run_id,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **tags,
        "test_metrics": {k[5:]: v for k, v in m.items() if k.startswith("test_")},
    }
    with open(results_dir(cfg) / "handoff.json", "w", encoding="utf-8") as f:
        json.dump(handoff, f, indent=2)
    return {"stage": "register", "model_uri": handoff["model_uri"], "version": handoff["version"],
            "model": tags["model"], "strategy": tags["strategy"]}
