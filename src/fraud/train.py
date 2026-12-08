"""Experiments: {Spark MLlib LR, Spark MLlib GBT, LightGBM} x {none, class_weight, undersample}.

Every run is tracked in MLflow (params, metrics, curves, feature importance, model).
Thresholds are chosen on the validation period only; the test period is reported, never tuned on.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from . import metrics as M  # noqa: E402
from .config import feature_columns, feature_schema, results_dir  # noqa: E402
from .dataset import dataset_columns  # noqa: E402

PKG_DIR = Path(__file__).resolve().parent
MODEL_PIP = ["mlflow==2.17.2", "lightgbm==4.5.0", "pandas==2.2.3", "numpy==1.26.4"]
AMOUNT_BINS = [0, 1e3, 1e4, 1e5, 1e6, np.inf]
AMOUNT_LABELS = ["<1k", "1k-10k", "10k-100k", "100k-1M", ">1M"]


# ----------------------------------------------------------------------------- data
def load_part(lake: str, part: str, feats: list[str]) -> pd.DataFrame | None:
    path = f"{lake}/datasets/{part}"
    if not os.path.isdir(path):
        return None
    df = pq.read_table(path, columns=dataset_columns(feats)).to_pandas()
    return df.sort_values("event_time", kind="mergesort").reset_index(drop=True)


def load_xy(lake: str, part: str, feats: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Features as one float32 matrix, filled column by column to keep peak memory low."""
    tbl = pq.read_table(f"{lake}/datasets/{part}", columns=feats + ["label"])
    X = np.empty((tbl.num_rows, len(feats)), dtype=np.float32)
    for j, c in enumerate(feats):
        X[:, j] = tbl.column(c).to_numpy()
    y = tbl.column("label").to_numpy().astype(int)
    return X, y


# ----------------------------------------------------------------------------- models
def imbalance(strategy: str, n_pos: int, n_neg: int, frac: float) -> tuple[float, dict]:
    """Return beta (prior-shift factor for score correction) and a description."""
    if strategy == "class_weight":
        w = n_neg / max(n_pos, 1)
        return 1.0 / w, {"pos_weight": round(w, 2)}
    if strategy == "undersample":
        return frac, {"neg_fraction": frac}
    return 1.0, {}


def fit_spark(kind, strategy, train_sdf, feats, cfg, n_pos, n_neg):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression
    from pyspark.ml.feature import StandardScaler, VectorAssembler

    ex = cfg["experiments"]
    df = train_sdf
    weight_col = None
    if strategy == "class_weight":
        df = df.withColumn("w", F.when(F.col("label") == 1, F.lit(n_neg / n_pos)).otherwise(F.lit(1.0)))
        weight_col = "w"
    elif strategy == "undersample":
        df = df.sampleBy("label", {0: ex["undersample_neg_fraction"], 1: 1.0}, seed=ex["seed"])
    df = df.cache()
    n_fit = df.count()

    stages = [VectorAssembler(inputCols=feats, outputCol="features_raw", handleInvalid="keep")]
    if kind == "spark_lr":
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True))
        clf = LogisticRegression(featuresCol="features", labelCol="label", **ex["spark_lr"])
    else:
        clf = GBTClassifier(featuresCol="features_raw", labelCol="label", seed=ex["seed"], **ex["spark_gbt"])
    if weight_col:
        clf.setWeightCol(weight_col)
    params = dict(ex[kind])
    model = Pipeline(stages=stages + [clf]).fit(df)
    df.unpersist()

    last = model.stages[-1]
    if kind == "spark_lr":
        imp = np.abs(np.asarray(last.coefficients.toArray()))
    else:
        imp = np.asarray(last.featureImportances.toArray())
    return model, params, n_fit, pd.Series(imp, index=feats)


def score_spark(model, sdf) -> np.ndarray:
    from pyspark.ml.functions import vector_to_array

    out = (model.transform(sdf)
           .select("txn_id", vector_to_array("probability")[1].alias("score"))
           .toPandas())
    return out


def fit_lgbm(strategy, Xtr, ytr, Xva, yva, feats, cfg):
    import lightgbm as lgb

    ex = cfg["experiments"]
    p = dict(ex["lightgbm"])
    rounds = p.pop("num_boost_round")
    es = p.pop("early_stopping_rounds")
    params = {"objective": "binary", "metric": "average_precision", "verbosity": -1,
              "seed": ex["seed"], **p}
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    X, y = Xtr, ytr
    if strategy == "class_weight":
        params["scale_pos_weight"] = n_neg / n_pos
    elif strategy == "undersample":
        rng = np.random.default_rng(ex["seed"])
        keep = (ytr == 1) | (rng.random(len(ytr)) < ex["undersample_neg_fraction"])
        X, y = Xtr[keep], ytr[keep]
    dtrain = lgb.Dataset(X, label=y, feature_name=feats, free_raw_data=False)
    dval = lgb.Dataset(Xva, label=yva, feature_name=feats, reference=dtrain)
    booster = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dval], valid_names=["val"],
                        callbacks=[lgb.early_stopping(es, verbose=False)])
    params["best_iteration"] = booster.best_iteration
    imp = pd.Series(booster.feature_importance("gain", iteration=booster.best_iteration), index=feats)
    return booster, params, len(y), imp


# ----------------------------------------------------------------------------- reporting
def error_analysis(df: pd.DataFrame, s: np.ndarray, t: float) -> pd.DataFrame:
    d = pd.DataFrame({"txn_type": df["txn_type"].values, "label": df["label"].values,
                      "amount": df["amount"].values, "alert": s >= t})
    d["amount_bin"] = pd.cut(d["amount"], AMOUNT_BINS, labels=AMOUNT_LABELS, right=False)
    rows = []
    for col in ["txn_type", "amount_bin"]:
        for k, g in d.groupby(col, observed=True):
            fr = g[g.label == 1]
            rows.append({"group_by": col, "group": str(k), "rows": len(g), "frauds": len(fr),
                         "caught": int(fr.alert.sum()), "missed": int((~fr.alert).sum()),
                         "recall": fr.alert.mean() if len(fr) else np.nan,
                         "false_alerts": int((g.alert & (g.label == 0)).sum())})
    return pd.DataFrame(rows)


def pr_figure(curves: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=1.4, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def importance_figure(imp: pd.Series, title: str, path: Path, top: int = 15) -> None:
    s = imp.sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(s.index, s.values / max(s.values.max(), 1e-12))
    ax.set_xlabel("relative importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def log_lgbm_model(booster, feats, beta, t_review, t_block, example: pd.DataFrame, out_example: pd.DataFrame):
    from mlflow.models import infer_signature

    from .scorer import FraudScorer

    with tempfile.TemporaryDirectory() as d:
        booster_path = os.path.join(d, "booster.txt")
        booster.save_model(booster_path, num_iteration=booster.best_iteration)
        meta_path = os.path.join(d, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"feature_columns": feats, "beta": beta, "threshold_review": t_review,
                       "threshold_block": t_block, "feature_version": "v1"}, f, indent=2)
        sig = infer_signature(example, out_example)
        mlflow.pyfunc.log_model(
            artifact_path="model", python_model=FraudScorer(),
            artifacts={"booster": booster_path, "meta": meta_path},
            code_paths=[str(PKG_DIR)], signature=sig, input_example=example.head(3),
            pip_requirements=MODEL_PIP)


# ----------------------------------------------------------------------------- main
def run(spark, cfg: dict, pipeline_run: str, features_delta_version: int | None) -> dict:
    feats = feature_columns()
    lake = cfg["lake_path"]
    ex = cfg["experiments"]
    review_cost = float(cfg["cost"]["review_cost"])
    min_prec = float(cfg["cost"]["block_min_precision"])
    out_dir = results_dir(cfg)
    mlflow.set_experiment(f"t7b-fraud-{cfg['name']}")

    parts = {p: load_part(lake, p, feats) for p in ["val", "test", "shifted"]}
    parts = {k: v for k, v in parts.items() if v is not None and len(v)}
    sdf = {p: spark.read.parquet(f"{lake}/datasets/{p}") for p in parts}
    train_sdf = spark.read.parquet(f"{lake}/datasets/train")
    counts = train_sdf.agg(F.count(F.lit(1)).alias("n"), F.sum("label").alias("pos")).collect()[0]
    n_train, n_pos = int(counts["n"]), int(counts["pos"])
    n_neg = n_train - n_pos
    val = parts["val"]
    y = {p: d["label"].to_numpy().astype(int) for p, d in parts.items()}
    amt = {p: d["amount"].to_numpy(dtype=float) for p, d in parts.items()}

    common_tags = {"pipeline_run": pipeline_run, "dataset": cfg["dataset"], "config": cfg["name"],
                   "feature_version": "v1"}
    common_params = {"n_train": n_train, "n_train_frauds": n_pos, "train_days": str(cfg["split"]["train_days"]),
                     "val_days": str(cfg["split"]["val_days"]), "test_days": str(cfg["split"]["test_days"]),
                     "sample_pct": cfg["sample_pct"], "features_delta_version": features_delta_version,
                     "review_cost": review_cost, "n_features": len(feats)}

    results, curves = [], {}

    # --- rule baseline: PaySim's own rule (flag TRANSFER above 200 000) --------------------
    with mlflow.start_run(run_name="rule-transfer-200k") as r:
        mlflow.set_tags({**common_tags, "model": "rule", "strategy": "none", "servable": "false"})
        mlflow.log_params(common_params)
        row = {"model": "rule", "strategy": "none", "run_id": r.info.run_id, "servable": False}
        for p, d in parts.items():
            s = ((d["type_TRANSFER"] == 1) & (d["amount"] > 200_000)).to_numpy(dtype=float)
            m = M.summary(y[p], s, amt[p], 0.5, 0.5, review_cost)
            mlflow.log_metrics({f"{p}_{k}": v for k, v in m.items() if np.isfinite(v)})
            row.update({f"{p}_{k}": v for k, v in m.items()})
        results.append(row)

    # --- runs: every model x strategy on all features, plus feature-group ablations ----------
    specs = [(k, s, "all", feats) for k in ex["models"] for s in ex["strategies"]]
    groups = feature_schema()["feature_groups"]
    for a in ex.get("ablations", []):
        drop = {c for g in a["drop_groups"] for c in groups[g]}
        specs.append((a["model"], a["strategy"], a["name"], [c for c in feats if c not in drop]))

    # LightGBM needs the training set in memory (float32)
    Xtr = ytr = Xva = None
    if any(k == "lightgbm" for k, *_ in specs):
        Xtr, ytr = load_xy(lake, "train", feats)
        Xva = val[feats].to_numpy(np.float32)

    for kind, strategy, fset, cols in specs:
        name = f"{kind}-{strategy}" + ("" if fset == "all" else f"-{fset}")
        print(f"[train] {name} ({len(cols)} features) ...", flush=True)
        beta, imb = imbalance(strategy, n_pos, n_neg, ex["undersample_neg_fraction"])
        idx = [feats.index(c) for c in cols]
        with mlflow.start_run(run_name=name) as r:
            servable = kind in cfg["registry"]["servable_models"] and fset == "all"
            mlflow.set_tags({**common_tags, "model": kind, "strategy": strategy, "feature_set": fset,
                             "servable": str(servable).lower()})
            t0 = time.time()
            if kind == "lightgbm":
                Xa, Xv = (Xtr, Xva) if fset == "all" else (Xtr[:, idx], Xva[:, idx])
                model, params, n_fit, imp = fit_lgbm(strategy, Xa, ytr, Xv, y["val"], cols, cfg)
                del Xa, Xv
            else:
                model, params, n_fit, imp = fit_spark(kind, strategy, train_sdf, cols, cfg, n_pos, n_neg)
            train_s = time.time() - t0

            scores, score_rps = {}, {}
            for p, d in parts.items():
                t1 = time.time()
                if kind == "lightgbm":
                    raw = model.predict(d[cols].to_numpy(np.float32), num_iteration=model.best_iteration,
                                        num_threads=ex["lightgbm"].get("num_threads", 4))
                else:
                    sc = score_spark(model, sdf[p]).set_index("txn_id")["score"]
                    raw = sc.reindex(d["txn_id"]).to_numpy()
                score_rps[p] = len(d) / max(time.time() - t1, 1e-9)
                scores[p] = M.undersampling_correction(raw, beta)

            t_review = M.cost_threshold(y["val"], scores["val"], amt["val"], review_cost)["threshold"]
            t_block = max(M.precision_threshold(y["val"], scores["val"], min_prec), t_review)

            mlflow.log_params({**common_params, **{f"hp_{k}": v for k, v in params.items()}, **imb,
                               "n_fit_rows": n_fit, "beta": beta, "n_features": len(cols)})
            row = {"model": kind, "strategy": strategy, "feature_set": fset, "n_features": len(cols),
                   "run_id": r.info.run_id, "servable": servable,
                   "train_seconds": train_s, "n_fit_rows": n_fit, "threshold_review": t_review,
                   "threshold_block": t_block, "test_score_rows_per_s": score_rps.get("test")}
            mlflow.log_metrics({"train_seconds": train_s, "threshold_review": t_review,
                                "threshold_block": t_block,
                                **{f"{p}_score_rows_per_s": v for p, v in score_rps.items()}})
            for p in parts:
                m = M.summary(y[p], scores[p], amt[p], t_review, t_block, review_cost)
                mlflow.log_metrics({f"{p}_{k}": v for k, v in m.items() if np.isfinite(v)})
                row.update({f"{p}_{k}": v for k, v in m.items()})

            with tempfile.TemporaryDirectory() as d:
                dd = Path(d)
                imp.sort_values(ascending=False).rename("importance").to_csv(dd / "feature_importance.csv")
                importance_figure(imp, f"{name}: feature importance", dd / "feature_importance.png")
                error_analysis(parts["test"], scores["test"], t_review).to_csv(dd / "error_analysis_test.csv", index=False)
                pr_figure({name: (y["test"], scores["test"])}, f"{name}: PR curve (test)", dd / "pr_curve_test.png")
                with open(dd / "thresholds.json", "w", encoding="utf-8") as f:
                    json.dump({"threshold_review": t_review, "threshold_block": t_block, "beta": beta,
                               "review_cost": review_cost, "block_min_precision": min_prec}, f, indent=2)
                mlflow.log_artifacts(d)

            if kind == "lightgbm":
                ex_in = val[cols].head(50).astype("float64")
                ex_out = pd.DataFrame({"fraud_score": scores["val"][:50],
                                       "decision": np.where(scores["val"][:50] >= t_review, "review", "approve")})
                log_lgbm_model(model, cols, beta, t_review, t_block, ex_in, ex_out)
            else:
                try:
                    from mlflow import spark as mlflow_spark
                    # explicit requirements skip MLflow's slow inference (it starts a 2nd Spark JVM)
                    mlflow_spark.log_model(model, artifact_path="model",
                                           pip_requirements=["pyspark==3.5.3", "mlflow==2.17.2"])
                except Exception as e:  # keep the experiment even if model export fails
                    print(f"[train] could not log Spark model for {name}: {e}")
                    mlflow.set_tag("model_logging_error", str(e)[:250])

            row["_imp"] = imp
            results.append(row)
            curves[name] = (y["test"], scores["test"])
            # per-run error analysis also in results/ (small CSV) for the report
            error_analysis(parts["test"], scores["test"], t_review).to_csv(
                out_dir / f"error_analysis_{name}.csv", index=False)
            print(f"[train] {name}: val PR-AUC {row['val_pr_auc']:.4f}  test PR-AUC {row['test_pr_auc']:.4f}  "
                  f"recall@1%FPR {row['test_recall_at_1pct_fpr']:.3f}  train {train_s:.1f}s", flush=True)

    # --- comparison table and figures in results/ --------------------------------------------
    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    pr_figure({k: v for k, v in curves.items()}, f"PR curves, test period ({cfg['name']})",
              out_dir / "pr_curves_test.png")
    best = max((r for r in results if r["model"] != "rule" and r.get("feature_set") == "all"),
               key=lambda r: (r["val_pr_auc"], r["val_recall_at_1pct_fpr"]))
    best["_imp"].sort_values(ascending=False).rename("importance").to_csv(out_dir / "feature_importance_best.csv")
    importance_figure(best["_imp"], f"Feature importance: {best['model']}-{best['strategy']}",
                      out_dir / "feature_importance_best.png")
    return {"stage": "train", "experiment": f"t7b-fraud-{cfg['name']}", "n_runs": len(results),
            "best_by_val_pr_auc": f"{best['model']}-{best['strategy']}"}
