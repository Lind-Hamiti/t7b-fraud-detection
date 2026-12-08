"""MLflow pyfunc model handed to T7-C: features in, fraud score + approve/review/block out.

Pure Python (LightGBM + numpy), so the scoring service does not need Spark.
Contract: contracts/t7b_to_t7c_model.md
"""
from __future__ import annotations

import json

import mlflow.pyfunc
import numpy as np
import pandas as pd


class FraudScorer(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=context.artifacts["booster"])
        with open(context.artifacts["meta"], encoding="utf-8") as f:
            meta = json.load(f)
        self.features = meta["feature_columns"]
        self.beta = float(meta["beta"])
        self.t_review = float(meta["threshold_review"])
        self.t_block = float(meta["threshold_block"])

    def _score(self, X: np.ndarray) -> np.ndarray:
        # one thread for single transactions (no thread start-up cost), more for batches
        p = self.booster.predict(X, num_threads=1 if len(X) < 1000 else 8)
        if self.beta < 1.0:   # undo the prior shift of undersampling / class weights (Dal Pozzolo 2015)
            p = self.beta * p / (self.beta * p - p + 1.0)
        return p

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = model_input[self.features].to_numpy(dtype=np.float64)
        p = self._score(X)
        decision = np.where(p >= self.t_block, "block", np.where(p >= self.t_review, "review", "approve"))
        return pd.DataFrame({"fraud_score": p, "decision": decision})
