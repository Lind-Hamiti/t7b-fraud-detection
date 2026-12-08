"""Metrics for imbalanced fraud detection: PR-AUC, recall at a fixed FPR, cost-based thresholds."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def undersampling_correction(p: np.ndarray, beta: float) -> np.ndarray:
    """Dal Pozzolo et al. (2015): map scores of a model trained with negatives kept at rate beta
    back to the original class prior: p = beta*ps / (beta*ps - ps + 1). beta = 1 is identity.
    Positive class weight w is treated as beta = 1/w (same effect on the training prior)."""
    p = np.asarray(p, dtype=float)
    if beta >= 1.0:
        return p
    return beta * p / (beta * p - p + 1.0)


def recall_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float = 0.01) -> dict:
    """Highest recall reachable with a false positive rate <= max_fpr, and its threshold."""
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(fpr <= max_fpr)[0]
    i = ok[np.argmax(tpr[ok])]
    t = float(min(thr[i], 1.0))
    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    return {"recall": float(tpr[i]), "fpr": float(fpr[i]), "threshold": t,
            "precision": tp / max(int(pred.sum()), 1)}


def _sorted_cumulative(y, s, amount):
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted, a_sorted = s[order], y[order], amount[order]
    # evaluate only at the last position of each distinct score (threshold = that score)
    last = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    alerts = last + 1
    tp = np.cumsum(y_sorted)[last]
    caught_amount = np.cumsum(a_sorted * y_sorted)[last]
    return s_sorted[last], alerts, tp, caught_amount


def cost_threshold(y: np.ndarray, s: np.ndarray, amount: np.ndarray, review_cost: float) -> dict:
    """Threshold minimising expected cost = review_cost * alerts + sum(amount of missed fraud)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    amount = np.asarray(amount, dtype=float)
    total_fraud_amount = float(np.sum(amount * y))
    thr, alerts, tp, caught = _sorted_cumulative(y, s, amount)
    cost = review_cost * alerts + (total_fraud_amount - caught)
    i = int(np.argmin(cost))
    cost_no_model = total_fraud_amount                  # approve everything
    if cost[i] >= cost_no_model:                        # alerting never pays off
        return {"threshold": 1.0 + 1e-9, "cost": cost_no_model, "alerts": 0, "cost_no_model": cost_no_model}
    return {"threshold": float(thr[i]), "cost": float(cost[i]), "alerts": int(alerts[i]),
            "cost_no_model": cost_no_model}


def precision_threshold(y: np.ndarray, s: np.ndarray, min_precision: float) -> float:
    """Lowest threshold whose precision is >= min_precision (maximises recall under that constraint)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    thr, alerts, tp, _ = _sorted_cumulative(y, s, np.zeros_like(s))
    prec = tp / alerts
    ok = np.where(prec >= min_precision)[0]
    if len(ok) == 0:
        return 1.0 + 1e-9
    return float(thr[ok[-1]])


def at_threshold(y: np.ndarray, s: np.ndarray, amount: np.ndarray, t: float, review_cost: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(s) >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    total_fraud_amount = float(np.sum(amount * y))
    missed = float(np.sum(amount * ((~pred) & (y == 1))))
    cost = review_cost * (tp + fp) + missed
    return {
        "threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "alerts": tp + fp,
        "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
        "fpr": fp / max(int(np.sum(y == 0)), 1),
        "amount_recall": 1.0 - missed / max(total_fraud_amount, 1e-9),
        "cost": cost, "cost_no_model": total_fraud_amount,
        "cost_savings_pct": 100.0 * (1.0 - cost / max(total_fraud_amount, 1e-9)),
    }


def summary(y, s, amount, review_threshold: float, block_threshold: float, review_cost: float) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    amount = np.asarray(amount, dtype=float)
    r1 = recall_at_fpr(y, s, 0.01)
    rev = at_threshold(y, s, amount, review_threshold, review_cost)
    blk = at_threshold(y, s, amount, block_threshold, review_cost)
    return {
        "rows": int(len(y)), "frauds": int(y.sum()),
        "pr_auc": float(average_precision_score(y, s)) if y.sum() else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan"),
        "recall_at_1pct_fpr": r1["recall"], "precision_at_1pct_fpr": r1["precision"],
        "recall": rev["recall"], "precision": rev["precision"], "fpr": rev["fpr"],
        "alerts": rev["alerts"], "amount_recall": rev["amount_recall"],
        "cost": rev["cost"], "cost_no_model": rev["cost_no_model"], "cost_savings_pct": rev["cost_savings_pct"],
        "block_recall": blk["recall"], "block_precision": blk["precision"], "blocks": blk["alerts"],
    }
