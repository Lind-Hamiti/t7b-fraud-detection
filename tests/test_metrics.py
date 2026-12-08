import numpy as np
import pytest

from fraud import metrics as M


def test_undersampling_correction_identity_and_shrink():
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(M.undersampling_correction(p, 1.0), p)
    q = M.undersampling_correction(p, 0.1)
    assert np.all(q < p) and np.all(np.diff(q) > 0)          # shrinks, keeps the ranking
    assert q[1] == pytest.approx(0.1 * 0.5 / (0.1 * 0.5 - 0.5 + 1))


def test_recall_at_fpr():
    y = np.array([0] * 100 + [1] * 10)
    s = np.r_[np.linspace(0, 0.5, 100), np.linspace(0.45, 1.0, 10)]
    r = M.recall_at_fpr(y, s, 0.01)
    assert r["fpr"] <= 0.01
    assert 0 < r["recall"] <= 1


def test_cost_threshold_catches_big_fraud_only():
    # two frauds: one of 1000 (high score), one of 5 (low score, below many legit ones)
    y = np.array([1, 0, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    a = np.array([1000.0, 50, 50, 50, 5.0, 50])
    r = M.cost_threshold(y, s, a, review_cost=10.0)
    # alert only the first: cost = 10 + 5 = 15 (alerting down to 0.5 would cost 50)
    assert r["threshold"] == pytest.approx(0.9)
    assert r["cost"] == pytest.approx(15.0)


def test_cost_threshold_no_alert_when_reviews_too_expensive():
    y = np.array([1, 0])
    s = np.array([0.9, 0.1])
    a = np.array([5.0, 1.0])
    r = M.cost_threshold(y, s, a, review_cost=100.0)
    assert r["alerts"] == 0 and r["threshold"] > 1.0


def test_precision_threshold():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert M.precision_threshold(y, s, 1.0) == pytest.approx(0.8)
    assert M.precision_threshold(y, s, 0.75) == pytest.approx(0.6)
