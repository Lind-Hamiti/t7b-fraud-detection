"""Synthetic stand-in data in PaySim format (course rule: B may work on a synthetic stand-in built
from the contract). Used for tests, CI and runs without any download.

Fraud pattern (as in PaySim): a victim's whole balance is TRANSFERred to a mule account, and the
mule CASH_OUTs it in the same hour. Mules are reused, so receiver window features carry signal.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

TYPES = ["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"]
TYPE_P = [0.34, 0.35, 0.22, 0.08, 0.01]
COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
           "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]


def generate(n_rows: int = 300_000, days: int = 31, fraud_rate: float = 0.002, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pairs = max(int(n_rows * fraud_rate / 2), 1)
    n_legit = n_rows - 2 * n_pairs
    steps = days * 24
    n_cust, n_merch = max(n_rows // 4, 100), max(n_rows // 40, 20)

    typ = rng.choice(TYPES, size=n_legit, p=TYPE_P)
    step = rng.integers(1, steps + 1, n_legit)
    orig = np.char.add("C", rng.integers(1, n_cust, n_legit).astype(str))
    to_merchant = typ == "PAYMENT"
    dest = np.where(to_merchant, np.char.add("M", rng.integers(1, n_merch, n_legit).astype(str)),
                    np.char.add("C", rng.integers(1, n_cust, n_legit).astype(str)))
    scale = {"PAYMENT": 9e3, "CASH_OUT": 1.2e5, "CASH_IN": 1.1e5, "TRANSFER": 4e5, "DEBIT": 5e3}
    amount = np.round(np.array([scale[t] for t in typ]) * rng.lognormal(0, 0.9, n_legit) / 1.5, 2)
    old_o = np.round(rng.lognormal(10.5, 1.6, n_legit), 2)
    inflow = typ == "CASH_IN"
    new_o = np.where(inflow, old_o + amount, np.maximum(old_o - amount, 0.0))
    old_d = np.where(to_merchant, 0.0, np.round(rng.lognormal(11.5, 1.8, n_legit), 2))
    new_d = np.where(to_merchant, 0.0, np.where(inflow, np.maximum(old_d - amount, 0), old_d + amount))
    legit = pd.DataFrame({"step": step, "type": typ, "amount": amount, "nameOrig": orig, "oldbalanceOrg": old_o,
                          "newbalanceOrig": new_o, "nameDest": dest, "oldbalanceDest": old_d,
                          "newbalanceDest": new_d, "isFraud": 0})

    # fraud pairs: TRANSFER victim -> mule (whole balance), then CASH_OUT mule -> agent
    f_step = rng.integers(1, steps + 1, n_pairs)
    victims = np.char.add("C", rng.integers(n_cust, 2 * n_cust, n_pairs).astype(str))
    mules = np.char.add("C", (3 * n_cust + rng.integers(0, max(n_pairs // 4, 1), n_pairs)).astype(str))
    agents = np.char.add("C", rng.integers(1, n_cust, n_pairs).astype(str))
    bal = np.round(rng.lognormal(12.0, 1.2, n_pairs), 2)
    quirk = rng.random(n_pairs) < 0.5          # PaySim: receiver balance often not updated for fraud
    transfer = pd.DataFrame({"step": f_step, "type": "TRANSFER", "amount": bal, "nameOrig": victims,
                             "oldbalanceOrg": bal, "newbalanceOrig": 0.0, "nameDest": mules,
                             "oldbalanceDest": 0.0, "newbalanceDest": np.where(quirk, 0.0, bal), "isFraud": 1})
    cashout = pd.DataFrame({"step": f_step, "type": "CASH_OUT", "amount": bal, "nameOrig": mules,
                            "oldbalanceOrg": bal, "newbalanceOrig": 0.0, "nameDest": agents,
                            "oldbalanceDest": np.round(rng.lognormal(11.5, 1.8, n_pairs), 2),
                            "newbalanceDest": 0.0, "isFraud": 1})
    cashout["newbalanceDest"] = cashout["oldbalanceDest"] + bal

    # order inside an hour: legit first is unrealistic, so interleave randomly, transfer before cash-out
    transfer["_o"] = rng.random(n_pairs) * 0.5
    cashout["_o"] = transfer["_o"] + 0.5
    legit["_o"] = rng.random(n_legit)
    df = pd.concat([legit, transfer, cashout], ignore_index=True)
    df = df.sort_values(["step", "_o"], kind="mergesort").drop(columns="_o")
    df["isFlaggedFraud"] = ((df["type"] == "TRANSFER") & (df["amount"] > 200_000)).astype(int) * df["isFraud"]
    return df[COLUMNS].reset_index(drop=True)


def run(cfg: dict) -> dict:
    p = cfg.get("synthetic", {})
    df = generate(p.get("rows", 300_000), p.get("days", 31), p.get("fraud_rate", 0.002), p.get("seed", 42))
    os.makedirs(os.path.dirname(cfg["raw_path"]), exist_ok=True)
    df.to_csv(cfg["raw_path"], index=False)
    return {"stage": "generate", "output": cfg["raw_path"], "rows": int(len(df)), "frauds": int(df.isFraud.sum())}
