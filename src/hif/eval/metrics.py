"""Metrics for rare events. Accuracy is deliberately absent."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def pr_auc(y, p) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if y.any() else np.nan


def roc_auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan


def recall_at_fpr(y, p, fpr_target: float = 0.10) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[np.searchsorted(fpr, fpr_target, side="right") - 1])


def alert_table(y, p, rates=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    """'If we alert on the top r of rows, what do we get?'

    Ties are broken randomly-but-reproducibly so a constant score gives
    chance-level numbers instead of alerting on everything.
    """
    y, p = np.asarray(y), np.asarray(p, float)
    order = np.lexsort((np.random.default_rng(20261130).random(len(p)), -p))
    base = y.mean()
    rows = []
    for r in rates:
        k = max(1, int(round(r * len(p))))
        hit = y[order[:k]]
        prec = hit.mean()
        rows.append({"alert_rate": r, "precision": prec,
                     "recall": hit.sum() / max(y.sum(), 1), "lift": prec / base if base else np.nan})
    return pd.DataFrame(rows)


def calibration_table(y, p, bins: int = 5) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False) + 1
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def within_ward_lift(y, p, ward) -> float:
    """Mean over wards of PR-AUC / ward prevalence.

    1.0 means the model ranks no better than chance INSIDE a ward, i.e. all
    it knows is which ward is dangerous. This is the lift staff would feel.
    """
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "w": np.asarray(ward)})
    vals = [pr_auc(g.y, g.p) / g.y.mean() for _, g in d.groupby("w") if 0 < g.y.mean() < 1]
    return float(np.mean(vals)) if vals else np.nan


def summary(y, p, ward=None) -> dict:
    out = {
        "prevalence": float(np.mean(y)),
        "pr_auc": pr_auc(y, p),
        "roc_auc": roc_auc(y, p),
        "recall@fpr10": recall_at_fpr(y, p),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "lift@10": float(alert_table(y, p, rates=(0.10,)).lift.iloc[0]),
    }
    if ward is not None:
        out["within_ward_lift"] = within_ward_lift(y, p, ward)
    return out
