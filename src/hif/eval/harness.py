"""One function that every experiment goes through.

Same table, same splits, same metrics for every model: the only thing that
changes between rows of the result is the model (and the seed).
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from hif.eval.metrics import summary
from hif.eval.splits import rolling_origin
from hif.features import TaskSpec, make_table
from hif.models.baselines import Model
from hif.schema import Dataset


def evaluate(table: pd.DataFrame, models: Iterable[Model], task: TaskSpec,
             n_folds: int = 4, test_frac: float = 0.125) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (metrics per model x fold, out-of-sample predictions)."""
    models = list(models)
    rows, preds = [], []
    for fold in rolling_origin(table.time, n_folds, test_frac, task.purge, task.freq):
        tr, te = table[fold.train], table[fold.test]
        for m in models:
            p = m.fit(tr).predict(te)
            rows.append({"model": m.name, "fold": fold.k, "cut": fold.cut.date(),
                         "n_train": len(tr), "n_test": len(te),
                         **summary(te.target, p, te.ward)})
            preds.append(pd.DataFrame({"model": m.name, "fold": fold.k, "ward": te.ward.values,
                                       "time": te.time.values, "y": te.target.values, "p": p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def run(make_dataset: Callable[[int], Dataset], make_models: Callable[[int], list[Model]],
        task: TaskSpec | None = None, seeds: Iterable[int] = range(5), **kw) -> pd.DataFrame:
    """Repeat `evaluate` over seeds (each seed = a new simulated world + model seed)."""
    task = task or TaskSpec()
    out = []
    for s in seeds:
        table = make_table(make_dataset(s), task)
        res, _ = evaluate(table, make_models(s), task, **kw)
        out.append(res.assign(seed=s))
    return pd.concat(out, ignore_index=True)


METRICS = ["pr_auc", "roc_auc", "recall@fpr10", "lift@10", "within_ward_lift", "brier"]


def summarize(results: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Mean and std over all (seed, fold) runs, models in ladder order."""
    order = list(dict.fromkeys(results.model))
    g = results.groupby("model")[list(metrics) + ["prevalence"]].agg(["mean", "std"])
    return g.loc[order]


def paired_diff(results: pd.DataFrame, a: str, b: str, metric: str = "pr_auc") -> pd.Series:
    """Metric(a) - metric(b) on identical (seed, fold) runs: is the gap bigger than the spread?"""
    piv = results.pivot_table(index=["seed", "fold"], columns="model", values=metric)
    d = piv[a] - piv[b]
    return pd.Series({"mean": d.mean(), "std": d.std(), "n": len(d), "share_a_wins": (d > 0).mean()})
