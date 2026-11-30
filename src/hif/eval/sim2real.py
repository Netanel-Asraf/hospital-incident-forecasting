"""Sim-to-real test: how much does the simulator mislead?

Three training regimes, all scored on the SAME real test blocks
(rolling-origin folds over the real data):

  real      : train on real data before the cut (the honest standard)
  sim       : train only on simulated data, never see real data
  sim+real  : real training data plus a simulated period appended before it
              (data augmentation; useful if the real history is short)

gap = score(real) - score(sim) is the measure of how wrong the simulator is
*for the task*; a profile can match while the task-relevant structure doesn't.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from hif.eval.metrics import summary
from hif.eval.splits import rolling_origin
from hif.features import TaskSpec, make_table
from hif.models.baselines import Model
from hif.schema import Dataset


def sim_to_real(real: Dataset, sim: Dataset, make_models: Callable[[], list[Model]],
                task: TaskSpec | None = None, n_folds: int = 4, test_frac: float = 0.125) -> pd.DataFrame:
    task = task or TaskSpec()
    if set(sim.wards) != set(real.wards):
        raise ValueError(f"wards differ: sim {sim.wards} vs real {real.wards}")
    real_t = make_table(real, task)
    sim_t = make_table(sim, task)
    # augmentation copy: shift the simulated period so it ends where real data starts
    shift = real.start - sim.end
    sim_before = sim_t.assign(time=sim_t.time + shift)

    rows = []
    for fold in rolling_origin(real_t.time, n_folds, test_frac, task.purge, task.freq):
        tr, te = real_t[fold.train], real_t[fold.test]
        regimes = {"real": tr, "sim": sim_t, "sim+real": pd.concat([sim_before, tr], ignore_index=True)}
        for regime, train in regimes.items():
            for m in make_models():
                p = m.fit(train).predict(te)
                rows.append({"regime": regime, "model": m.name, "fold": fold.k,
                             "n_train": len(train), **summary(te.target, p, te.ward)})
    return pd.DataFrame(rows)
