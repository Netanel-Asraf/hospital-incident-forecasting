"""Time-ordered splits. Never shuffle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class Fold:
    k: int
    cut: pd.Timestamp          # first test time
    train: np.ndarray          # boolean masks over the table rows
    test: np.ndarray


def rolling_origin(times: pd.Series, n_folds: int = 4, test_frac: float = 0.125,
                   purge: int = 0, freq: str = "D") -> Iterator[Fold]:
    """Walk-forward validation.

    The last n_folds * test_frac of the timeline is split into n_folds
    consecutive test blocks. Fold k trains on everything before its block
    (expanding window) and tests on the block.

    purge: drop the last `purge` bins of training, because those rows'
    targets reach into the test block (TaskSpec.purge).
    """
    from hif.data.aggregate import freq_to_timedelta

    times = pd.Series(times).reset_index(drop=True)
    uniq = np.sort(times.unique())
    n = len(uniq)
    block = int(n * test_frac)
    if block < 1 or n_folds * block >= n:
        raise ValueError("not enough time points for these folds")
    step = freq_to_timedelta(freq)
    for k in range(n_folds):
        start = n - (n_folds - k) * block
        cut = pd.Timestamp(uniq[start])
        stop = pd.Timestamp(uniq[start + block]) if start + block < n else None
        train = (times < cut - purge * step).to_numpy()
        test = times >= cut
        if stop is not None:
            test = test & (times < stop)
        test = test.to_numpy()
        yield Fold(k, cut, train, test)
