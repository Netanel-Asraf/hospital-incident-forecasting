"""A statistical 'fingerprint' of an incident dataset.

Runs on ANY Dataset (synthetic or real), so the two can be compared with
the same numbers. Differences only count if they exceed the seed-to-seed
spread of the simulator (see `profile_spread`).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from hif.data.aggregate import aggregate
from hif.schema import Dataset


def profile(ds: Dataset, shift_origin: str = "00:00") -> pd.DataFrame:
    """Rows = wards (+ 'ALL'), columns = profile statistics.

    Shift 0 is the first 8h shift of the day starting at `shift_origin`
    (night shift when origin is 00:00).
    """
    shifts = aggregate(ds, "8h", shift_origin)
    days = aggregate(ds, "D")
    shifts["shift"] = ((shifts.time - shifts.time.dt.normalize()
                        - pd.Timedelta(shift_origin + ":00")).dt.total_seconds() // 28800 % 3).astype(int)

    rows = {}
    for ward in ds.wards + ["ALL"]:
        if ward == "ALL":
            s = shifts.groupby("time").incidents.sum().to_frame()
            s["shift"] = shifts.groupby("time")["shift"].first()
            dly = days.groupby("time").incidents.sum()
        else:
            s = shifts[shifts.ward == ward]
            dly = days[days.ward == ward].incidents
        x = s.incidents.to_numpy(float)
        ev = ds.events if ward == "ALL" else ds.events[ds.events.ward == ward]
        by_shift = s.groupby("shift").incidents.mean()
        rows[ward] = {
            "mean_per_shift": x.mean(),
            "share_zero_days": (dly == 0).mean(),
            "dispersion_day": dly.var() / dly.mean() if dly.mean() > 0 else np.nan,
            "acf_lag1_shift": np.corrcoef(x[:-1], x[1:])[0, 1] if x.std() > 0 else np.nan,
            "shift0_vs_shift1": by_shift.get(0, np.nan) / by_shift.get(1, np.nan),
            "acf_lag3_shift": np.corrcoef(x[:-3], x[3:])[0, 1] if x.std() > 0 else np.nan,
            "repeat_24h": _repeat_share(ev, "24h"),
            "n_events": int(x.sum()),
        }
    return pd.DataFrame(rows).T


def _repeat_share(ev: pd.DataFrame, within: str) -> float:
    """Share of incidents preceded by another incident in the same ward within `within`."""
    if len(ev) < 2:
        return np.nan
    gaps = ev.sort_values("time").groupby("ward").time.diff()
    return float((gaps <= pd.Timedelta(within)).mean())


def profile_spread(make_ds: Callable[[int], Dataset], seeds=range(5)) -> pd.DataFrame:
    """Mean and std of each profile statistic across seeds (the 'natural wobble')."""
    stacked = pd.concat({s: profile(make_ds(s)) for s in seeds}, names=["seed", "ward"])
    return stacked.groupby(level="ward").agg(["mean", "std"])
