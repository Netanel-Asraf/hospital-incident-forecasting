"""Turn a Dataset into a supervised table: one row per (ward, bin).

Timing convention (the most important thing in this file):
    Row (ward, t) is a prediction made at the START of bin t.
    - Features may use only bins strictly before t (shift >= 1),
      plus calendar facts about bin t that are known in advance.
    - Target = incidents in bins [t + gap, t + gap + horizon).
      gap=0, horizon=1 with daily bins = "at midnight, predict today".
    Context covariates of bin t itself (e.g. today's crowding) are NOT
    known at the start of t, so they only enter lagged.

Calendar features of bin t come from two calendars: Gregorian (dow, month)
and Hebrew (heb_month, heb_day), because Jewish holidays and the seasons
around them (High Holidays, Pesach) follow the Hebrew calendar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hif.calendars import hebrew_date_fields
from hif.data.aggregate import aggregate, freq_to_timedelta
from hif.schema import Dataset


@dataclass
class TaskSpec:
    freq: str = "D"            # time bin
    origin: str = "00:00"      # bin anchor (shift start)
    horizon: int = 1           # bins covered by the target
    gap: int = 0               # bins between prediction time and target window
    n_lags: int = 7
    windows: tuple[int, ...] = (7, 28)
    context_window: int = 3    # bins averaged for lagged context
    seq_len: int = 0           # >0: add raw windows (seq__<channel>__<k>) for sequence models

    @property
    def purge(self) -> int:
        """Bins a train row's target reaches past its own time (for split purging)."""
        return self.gap + self.horizon - 1


CALENDAR = ["dow", "month", "heb_month", "heb_day", "holiday", "holiday_eve",
            "hol_jewish", "hol_israeli", "hol_muslim", "bin_of_day"]


def make_table(ds: Dataset, task: TaskSpec | None = None,
               drop_unlabeled: bool = True) -> pd.DataFrame:
    """drop_unlabeled=False keeps the latest rows whose target is still in the
    future (target = NaN): those are the rows you predict on in production."""
    task = task or TaskSpec()
    agg = aggregate(ds, task.freq, task.origin)
    ctx_cols = ds.context_columns

    out = []
    for ward, w in agg.groupby("ward", sort=False):
        w = w.sort_values("time").reset_index(drop=True)
        inc = w["incidents"]
        f = {"ward": ward, "time": w["time"]}
        for k in range(1, task.n_lags + 1):
            f[f"inc_lag{k}"] = inc.shift(k)
        for win in task.windows:
            f[f"inc_sum{win}"] = inc.shift(1).rolling(win).sum()
        f["bins_since_inc"] = _bins_since_last(inc.to_numpy())
        for c in ctx_cols:
            f[f"{c}_lag1"] = w[c].shift(1)
            f[f"{c}_mean{task.context_window}"] = w[c].shift(1).rolling(task.context_window).mean()

        for k in range(1, task.seq_len + 1):
            f[f"seq__incidents__{k}"] = inc.shift(k)
            for c in ctx_cols:
                f[f"seq__{c}__{k}"] = w[c].shift(k)

        fut = sum(inc.shift(-(task.gap + j)) for j in range(task.horizon))
        f["target_count"] = fut
        for c in ("holiday", "holiday_eve", "hol_jewish", "hol_israeli", "hol_muslim"):
            f[c] = w[c]
        out.append(pd.DataFrame(f))

    data = pd.concat(out, ignore_index=True)

    # hospital-wide signal: all wards' incidents in the previous bin
    tot = agg.groupby("time").incidents.sum().shift(1).rename("hosp_inc_lag1")
    data = data.merge(tot, left_on="time", right_index=True, how="left")

    step = freq_to_timedelta(task.freq)
    data = data.assign(
        dow=data.time.dt.dayofweek,
        month=data.time.dt.month,
        bin_of_day=((data.time - data.time.dt.normalize()) // step).astype(int),
        ward_code=pd.Categorical(data.ward, categories=ds.wards).codes,
    )
    heb = hebrew_date_fields(data.time)
    data["heb_month"] = heb["heb_month"].to_numpy()
    data["heb_day"] = heb["heb_day"].to_numpy()

    data = data.dropna(subset=feature_columns(data) + seq_columns(data)).reset_index(drop=True)
    if drop_unlabeled:
        data = data.dropna(subset=["target_count"]).reset_index(drop=True)
    data["target"] = (data.target_count > 0).astype(int).where(data.target_count.notna())
    return data.sort_values(["time", "ward"]).reset_index(drop=True)


def feature_columns(data: pd.DataFrame) -> list[str]:
    exclude = {"ward", "time", "target", "target_count"}
    return [c for c in data.columns if c not in exclude and not c.startswith("seq__")]


def seq_columns(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c.startswith("seq__")]


def sequence_array(data: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """(n_rows, n_channels, seq_len) array, time running oldest -> newest."""
    cols = seq_columns(data)
    if not cols:
        raise ValueError("table has no sequence columns; build it with TaskSpec(seq_len=...)")
    channels = list(dict.fromkeys(c.split("__")[1] for c in cols))
    L = max(int(c.split("__")[2]) for c in cols)
    X = np.stack([data[[f"seq__{ch}__{k}" for k in range(L, 0, -1)]].to_numpy(float)
                  for ch in channels], axis=1)
    return X, channels


def _bins_since_last(x: np.ndarray, cap: int = 60) -> np.ndarray:
    """For each t: bins since the last incident strictly before t (capped)."""
    out = np.full(len(x), float(cap))
    last = None
    for t in range(len(x)):
        if last is not None:
            out[t] = min(t - last, cap)
        if x[t] > 0:
            last = t
    return out
