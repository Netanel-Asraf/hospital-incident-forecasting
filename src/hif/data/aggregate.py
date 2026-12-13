"""Turn a Dataset (event log + context) into a (ward, bin) count table.

This is where the unit and the time bin get chosen. The output is the
time series every model and baseline works on.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from hif.calendars import GROUPS, holiday_table
from hif.schema import Dataset


def freq_to_timedelta(freq: str) -> pd.Timedelta:
    """Fixed-length frequency string ("h", "8h", "D", "7D") -> Timedelta."""
    return pd.to_timedelta(freq if freq[0].isdigit() else "1" + freq)


def bin_start(time: pd.Series | pd.DatetimeIndex, freq: str, origin: str = "00:00") -> pd.Series:
    """Floor timestamps to bins of `freq`, with bins anchored at clock time `origin`.

    Example: freq="8h", origin="07:00" -> shifts 07-15, 15-23, 23-07.
    """
    off = pd.Timedelta(origin + ":00") if origin.count(":") == 1 else pd.Timedelta(origin)
    t = pd.Series(time)
    return (t - off).dt.floor(freq) + off


def aggregate(ds: Dataset, freq: str = "8h", origin: str = "00:00",
              context_agg: str = "mean") -> pd.DataFrame:
    """One row per (ward, bin) over the whole period, empty bins included.

    Columns: ward, time (bin start), incidents, <context columns aggregated>,
             holiday (1 if the bin starts on a holiday date),
             holiday_eve (1 if the NEXT date is a holiday: Hebrew / Hijri
                 days begin at sunset, so the evening before already counts),
             hol_<group> (holiday flag split by calendar group; a holiday
                 date that is in no computed group, e.g. from a hospital
                 file, only sets `holiday`).
    Only complete bins inside [start, end) are kept.
    """
    step = freq_to_timedelta(freq)
    first = bin_start(pd.Series([ds.start]), freq, origin).iloc[0]
    if first < ds.start:
        first += step
    bins = pd.date_range(first, ds.end, freq=freq, inclusive="left")
    bins = bins[bins + step <= ds.end]

    grid = pd.MultiIndex.from_product([ds.wards, bins], names=["ward", "time"])

    ev = ds.events.assign(time=bin_start(ds.events["time"], freq, origin).values)
    counts = ev.groupby(["ward", "time"]).size().reindex(grid, fill_value=0)
    out = counts.rename("incidents").to_frame()

    if ds.context_columns:
        ctx = ds.context.assign(time=bin_start(ds.context["time"], freq, origin).values)
        agg = ctx.groupby(["ward", "time"])[ds.context_columns].agg(context_agg)
        out = out.join(agg.reindex(grid))

    out = out.reset_index()
    day = out["time"].dt.date
    out["holiday"] = day.isin(ds.holidays).astype(int)
    out["holiday_eve"] = (day + dt.timedelta(days=1)).isin(ds.holidays).astype(int)
    groups = holiday_table(ds.start, ds.end + pd.Timedelta(days=1))
    for g in GROUPS:
        dates = set(groups.date[groups.group == g]) & set(ds.holidays)
        out[f"hol_{g}"] = day.isin(dates).astype(int)
    return out.sort_values(["ward", "time"]).reset_index(drop=True)
