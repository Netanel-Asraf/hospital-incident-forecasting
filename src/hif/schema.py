"""The data contract.

Every data source (the synthetic generator now, the hospital loader later)
must produce a `Dataset` in exactly this shape. Everything downstream
(aggregation, features, models, evaluation) depends only on this contract,
never on where the data came from.

Tables
------
events   : one row per violent incident.
           required: time (datetime64, tz-naive, local hospital time), ward (str)
           optional: any extra columns (e.g. severity). Downstream code must
           not rely on optional columns unless it checks for them.

context  : one row per (ward, time) at the source's native resolution
           (hourly for the simulator). Covariates that are KNOWN AT THAT TIME,
           e.g. crowding, staff shortage. May be empty if the source has none.
           required: time, ward; every other column must be numeric.

holidays : set of calendar dates (datetime.date) that are holidays.

Ground truth that only a simulator knows (the hidden incident rate) is NOT
part of the contract. Generators return it separately, so it can never leak
into features by accident.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import pandas as pd

EVENT_COLUMNS = ("time", "ward")
CONTEXT_KEYS = ("time", "ward")


class SchemaError(ValueError):
    """Raised when a table does not follow the data contract."""


def _check_keys(df: pd.DataFrame, name: str, keys: tuple[str, ...]) -> None:
    missing = [c for c in keys if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing required columns {missing}")
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        raise SchemaError(f"{name}.time must be datetime64, got {df['time'].dtype}")
    if getattr(df["time"].dt, "tz", None) is not None:
        raise SchemaError(f"{name}.time must be tz-naive local time")
    if df[list(keys)].isna().any().any():
        raise SchemaError(f"{name}: null values in {list(keys)}")
    if not (pd.api.types.is_string_dtype(df["ward"]) or df["ward"].dtype == object):
        raise SchemaError(f"{name}.ward must be strings, got {df['ward'].dtype}")


def validate_events(events: pd.DataFrame) -> None:
    _check_keys(events, "events", EVENT_COLUMNS)


def validate_context(context: pd.DataFrame) -> None:
    _check_keys(context, "context", CONTEXT_KEYS)
    if context.duplicated(list(CONTEXT_KEYS)).any():
        raise SchemaError("context: duplicate (ward, time) rows")
    for col in context.columns:
        if col in CONTEXT_KEYS:
            continue
        if not pd.api.types.is_numeric_dtype(context[col]):
            raise SchemaError(f"context.{col} must be numeric, got {context[col].dtype}")


@dataclass
class Dataset:
    events: pd.DataFrame
    context: pd.DataFrame
    wards: list[str]
    start: pd.Timestamp
    end: pd.Timestamp                      # exclusive
    holidays: set[dt.date] = field(default_factory=set)

    def validate(self) -> "Dataset":
        validate_events(self.events)
        validate_context(self.context)
        if not self.start < self.end:
            raise SchemaError("start must be before end")
        for name, df in (("events", self.events), ("context", self.context)):
            unknown = set(df["ward"].unique()) - set(self.wards)
            if unknown:
                raise SchemaError(f"{name}: wards not in Dataset.wards: {sorted(unknown)}")
            if len(df) and (df["time"].min() < self.start or df["time"].max() >= self.end):
                raise SchemaError(f"{name}: times outside [start, end)")
        return self

    @property
    def context_columns(self) -> list[str]:
        return [c for c in self.context.columns if c not in CONTEXT_KEYS]
