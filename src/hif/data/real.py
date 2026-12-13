"""THE entry point for real hospital data.

Turns the hospital's export (CSV / Excel) into a `Dataset` that follows the
data contract. Nothing downstream changes when real data arrives: only this
file's config (configs/real_data.yaml) is filled in.

What it handles:
  - column names     : you map the hospital's names to ours in the config
  - ward names       : map e.g. "מיון" -> "ER"; unmapped wards are dropped and reported
  - incident filter  : keep only rows whose type column is in a list (e.g. violence only)
  - time zones       : tz-aware times are converted to local Asia/Jerusalem and made naive
  - duplicates       : exact duplicate rows are dropped and reported
  - context          : optional second file with per-(ward, time) numeric covariates
  - holidays         : optional file with one date per row; if none is given, the
                       computed Israeli calendar (hif.calendars) is used

Everything it does is written to a LoadReport, so data-cleaning decisions
are visible and can be reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from hif.calendars import holiday_dates
from hif.schema import Dataset

LOCAL_TZ = "Asia/Jerusalem"


@dataclass
class LoadReport:
    lines: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.lines.append(msg)

    def __str__(self) -> str:
        return "\n".join(f"- {x}" for x in self.lines)


def _read(path: str | Path, **kw) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, **kw)
    return pd.read_csv(path, **kw)


def _parse_time(s: pd.Series, fmt: str | None, dayfirst: bool) -> pd.Series:
    """ISO strings (2024-05-06...) are detected and never read day-first."""
    first = s.dropna().astype(str).head(1)
    if fmt is None and len(first) and first.str.match(r"^\d{4}-\d{2}-\d{2}").iloc[0]:
        fmt, dayfirst = "ISO8601", False
    t = pd.to_datetime(s, format=fmt, dayfirst=dayfirst, errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    return t


def load_real(cfg: dict | str | Path, base_dir: str | Path | None = None) -> tuple[Dataset, LoadReport]:
    """cfg: dict or path to a YAML file like configs/real_data.yaml."""
    if not isinstance(cfg, dict):
        base_dir = base_dir or Path(cfg).parent
        cfg = yaml.safe_load(Path(cfg).read_text())
    base = Path(base_dir or ".")
    rep = LoadReport()
    E = cfg["events"]

    # ---- events ----------------------------------------------------------
    raw = _read(base / E["path"])
    rep.add(f"events file: {len(raw)} rows, columns {list(raw.columns)}")
    if "type_column" in E:
        keep = set(E["keep_types"])
        mask = raw[E["type_column"]].isin(keep)
        rep.add(f"incident-type filter on '{E['type_column']}': kept {mask.sum()} / {len(raw)}")
        raw = raw[mask]

    ev = pd.DataFrame({
        "time": _parse_time(raw[E["time_column"]], E.get("time_format"), E.get("dayfirst", True)),
        "ward_raw": raw[E["ward_column"]].astype(str).str.strip(),
    })
    for ours, theirs in (E.get("extra_columns") or {}).items():
        ev[ours] = raw[theirs].values
    if E.get("id_column"):
        ev["_id"] = raw[E["id_column"]].values

    bad_t = ev.time.isna()
    if bad_t.any():
        rep.add(f"unparseable times dropped: {bad_t.sum()} (e.g. {raw[E['time_column']][bad_t.values].head(3).tolist()})")
        ev = ev[~bad_t]

    ward_map = cfg.get("ward_map") or {}
    ev["ward"] = ev.ward_raw.map(ward_map) if ward_map else ev.ward_raw
    unmapped = ev.ward.isna()
    if unmapped.any():
        counts = ev.ward_raw[unmapped].value_counts().head(10).to_dict()
        rep.add(f"rows with unmapped ward dropped: {unmapped.sum()} {counts}")
        ev = ev[~unmapped]
    ev = ev.drop(columns="ward_raw")

    # with an incident id: duplicates = same id. Without: identical rows, which can
    # also remove genuinely distinct incidents logged in the same minute.
    dups = ev.duplicated(subset=["_id"]) if "_id" in ev else ev.duplicated()
    if dups.any():
        how = "same incident id" if "_id" in ev else "identical rows (no id_column given; may merge distinct incidents)"
        rep.add(f"duplicate events dropped ({how}): {dups.sum()}")
        ev = ev[~dups]
    ev = ev.drop(columns="_id", errors="ignore")

    wards = cfg.get("wards") or sorted(ev.ward.unique())
    ev = ev[ev.ward.isin(wards)]

    start = pd.Timestamp(cfg["start"]) if cfg.get("start") else ev.time.min().normalize()
    end = pd.Timestamp(cfg["end"]) if cfg.get("end") else ev.time.max().normalize() + pd.Timedelta(days=1)
    outside = (ev.time < start) | (ev.time >= end)
    if outside.any():
        rep.add(f"events outside [{start.date()}, {end.date()}) dropped: {outside.sum()}")
        ev = ev[~outside]

    # ---- context (optional) ------------------------------------------------
    C = cfg.get("context")
    if C:
        craw = _read(base / C["path"])
        ctx = pd.DataFrame({
            "time": _parse_time(craw[C["time_column"]], C.get("time_format"), C.get("dayfirst", True)),
            "ward": craw[C["ward_column"]].astype(str).str.strip().map(lambda w: ward_map.get(w, w) if ward_map else w),
        })
        for ours, theirs in C["columns"].items():
            ctx[ours] = pd.to_numeric(craw[theirs], errors="coerce")
        n0 = len(ctx)
        ctx = ctx.dropna(subset=["time", "ward"])
        ctx = ctx[ctx.ward.isin(wards) & (ctx.time >= start) & (ctx.time < end)]
        ctx = ctx.groupby(["ward", "time"], as_index=False).mean()
        rep.add(f"context: {len(ctx)} rows kept of {n0}; columns {list(C['columns'])}; "
                f"missing values: {ctx[list(C['columns'])].isna().sum().to_dict()}")
        ctx = ctx.dropna()
    else:
        ctx = pd.DataFrame({"time": pd.Series(dtype="datetime64[ns]"), "ward": pd.Series(dtype=str)})
        rep.add("context: none (models will use incident history and calendar only)")

    # ---- holidays ----------------------------------------------------------
    holidays = set()
    if cfg.get("holidays"):
        h = _read(base / cfg["holidays"]["path"])
        H = cfg["holidays"]
        hd = _parse_time(h[H["date_column"]], H.get("time_format"), H.get("dayfirst", True)).dropna()
        holidays = set(hd.dt.date)
        rep.add(f"holidays: {len(holidays)} dates")
    else:
        holidays = holiday_dates(start, end)
        rep.add(f"holidays: no file given; using the computed Israeli calendar "
                f"(Jewish, national, Muslim): {len(holidays)} dates")

    ds = Dataset(ev.sort_values(["time", "ward"]).reset_index(drop=True), ctx.reset_index(drop=True),
                 list(wards), start, end, holidays).validate()
    per_ward = ds.events.ward.value_counts().reindex(ds.wards, fill_value=0).to_dict()
    rep.add(f"RESULT: {len(ds.events)} events, {(end - start).days} days, per ward {per_ward}")
    return ds, rep
