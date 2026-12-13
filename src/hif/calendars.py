"""Israeli holiday calendar and Hebrew-calendar date fields.

Jewish holidays and Israeli national days are fixed on the HEBREW calendar,
so their Gregorian dates move every year (by up to ~a month, with a 13th
month in leap years). Muslim holidays are fixed on the HIJRI (lunar) calendar
and drift ~11 days earlier each Gregorian year. Both are computed here, for
any date range, instead of being hard-coded.

Groups (pick any subset with `holiday_table(..., groups=...)`):
  jewish  : the rest days (yom tov) - Rosh Hashana (2 days), Yom Kippur,
            Sukkot I, Shemini Atzeret / Simchat Torah, Pesach I and VII,
            Shavuot - plus Purim.
  israeli : Yom HaShoah, Yom HaZikaron, Yom HaAtzmaut, Yom Yerushalayim,
            with the official date shifts that keep them off Friday/Saturday
            (and off Sunday/Monday where the rules say so).
  muslim  : Eid al-Fitr (3 days), Eid al-Adha (4 days), Islamic New Year,
            Mawlid. Dates use the Umm al-Qura calendar; local observance in
            Israel depends on moon sighting and can differ by one day.

Days are civil (midnight-to-midnight) dates. Hebrew and Hijri days actually
begin at sunset the evening before; that is not modelled.

Hebrew date fields (`hebrew_date_fields`): heb_month uses pyluach's
numbering - Nisan = 1 ... Adar = 12, and in leap years Adar I = 12,
Adar II = 13. Tishrei (the High Holidays) is month 7.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import pandas as pd
from hijridate import Gregorian, Hijri
from pyluach import dates as heb

GROUPS = ("jewish", "israeli", "muslim")

# pyluach festival name -> our name. Only the rest days of each festival are kept.
_JEWISH_REST = {"Rosh Hashana": "Rosh Hashana", "Yom Kippur": "Yom Kippur", "Succos": "Sukkot",
                "Shmini Atzeres": "Shemini Atzeret", "Pesach": "Pesach", "Shavuos": "Shavuot"}

# (hijri month, first day, n days, name)
_MUSLIM = [(10, 1, 3, "Eid al-Fitr"), (12, 10, 4, "Eid al-Adha"),
           (1, 1, 1, "Islamic New Year"), (3, 12, 1, "Mawlid")]


def holiday_table(start, end, groups=GROUPS) -> pd.DataFrame:
    """All holiday days in [start, end): columns date (datetime.date), name, group.

    A date can appear twice if two groups' holidays coincide.
    """
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    bad = set(groups) - set(GROUPS)
    if bad:
        raise ValueError(f"unknown holiday groups {sorted(bad)}; have {GROUPS}")
    rows = []
    if "jewish" in groups:
        rows += _jewish(start, end)
    if "israeli" in groups:
        rows += _israeli(start, end)
    if "muslim" in groups:
        rows += _muslim(start, end)
    df = pd.DataFrame(rows, columns=["date", "name", "group"])
    df = df[(df.date >= start) & (df.date < end)]
    return df.sort_values(["date", "group"]).reset_index(drop=True)


def holiday_dates(start, end, groups=GROUPS) -> set[dt.date]:
    return set(holiday_table(start, end, groups).date)


def hebrew_date_fields(times) -> pd.DataFrame:
    """heb_year, heb_month, heb_day for each timestamp (civil date, see module doc)."""
    d = pd.Series(pd.to_datetime(times)).dt.normalize()
    uniq = d.drop_duplicates()
    table = pd.DataFrame([_heb(t.date()) for t in uniq], index=uniq.values,
                         columns=["heb_year", "heb_month", "heb_day"])
    return table.reindex(d.values).reset_index(drop=True)


# ---- internals -------------------------------------------------------------

@lru_cache(maxsize=None)
def _heb(day: dt.date) -> tuple[int, int, int]:
    h = heb.GregorianDate(day.year, day.month, day.day).to_heb()
    return h.year, h.month, h.day


def _days(start: dt.date, end: dt.date):
    d = start
    while d < end:
        yield d
        d += dt.timedelta(days=1)


def _jewish(start, end):
    rows = []
    for d in _days(start, end):
        h = heb.GregorianDate(d.year, d.month, d.day).to_heb()
        rest = h.festival(israel=True, include_working_days=False)
        if rest in _JEWISH_REST:
            rows.append((d, _JEWISH_REST[rest], "jewish"))
        elif h.festival(israel=True) == "Purim":
            rows.append((d, "Purim", "jewish"))
    return rows


def _israeli(start, end):
    rows = []
    for hy in range(_heb(start)[0], _heb(end)[0] + 1):
        rows += [(_yom_hashoah(hy), "Yom HaShoah", "israeli"),
                 *[(d, n, "israeli") for d, n in _zikaron_atzmaut(hy)],
                 (heb.HebrewDate(hy, 2, 28).to_pydate(), "Yom Yerushalayim", "israeli")]
    return rows


def _yom_hashoah(hy: int) -> dt.date:
    d = heb.HebrewDate(hy, 1, 27).to_pydate()          # 27 Nisan
    if d.weekday() == 4:                                 # Friday -> Thursday
        d -= dt.timedelta(days=1)
    elif d.weekday() == 6:                               # Sunday -> Monday
        d += dt.timedelta(days=1)
    return d


def _zikaron_atzmaut(hy: int):
    a = heb.HebrewDate(hy, 2, 5).to_pydate()            # 5 Iyar
    if a.weekday() == 4:                                 # Friday -> Thursday
        a -= dt.timedelta(days=1)
    elif a.weekday() == 5:                               # Saturday -> Thursday
        a -= dt.timedelta(days=2)
    elif a.weekday() == 0:                               # Monday -> Tuesday (Zikaron off Sunday)
        a += dt.timedelta(days=1)
    return [(a - dt.timedelta(days=1), "Yom HaZikaron"), (a, "Yom HaAtzmaut")]


def _muslim(start, end):
    rows = []
    first = Gregorian(start.year, start.month, start.day).to_hijri().year
    last = Gregorian(end.year, end.month, end.day).to_hijri().year
    for hy in range(first, last + 1):
        for month, day, n, name in _MUSLIM:
            d0 = Hijri(hy, month, day).to_gregorian()
            d0 = dt.date(d0.year, d0.month, d0.day)
            rows += [(d0 + dt.timedelta(days=k), name, "muslim") for k in range(n)]
    return rows
