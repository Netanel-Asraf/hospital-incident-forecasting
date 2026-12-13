import datetime as dt

import pandas as pd
import pytest

from hif.calendars import hebrew_date_fields, holiday_dates, holiday_table
from hif.sim.hospital import SimConfig, simulate


def _named(df, name):
    return sorted(df[df.name == name].date)


def test_known_dates_2024_2025():
    t = holiday_table("2024-01-01", "2026-01-01")
    D = dt.date
    assert _named(t, "Rosh Hashana") == [D(2024, 10, 3), D(2024, 10, 4), D(2025, 9, 23), D(2025, 9, 24)]
    assert _named(t, "Yom Kippur") == [D(2024, 10, 12), D(2025, 10, 2)]
    assert D(2024, 4, 23) in _named(t, "Pesach") and D(2025, 4, 13) in _named(t, "Pesach")
    # national days with the official shifts: 2024 moved Mon->Tue, 2025 moved Fri->Thu
    assert _named(t, "Yom HaAtzmaut") == [D(2024, 5, 14), D(2025, 5, 1)]
    assert _named(t, "Yom HaZikaron") == [D(2024, 5, 13), D(2025, 4, 30)]
    assert _named(t, "Yom HaShoah") == [D(2024, 5, 6), D(2025, 4, 24)]
    assert _named(t, "Eid al-Fitr")[0] == D(2024, 4, 10)
    assert _named(t, "Eid al-Adha")[0] == D(2024, 6, 16)


def test_groups_filter():
    allh = holiday_dates("2024-01-01", "2025-01-01")
    jew = holiday_dates("2024-01-01", "2025-01-01", groups=("jewish",))
    mus = holiday_dates("2024-01-01", "2025-01-01", groups=("muslim",))
    assert jew < allh and mus < allh and not (jew & mus)
    with pytest.raises(ValueError):
        holiday_table("2024-01-01", "2025-01-01", groups=("christian",))


def test_hebrew_fields():
    h = hebrew_date_fields(pd.to_datetime(["2024-10-03 05:00", "2024-10-03 20:00", "2025-03-14 00:00"]))
    assert h.iloc[0].tolist() == [5785, 7, 1]          # 1 Tishrei 5785 = Rosh Hashana
    assert h.iloc[1].tolist() == h.iloc[0].tolist()     # civil date, not sunset
    assert h.iloc[2].tolist() == [5785, 12, 14]         # 14 Adar = Purim


def test_simulator_uses_real_calendar():
    res = simulate(SimConfig(n_days=366, start="2024-01-01"), seed=0)
    assert res.dataset.holidays == holiday_dates("2024-01-01", "2025-01-01")
    res2 = simulate(SimConfig(n_days=366, start="2024-01-01"), seed=1)
    assert res2.dataset.holidays == res.dataset.holidays     # no longer random per seed
    with pytest.raises(ValueError):
        SimConfig(holiday_groups=("christian",))
