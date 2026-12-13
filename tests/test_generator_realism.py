"""The four realism mechanisms of the generator do what they claim:
ward- and crowding-dependent shortage, holidays starting at sunset,
per-group holiday effects, incident severity."""
import numpy as np
import pandas as pd
import pytest

from hif.calendars import holiday_dates
from hif.data.aggregate import aggregate
from hif.sim.hospital import SimConfig, simulate

FLAT = dict(b_crowd=0, b_night=0, b_short=0, branching=0)   # only holidays move the rate


def _at(truth, ward, stamp):
    return truth[(truth.ward == ward) & (truth.time == pd.Timestamp(stamp))].iloc[0]


# ---- shortage ---------------------------------------------------------------

def test_shortage_depends_on_ward_and_crowding():
    ctx = simulate(SimConfig(n_days=365), seed=0).dataset.context
    mean = ctx.groupby("ward").shortage.mean()
    assert mean["ER"] > mean["Psych"] > mean["Internal"] > mean["Surgery"]
    # without the crowding term the two are slightly NEGATIVELY correlated
    # (crowding peaks in the evening, shortage at night); the term must flip that
    off = simulate(SimConfig(n_days=365, short_crowd=0.0), seed=0).dataset.context
    for ward in ctx.ward.unique():
        on_w, off_w = ctx[ctx.ward == ward], off[off.ward == ward]
        assert on_w.crowding.corr(on_w.shortage) > 0.1
        assert on_w.crowding.corr(on_w.shortage) > off_w.crowding.corr(off_w.shortage) + 0.15


# ---- holidays: sunset start, per-group effects ------------------------------

def test_holiday_runs_sunset_to_sunset():
    # Yom Kippur 2024 = Sat 12 Oct -> holiday from Fri 11 Oct 18:00 to Sat 12 Oct 18:00
    t = simulate(SimConfig(n_days=366, start="2024-01-01", **FLAT), seed=0).truth
    assert _at(t, "ER", "2024-10-11 17:00").holiday == 0
    assert _at(t, "ER", "2024-10-11 18:00").holiday == 1
    assert _at(t, "ER", "2024-10-12 17:00").holiday == 1
    assert _at(t, "ER", "2024-10-12 18:00").holiday == 0
    civil = simulate(SimConfig(n_days=366, start="2024-01-01", holiday_start_hour=0, **FLAT), seed=0).truth
    assert _at(civil, "ER", "2024-10-11 20:00").holiday == 0
    assert _at(civil, "ER", "2024-10-12 20:00").holiday == 1


def test_each_holiday_group_has_its_own_effect():
    cfg = SimConfig(n_days=366, start="2024-01-01", holiday_start_hour=0,
                    b_holiday={"jewish": 0.8, "israeli": 0.0, "muslim": 0.4}, **FLAT)
    t = simulate(cfg, seed=0).truth
    er = t[t.ward == "ER"].set_index("time").true_rate / (cfg.base_rate_per_shift["ER"] / 8)
    day = er.index.date
    groups = {g: holiday_dates("2024-01-01", "2025-01-01", (g,)) for g in ("jewish", "israeli", "muslim")}
    only = lambda g: np.isin(day, list(groups[g] - set().union(*(v for k, v in groups.items() if k != g))))
    assert er[only("jewish")].to_numpy() == pytest.approx(np.exp(0.8))
    assert er[only("israeli")].to_numpy() == pytest.approx(1.0)
    assert er[only("muslim")].to_numpy() == pytest.approx(np.exp(0.4))
    assert er[~np.isin(day, list(set().union(*groups.values())))].to_numpy() == pytest.approx(1.0)


def test_b_holiday_number_means_all_groups():
    assert SimConfig(b_holiday=0.2).b_holiday == {"jewish": 0.2, "israeli": 0.2, "muslim": 0.2}
    assert SimConfig(b_holiday={"muslim": 0.5}).b_holiday == {"jewish": 0.0, "israeli": 0.0, "muslim": 0.5}
    with pytest.raises(ValueError):
        SimConfig(b_holiday={"christian": 0.5})
    with pytest.raises(ValueError):
        SimConfig(holiday_start_hour=24)


def test_aggregate_has_eve_and_group_flags():
    ds = simulate(SimConfig(n_days=366, start="2024-01-01"), seed=0).dataset
    day = aggregate(ds, "D")
    er = day[day.ward == "ER"].set_index("time")
    assert er.loc["2024-10-11", "holiday_eve"] == 1 and er.loc["2024-10-11", "holiday"] == 0
    assert er.loc["2024-10-12", "hol_jewish"] == 1 and er.loc["2024-10-12", "hol_muslim"] == 0
    assert er.loc["2024-05-14", "hol_israeli"] == 1                    # Yom HaAtzmaut


# ---- severity ---------------------------------------------------------------

def test_severity_follows_probs_without_contagion():
    ev = simulate(SimConfig(n_days=1460, branching=0), seed=0).dataset.events
    share = ev.severity.value_counts(normalize=True).sort_index()
    assert list(share.index) == [1, 2, 3]
    assert share.to_numpy() == pytest.approx([0.6, 0.3, 0.1], abs=0.03)
    with pytest.raises(ValueError):
        SimConfig(severity_probs=(0.5, 0.3, 0.1))


def test_escalation_makes_follow_up_incidents_worse():
    ev = simulate(SimConfig(n_days=1460, branching=0.6, b_sev_contagion=2.0), seed=0).dataset.events
    ev = ev.sort_values(["ward", "time"])
    gap = ev.groupby("ward").time.diff()
    soon = gap < pd.Timedelta(hours=6)
    isolated = gap > pd.Timedelta(days=3)
    assert ev[soon].severity.mean() > ev[isolated].severity.mean() + 0.1


def test_severe_incidents_recorded_more_often():
    res = simulate(SimConfig(n_days=1460, branching=0, report_prob=0.5, report_prob_severe=1.0), seed=0)
    ev = res.dataset.events
    # true mix 0.6 / 0.4; minor kept at 0.5 -> recorded minor share 0.3 / 0.7
    assert (ev.severity == 1).mean() == pytest.approx(0.3 / 0.7, abs=0.03)
    assert len(ev) == res.truth.recorded.sum()
