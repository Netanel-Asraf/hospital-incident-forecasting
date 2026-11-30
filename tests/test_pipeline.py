import numpy as np
import pandas as pd
import pytest

from hif.data.aggregate import aggregate, bin_start
from hif.eval.profile import profile
from hif.schema import Dataset, SchemaError
from hif.sim.hospital import SimConfig, simulate


@pytest.fixture(scope="module")
def sim():
    return simulate(SimConfig(n_days=365), seed=0)


# ---- schema -----------------------------------------------------------------

def test_simulator_output_follows_schema(sim):
    sim.dataset.validate()
    assert "true_rate" not in sim.dataset.context.columns      # no leakage by design
    assert "true_rate" not in sim.dataset.events.columns


def test_schema_rejects_missing_column(sim):
    ds = sim.dataset
    bad = Dataset(ds.events.drop(columns="ward"), ds.context, ds.wards, ds.start, ds.end)
    with pytest.raises(SchemaError):
        bad.validate()


def test_schema_rejects_unknown_ward(sim):
    ds = sim.dataset
    ev = ds.events.copy()
    ev.loc[0, "ward"] = "Nowhere"
    with pytest.raises(SchemaError):
        Dataset(ev, ds.context, ds.wards, ds.start, ds.end).validate()


# ---- simulator ----------------------------------------------------------------

def test_seed_reproducible():
    a = simulate(SimConfig(n_days=30), seed=5).dataset.events
    b = simulate(SimConfig(n_days=30), seed=5).dataset.events
    pd.testing.assert_frame_equal(a, b)


def test_branching_ratio_must_be_below_one():
    with pytest.raises(ValueError):
        SimConfig(branching=1.0)


def test_contagion_parametrisation():
    cfg = SimConfig(branching=0.375, half_life_h=11)
    d = cfg.decay_per_hour
    assert d ** 11 == pytest.approx(0.5)
    assert cfg.alpha_per_hour * d / (1 - d) == pytest.approx(0.375)


def test_mean_rate_close_to_target():
    # without contagion and effects, mean per shift must equal the base rate
    cfg = SimConfig(n_days=2000, b_crowd=0, b_night=0, b_short=0, b_holiday=0, branching=0)
    p = profile(simulate(cfg, seed=1).dataset)
    for ward, base in cfg.base_rate_per_shift.items():
        assert p.loc[ward, "mean_per_shift"] == pytest.approx(base, rel=0.1)


# ---- aggregation ------------------------------------------------------------

def test_aggregation_conserves_events(sim):
    for freq in ("h", "8h", "D"):
        agg = aggregate(sim.dataset, freq)
        assert agg.incidents.sum() == len(sim.dataset.events)


def test_aggregation_has_full_grid(sim):
    agg = aggregate(sim.dataset, "D")
    assert len(agg) == 365 * len(sim.dataset.wards)
    assert agg.isna().sum().sum() == 0


def test_shift_origin():
    t = pd.Series(pd.to_datetime(["2024-01-01 06:59", "2024-01-01 07:00", "2024-01-01 23:30"]))
    got = bin_start(t, "8h", "07:00")
    want = pd.to_datetime(["2023-12-31 23:00", "2024-01-01 07:00", "2024-01-01 23:00"])
    assert list(got) == list(want)


# ---- profile detects planted structure --------------------------------------

def test_profile_detects_contagion():
    on = profile(simulate(SimConfig(n_days=1460), seed=3).dataset)
    off = profile(simulate(SimConfig(n_days=1460, branching=0.0), seed=3).dataset)
    assert on.loc["ALL", "acf_lag1_shift"] > off.loc["ALL", "acf_lag1_shift"]
    assert on.loc["ALL", "dispersion_day"] > off.loc["ALL", "dispersion_day"]


def test_profile_detects_night_effect():
    p = profile(simulate(SimConfig(n_days=1460), seed=3).dataset)
    flat = profile(simulate(SimConfig(n_days=1460, b_night=0, b_short=0), seed=3).dataset)
    assert p.loc["ALL", "shift0_vs_shift1"] > flat.loc["ALL", "shift0_vs_shift1"]
