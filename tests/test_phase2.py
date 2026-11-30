import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import PoissonRegressor

from hif.sim.config import NOT_ASSUMPTIONS, register_markdown, register_values, world_config, world_names
from hif.sim.hospital import SimConfig, simulate


# ---- the register is the single source of truth -------------------------------

def test_register_covers_every_parameter():
    reg = register_values()
    fields = {f.name for f in dataclasses.fields(SimConfig)} - NOT_ASSUMPTIONS
    assert fields == set(reg), f"missing: {fields - set(reg)}, extra: {set(reg) - fields}"


def test_register_matches_code_defaults():
    """If someone edits a default in code but not the register (or vice versa), fail."""
    base = world_config("base")
    default = SimConfig()
    for k in register_values():
        assert getattr(base, k) == getattr(default, k), k


@pytest.mark.parametrize("name", world_names())
def test_every_world_simulates(name):
    simulate(world_config(name, n_days=60), seed=0).dataset.validate()


def test_bad_world_and_override_rejected():
    with pytest.raises(KeyError):
        world_config("no_such_world")
    with pytest.raises(ValueError):
        SimConfig(ward_overrides={"ER": {"n_days": 3}})
    with pytest.raises(ValueError):
        SimConfig(ward_overrides={"Nowhere": {"b_crowd": 1}})
    with pytest.raises(ValueError):
        SimConfig(ward_overrides={"Psych": {"branching": 1.2}})


def test_register_renders():
    md = register_markdown()
    assert md.count("\n") >= 12 and "| A1 |" in md


# ---- recover the planted truth ------------------------------------------------

def _hourly_design(res):
    """Hourly table with the TRUE generating covariates (only possible in simulation)."""
    tr, ctx = res.truth, res.dataset.context
    d = tr.merge(ctx, on=["time", "ward"])
    hol = {pd.Timestamp(h) for h in res.dataset.holidays}
    X = pd.DataFrame({
        "crowding": d.crowding,
        "night": (d.time.dt.hour < 8).astype(float),
        "shortage": d.shortage,
        "holiday": d.time.dt.normalize().isin(hol).astype(float),
    })
    X = pd.concat([X, pd.get_dummies(d.ward, dtype=float)], axis=1)
    return X, d.recorded


def test_poisson_regression_recovers_planted_effects():
    cfg = world_config("no_contagion", n_days=1460)
    X, y = _hourly_design(simulate(cfg, seed=0))
    m = PoissonRegressor(alpha=0, fit_intercept=False, max_iter=1000).fit(X, y)
    coef = dict(zip(X.columns, m.coef_))
    assert coef["crowding"] == pytest.approx(cfg.b_crowd, abs=0.08)
    assert coef["night"] == pytest.approx(cfg.b_night, abs=0.15)
    assert coef["shortage"] == pytest.approx(cfg.b_short, abs=0.5)
    assert coef["ER"] == pytest.approx(np.log(0.10 / 8), abs=0.15)


def test_underreporting_rates():
    res = simulate(world_config("underreport", n_days=730), seed=0)
    t = res.truth
    night = t.time.dt.hour < 8
    assert t[night].recorded.sum() / t[night].true_count.sum() == pytest.approx(0.5, abs=0.05)
    assert t[~night].recorded.sum() / t[~night].true_count.sum() == pytest.approx(0.8, abs=0.05)
    assert len(res.dataset.events) == t.recorded.sum()


def test_drift_world_changes_rate():
    t = simulate(world_config("drift", n_days=1460), seed=0).truth
    yr = t.groupby(t.time.dt.year).true_rate.mean()
    assert yr[2025] > yr[2024]                       # trend up
    before = t[(t.time >= "2026-03-01") & (t.time < "2026-07-01")].true_rate.mean()
    after = t[(t.time >= "2026-07-01") & (t.time < "2026-11-01")].true_rate.mean()
    assert after < 0.8 * before                      # policy change visible


def test_ward_overrides_apply():
    cfg = world_config("ward_specific")
    assert cfg.for_ward("ER").b_crowd == 1.0
    assert cfg.for_ward("Surgery").b_crowd == cfg.b_crowd
    assert cfg.for_ward("Psych").branching == 0.6
