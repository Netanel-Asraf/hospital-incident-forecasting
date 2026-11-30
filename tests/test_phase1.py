import numpy as np
import pandas as pd
import pytest

from hif.eval.harness import evaluate, paired_diff, run, summarize
from hif.eval.metrics import alert_table, pr_auc, within_ward_lift
from hif.eval.splits import rolling_origin
from hif.features import TaskSpec, feature_columns, make_table
from hif.models.baselines import Constant, GradientBoosting, WardRate, ladder
from hif.schema import Dataset
from hif.sim.hospital import SimConfig, simulate


@pytest.fixture(scope="module")
def ds():
    return simulate(SimConfig(n_days=730), seed=0).dataset


def blind_from(ds: Dataset, t: pd.Timestamp, keep_until: pd.Timestamp) -> Dataset:
    """Same period up to keep_until, but every event / context value at or after t deleted."""
    return Dataset(ds.events[ds.events.time < t], ds.context[ds.context.time < t],
                   ds.wards, ds.start, keep_until, ds.holidays)


# ---- leakage ------------------------------------------------------------------

@pytest.mark.parametrize("task", [TaskSpec(), TaskSpec(freq="8h", horizon=3, gap=1)])
def test_features_use_only_the_past(ds, task):
    """Deleting everything from time t onward must not change row t's features."""
    full = make_table(ds, task, drop_unlabeled=False)
    cols = feature_columns(full)
    for t in pd.to_datetime(["2024-06-01 00:00", "2025-03-15 08:00"]):
        if t not in set(full.time):
            continue
        cut = make_table(blind_from(ds, t, t + pd.Timedelta(days=1)), task, drop_unlabeled=False)
        a = full[full.time == t].set_index("ward")[cols]
        b = cut[cut.time == t].set_index("ward")[cols]
        pd.testing.assert_frame_equal(a, b.loc[a.index], check_dtype=False)


def test_no_hidden_truth_in_features(ds):
    assert not any("true" in c for c in feature_columns(make_table(ds)))


def test_target_definition(ds):
    task = TaskSpec(freq="D", horizon=2, gap=1)
    t = make_table(ds, task)
    er = t[t.ward == "ER"].set_index("time")
    ev = ds.events[ds.events.ward == "ER"].time.dt.floor("D").value_counts()
    day = er.index[10]
    want = sum(ev.get(day + pd.Timedelta(days=k), 0) for k in (1, 2))
    assert er.loc[day, "target_count"] == want


# ---- splits ---------------------------------------------------------------------

def test_rolling_origin_is_ordered_and_purged(ds):
    table = make_table(ds, TaskSpec(horizon=3))
    for f in rolling_origin(table.time, n_folds=3, purge=2):
        tr, te = table.time[f.train], table.time[f.test]
        assert tr.max() < te.min()
        assert (te.min() - tr.max()) >= pd.Timedelta(days=3)       # 2 purged bins + 1
        assert not (f.train & f.test).any()


# ---- metrics ---------------------------------------------------------------------

def test_constant_score_is_chance():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.1
    p = np.full(len(y), 0.3)
    assert pr_auc(y, p) == pytest.approx(y.mean(), abs=1e-9)
    assert alert_table(y, p).lift.between(0.6, 1.4).all()


def test_perfect_score():
    y = np.array([0, 0, 1, 0, 1])
    assert pr_auc(y, y) == 1.0


def test_ward_rate_has_no_within_ward_lift(ds):
    table = make_table(ds)
    tr, te = table[table.time < "2025-06-01"], table[table.time >= "2025-06-01"]
    p = WardRate().fit(tr).predict(te)
    assert within_ward_lift(te.target, p, te.ward) == pytest.approx(1.0)


# ---- harness ---------------------------------------------------------------------

def test_harness_runs_and_gbm_beats_constant():
    res = run(lambda s: simulate(SimConfig(n_days=1460), seed=s).dataset,
              lambda s: [Constant(), GradientBoosting(seed=s)], seeds=range(2), n_folds=2)
    assert len(res) == 2 * 2 * 2
    d = paired_diff(res, "gbm", "constant")
    assert d["mean"] > 0.05
    assert set(summarize(res).index) == {"constant", "gbm"}
