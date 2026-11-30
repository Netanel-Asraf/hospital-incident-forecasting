import numpy as np
import pandas as pd
import pytest

from hif.eval.harness import evaluate
from hif.features import TaskSpec, feature_columns, make_table, seq_columns, sequence_array
from hif.models.sequence import LSTMModel, MiniRocketModel
from hif.schema import Dataset
from hif.sim.hospital import SimConfig, simulate

TASK = TaskSpec(seq_len=14)


@pytest.fixture(scope="module")
def ds():
    return simulate(SimConfig(n_days=500), seed=0).dataset


@pytest.fixture(scope="module")
def table(ds):
    return make_table(ds, TASK)


def test_sequence_array_order(table):
    X, ch = sequence_array(table)
    assert X.shape == (len(table), len(ch), 14)
    assert ch[0] == "incidents"
    # newest step (last position) is lag 1; oldest is lag 14
    np.testing.assert_array_equal(X[:, 0, -1], table.inc_lag1.to_numpy())
    np.testing.assert_array_equal(X[:, 0, 0], table["seq__incidents__14"].to_numpy())


def test_seq_columns_are_not_tabular_features(table):
    assert not set(seq_columns(table)) & set(feature_columns(table))


def test_sequence_window_has_no_leakage(ds):
    full = make_table(ds, TASK, drop_unlabeled=False)
    t = pd.Timestamp("2024-09-01")
    cut = Dataset(ds.events[ds.events.time < t], ds.context[ds.context.time < t],
                  ds.wards, ds.start, t + pd.Timedelta(days=1), ds.holidays)
    b = make_table(cut, TASK, drop_unlabeled=False)
    cols = seq_columns(full)
    pd.testing.assert_frame_equal(full[full.time == t].set_index("ward")[cols],
                                  b[b.time == t].set_index("ward")[cols], check_dtype=False)


@pytest.mark.parametrize("model", [MiniRocketModel(n_kernels=500), LSTMModel(epochs=3)])
def test_sequence_models_run_in_harness(table, model):
    res, preds = evaluate(table, [model], TASK, n_folds=2)
    assert res.pr_auc.notna().all()
    assert preds.p.between(0, 1).all()
    assert res.pr_auc.mean() > res.prevalence.mean()        # better than chance
