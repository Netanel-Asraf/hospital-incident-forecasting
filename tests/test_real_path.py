"""The real-data path, rehearsed on a fake hospital export."""
import dataclasses
import sys
from pathlib import Path

import pandas as pd
import pytest

from hif.data.real import load_real
from hif.eval.compare import compare, distance
from hif.eval.profile import profile
from hif.eval.sim2real import sim_to_real
from hif.features import TaskSpec
from hif.models.baselines import Logistic, WardRate
from hif.sim.calibrate import calibrate, config_to_world
from hif.sim.config import world_config
from hif.sim.hospital import simulate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_fake_real_data import HIDDEN, make  # noqa: E402


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    d = tmp_path_factory.mktemp("export")
    make(d, n_days=730, seed=7)
    cfg = {
        "events": {"path": "incidents.csv", "time_column": "תאריך_ושעה", "ward_column": "מחלקה",
                   "time_format": "%d/%m/%Y %H:%M", "type_column": "סוג_אירוע",
                   "keep_types": ["אלימות פיזית"]},
        "ward_map": {"מיון": "ER", "פסיכיאטריה": "Psych", "פנימית א": "Internal", "כירורגיה": "Surgery"},
        "wards": ["ER", "Psych", "Internal", "Surgery"],
        "start": "2023-01-01", "end": "2025-01-01",
        "context": {"path": "occupancy.csv", "time_column": "time", "ward_column": "ward",
                    "columns": {"crowding": "occupancy_z", "shortage": "missing_staff"}},
        "holidays": {"path": "holidays.csv", "date_column": "date"},
    }
    return load_real(cfg, base_dir=d)


def test_loader_cleans_the_export(fake):
    ds, rep = fake
    text = str(rep)
    assert "unparseable times dropped: 1" in text
    assert "unmapped ward dropped: 1" in text
    assert "kept" in text and "duplicate" in text
    assert set(ds.wards) == {"ER", "Psych", "Internal", "Surgery"}
    assert ds.context_columns == ["crowding", "shortage"]
    assert len(ds.holidays) > 10
    assert ds.events.time.min() >= pd.Timestamp("2023-01-01")


def test_iso_dates_not_read_day_first(tmp_path):
    pd.DataFrame({"t": ["2024-01-02 10:00", "2024-03-04 11:00"], "w": ["A", "A"]}).to_csv(tmp_path / "e.csv", index=False)
    ds, _ = load_real({"events": {"path": "e.csv", "time_column": "t", "ward_column": "w"}}, base_dir=tmp_path)
    assert ds.events.time.dt.month.tolist() == [1, 3]


def test_dedupe_by_id_keeps_same_minute_events(tmp_path):
    pd.DataFrame({"id": [1, 2, 2], "t": ["01/02/2024 10:00"] * 3, "w": ["A"] * 3}).to_csv(tmp_path / "e.csv", index=False)
    ds, _ = load_real({"events": {"path": "e.csv", "time_column": "t", "ward_column": "w", "id_column": "id"}},
                      base_dir=tmp_path)
    assert len(ds.events) == 2


def test_compare_flags_the_hidden_differences(fake):
    ds, _ = fake
    base = world_config("base", n_days=730, start="2023-01-01")
    cmp = compare(ds, lambda s: simulate(base, seed=s).dataset, seeds=range(3))
    flagged = set(cmp[cmp.mismatch].stat)
    assert "mean_per_shift" in flagged            # fake data has 1.4x the base rates


def test_calibration_moves_toward_hidden_world(fake):
    ds, _ = fake
    base = world_config("base", n_days=730, start="2023-01-01")
    best, trials = calibrate(ds, base, grid={"branching": (0.2, 0.55), "half_life_h": (11.0, 20.0)}, seeds=(0,))
    before = distance(compare(ds, lambda s: simulate(base, seed=s).dataset, seeds=range(3)))
    after = distance(compare(ds, lambda s: simulate(best, seed=s).dataset, seeds=range(3)))
    assert after < before
    assert best.branching == 0.55            # hidden value; the other grid option is 0.2
    # The OBSERVED rate is matched. The base rate itself is not identifiable from the
    # mean alone (high base + weak contagion == low base + strong contagion).
    real_mean = profile(ds)["mean_per_shift"]
    # averaged over seeds: one 2-year run of a small ward with strong contagion
    # varies by +-40% on its own
    sim_mean = sum(profile(simulate(best, seed=s).dataset)["mean_per_shift"] for s in range(5, 11)) / 6
    for w in ds.wards:
        assert sim_mean[w] == pytest.approx(real_mean[w], rel=0.2)
    assert "base_rate_per_shift" in config_to_world(best, world_config("base"))


def test_sim_to_real_runs(fake):
    ds, _ = fake
    sim = simulate(world_config("base", n_days=730), seed=1).dataset
    res = sim_to_real(ds, sim, lambda: [WardRate(), Logistic()], TaskSpec(), n_folds=2)
    assert set(res.regime) == {"real", "sim", "sim+real"}
    assert res.pr_auc.notna().all()
