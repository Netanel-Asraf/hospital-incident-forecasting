"""Record-level generator (v2): structure, consistency and rule directions."""
import numpy as np
import pandas as pd
import pytest

from hif.sim.records import generate, load_config, to_dataset
from hif.sim.rules import load_rules

START, END = "2025-03-02", "2025-05-04"     # 9 weeks incl. Purim and Pesach


@pytest.fixture(scope="module")
def rd():
    return generate(START, END, keep_patient_hours=True)


def test_same_seed_same_data():
    a = generate("2025-01-05", "2025-01-19", seed=3)
    b = generate("2025-01-05", "2025-01-19", seed=3)
    pd.testing.assert_frame_equal(a.tables["violence"], b.tables["violence"])
    pd.testing.assert_frame_equal(a.tables["patient_admission"], b.tables["patient_admission"])


def test_record_columns_follow_rules_yaml(rd):
    for name, cols in load_rules()["records"].items():
        missing = set(cols) - set(rd.tables[name].columns)
        assert not missing, (name, missing)


def test_all_tables_inside_range(rd):
    for name, df in rd.tables.items():
        if "time" in df.columns and name != "patient_admission":
            assert df.time.min() >= rd.start and df.time.max() < rd.end, name


def test_expected_rate_matches_target(rd):
    days = (rd.end - rd.start).days
    target = load_config()["target_incidents_per_day"]
    got = rd.truth.groupby("ward").expected_incidents.sum() / days
    for w, t in target.items():
        assert got[w] == pytest.approx(t, rel=0.05), w


def test_incidents_happen_to_present_patients_and_on_duty_staff(rd):
    v = rd.tables["violence"]
    adm = rd.tables["patient_admission"].set_index("patient_id")
    dis = rd.tables["patient_discharge"].set_index("patient_id").time
    known = v.patient_id.isin(adm.index)
    vv = v[known]
    assert (adm.loc[vv.patient_id, "time"].to_numpy() <= vv.time.to_numpy() + np.timedelta64(1, "m")).all()
    d = vv.patient_id.map(dis)
    assert ((d.isna()) | (d >= vv.time - pd.Timedelta(minutes=1))).all()
    assert (adm.loc[vv.patient_id, "ward"].to_numpy() == vv.ward.to_numpy()).all()
    ev = rd.tables["staff_shift_event"]
    starts = ev[ev.event == "start"]
    for r in v.head(30).itertuples():
        if not r.staff_id:
            continue
        s = starts[(starts.staff_id == r.staff_id) & (starts.time <= r.time)
                   & (starts.time > r.time - pd.Timedelta(hours=8))]
        if r.time >= rd.start + pd.Timedelta(hours=8):
            assert len(s) == 1, r


def test_outcome_values(rd):
    v = rd.tables["violence"]
    rules = load_rules()
    assert set(v.severity) <= set(rules["outcome"]["severity"]["levels"])
    assert set(v.location) <= set(rules["outcome"]["location"]["levels"])
    assert set(v.actor) <= {"patient", "escort"}
    s = rd.tables["patient_discharge"].satisfaction.dropna()
    assert s.between(1, 5).all()


def test_dataset_contract_has_no_simulator_truth(rd):
    ds = to_dataset(rd)
    assert not {"p", "p_hour", "expected_incidents"} & set(ds.context.columns)
    assert len(ds.events) == len(rd.tables["violence"])


def _mean_p(ph, mask):
    return float(ph.p[mask].mean())


def test_rule_directions_show_in_the_risk(rd):
    ph = rd.patient_hours
    esc = ph.escort_present == 1
    assert _mean_p(ph, esc & (ph.escort_male == 1)) > _mean_p(ph, esc & (ph.escort_male == 0))
    assert _mean_p(ph, esc & (ph.escort_age < 30)) > _mean_p(ph, esc & (ph.escort_age > 60))
    assert _mean_p(ph, ph.past_violence == 1) > _mean_p(ph, ph.past_violence == 0)
    assert _mean_p(ph, ph.day_of_week == "sun") > _mean_p(ph, ph.day_of_week == "thu")
    assert _mean_p(ph, ph.holiday_or_vacation == 1) > _mean_p(ph, ph.holiday_or_vacation == 0)
    assert _mean_p(ph, ph.staff_role == "reception") > _mean_p(ph, ph.staff_role == "specialist")
    assert _mean_p(ph, ph.staff_hours_into_shift > 6) > _mean_p(ph, ph.staff_hours_into_shift < 2)


def test_crowding_follows_daily_sine_in_er(rd):
    wh = rd.tables["ward_hour"]
    er = wh[wh.ward == "ER"].groupby(wh.time.dt.hour).crowding.mean()
    assert er.idxmax() in range(14, 22) and er.idxmin() in range(2, 10)


def test_holidays_are_real_israeli_dates():
    rd = generate("2025-04-06", "2025-04-27")
    ext = rd.tables["external_hour"]
    hol_days = set(ext[ext.holiday == 1].time.dt.date)
    import datetime as dt
    assert dt.date(2025, 4, 13) in hol_days          # Pesach I
    assert ext[ext.time.dt.date == dt.date(2025, 4, 15)].vacation.all()   # chol hamoed
