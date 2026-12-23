"""Record-level generator (v2), driven by configs/rules.yaml.

The process, in the order the code runs it (docs/generator_v2.md has the
same story with pictures):

1. Calendar and outside world, hour by hour: day of week, real Israeli
   holidays (hif.calendars) and school vacations, a security situation
   (calm most of the time, with episodes), and temperature.
2. Staff: a roster per ward (role, seniority, gender). Every 8 hours
   (07-15, 15-23, 23-07) the shift's head count per role and the number of
   guards are drawn, and that many people from the roster start the shift.
3. Patients: arrivals follow a daily curve fitted to the crowding chart. Each
   patient gets age, gender, an escort (age, gender) or none, past
   psychiatric hospitalizations, past violence, diagnosis severity, pain
   (VAS), a number of specialist consultations spread over the stay, a wait
   until a doctor sees them (longer when the ward is crowded and has fewer
   doctors than usual for that shift) and a treatment time.
4. For every hour a patient is in the ward ("patient-hour") the generator
   knows: the ward's crowding, wait time, staff-to-patient ratio and guards,
   the ward's satisfaction average over the last 30 days, the patient's and
   escort's attributes, the hours since admission, the consultations so far,
   and which staff member the patient dealt with in that hour (drawn by role,
   depending on whether the patient is still waiting).
5. The decision function. For each patient-hour:
       shared   = ward baseline + rules with actor "either"
       patient  = shared + rules with actor "patient"
       escort   = shared + rules with actor "escort" + escort_offset
                  (only while an escort is present)
       P(violence in the hour) = 1 - (1 - sigmoid(patient)) * (1 - sigmoid(escort))
   Each rule adds weight(strength) * effect(variable) to the log-odds, as
   configs/rules.yaml defines. A uniform draw below P makes an incident. Its
   actor (patient or escort) is drawn by the two channel probabilities, its
   location by the stage of the visit, its severity from the configured
   probabilities shifted toward severe when the hour's risk is high.
6. Satisfaction surveys at discharge depend on the wait and on violence in
   the stay, and feed back into the ward's 30-day average (rule R5). This is
   why the decision runs day by day.

The ward baselines are solved so the expected number of incidents per day
matches `target_incidents_per_day`. Everything the simulator knows but a
hospital would not (the probabilities) is returned separately in `truth`.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyluach import dates as heb

from hif.calendars import holiday_dates
from hif.sim.rules import load_rules, weight

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "generator.yaml"
ROLES = ("reception", "technical", "nursing", "resident", "specialist")
DOW_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")   # pandas dayofweek order
SHIFT_STARTS = (7, 15, 23)
STAGES = ("waiting", "in_care")


def load_config(path=None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class RecordData:
    """Output of the generator. `tables` are what a hospital would have;
    `truth` and `patient_hours` are simulator-only."""
    tables: dict[str, pd.DataFrame]
    truth: pd.DataFrame                 # ward, time (hour), expected_incidents
    wards: list[str]
    start: pd.Timestamp
    end: pd.Timestamp                   # exclusive
    holidays: set[dt.date]
    intercepts: dict[str, float]
    patient_hours: pd.DataFrame | None = None
    rule_means: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lognormal(rng, mean, sd, size):
    s2 = np.log(1 + (sd / mean) ** 2)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), size)


def _trunc_normal(rng, mean, sd, lo, hi, size):
    return np.clip(rng.normal(mean, sd, size), lo, hi)


def _census(arr_h: np.ndarray, dis_h: np.ndarray, H: int) -> np.ndarray:
    """Patient-hours inside each hour [h, h+1): the average census of that hour."""
    x = np.arange(H + 1, dtype=float)

    def s_min(v):                       # sum_i min(x, v_i) for every x
        v = np.sort(v)
        cs = np.concatenate([[0.0], np.cumsum(v)])
        k = np.searchsorted(v, x, side="left")
        return cs[k] + x * (len(v) - k)

    g = s_min(dis_h) - s_min(arr_h)
    return np.diff(g)


def _rule_effect(rule: dict, x: np.ndarray) -> np.ndarray:
    xs, ys = zip(*rule["points"])
    out = np.interp(np.asarray(x, float), xs, ys)
    lo = rule.get("applies_from")
    if lo is not None:
        out = np.where(np.asarray(x, float) < lo, 0.0, out)
    return out


def _cat_effect(rule: dict, codes: np.ndarray, categories) -> np.ndarray:
    table = np.array([rule["levels"][c] for c in categories], dtype=float)
    return table[codes]


# ---------------------------------------------------------------------------
# 1. calendar and outside world
# ---------------------------------------------------------------------------

def vacation_dates(start, end, cal: dict) -> set[dt.date]:
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    out = set()
    m0, d0 = map(int, cal["summer_vacation"][0].split("-"))
    m1, d1 = map(int, cal["summer_vacation"][1].split("-"))
    for y in range(start.year, end.year + 1):
        d = dt.date(y, m0, d0)
        while d <= dt.date(y, m1, d1):
            out.add(d)
            d += dt.timedelta(days=1)
    hy0 = heb.GregorianDate(start.year, start.month, start.day).to_heb().year
    hy1 = heb.GregorianDate(end.year, end.month, end.day).to_heb().year
    for hy in range(hy0 - 1, hy1 + 1):
        for v in cal["hebrew_vacations"]:
            first = heb.HebrewDate(hy, v["month"], v["day"]).to_pydate()
            out |= {first + dt.timedelta(days=k) for k in range(v["days"])}
    return {d for d in out if start <= d < end}


def _security_daily(rng, n_days: int, c: dict) -> np.ndarray:
    level = np.zeros(n_days)
    n_ep = rng.poisson(c["episode_rate_per_year"] * n_days / 365)
    for _ in range(n_ep):
        s = rng.integers(0, n_days)
        L = int(max(c["episode_days"]["min"], rng.normal(c["episode_days"]["mean"], c["episode_days"]["sd"])))
        peak = rng.uniform(c["episode_level"]["min"], c["episode_level"]["max"])
        shape = np.ones(L)
        fade = max(1, int(0.3 * L))
        shape[-fade:] = np.linspace(1, 0, fade + 1)[1:]
        e = min(n_days, s + L)
        level[s:e] = np.maximum(level[s:e], peak * shape[: e - s])
    level += np.abs(rng.normal(0, c["background_sd"], n_days))
    return np.clip(level, 0, 1)


def _temperature_hourly(rng, hours: pd.DatetimeIndex, c: dict) -> np.ndarray:
    days = hours.normalize().unique()
    n = len(days)
    doy = days.dayofyear.to_numpy()
    seasonal = c["annual_mean_c"] - c["annual_amplitude_c"] * np.cos(2 * np.pi * (doy - 15) / 365.25)
    noise = np.zeros(n)
    eps = rng.normal(0, c["noise_sd_c"], n)
    for i in range(1, n):
        noise[i] = c["noise_persistence_day"] * noise[i - 1] + np.sqrt(1 - c["noise_persistence_day"] ** 2) * eps[i]
    extreme = np.zeros(n)
    for _ in range(rng.poisson(c["extreme_events_per_year"] * n / 365)):
        s = rng.integers(0, n)
        L = rng.integers(c["extreme_days"][0], c["extreme_days"][1] + 1)
        sign = 1.0 if rng.random() < 0.6 else -1.0          # heat waves a bit more common
        extreme[s:s + L] += sign * c["extreme_delta_c"]
    day_mean = pd.Series(seasonal + noise + extreme, index=days)
    h = hours.hour.to_numpy()
    return day_mean.reindex(hours.normalize()).to_numpy() + c["daily_amplitude_c"] * np.sin(2 * np.pi * (h - 9) / 24)


def make_external(rng, hours: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    cal = cfg["calendar"]
    first, last = hours[0], hours[-1] + pd.Timedelta(days=2)
    hol = holiday_dates(first, last, tuple(cal["holiday_groups"]))
    vac = vacation_dates(first, last, cal)
    shift = pd.Timedelta(hours=24 - cal["holiday_start_hour"])      # holiday starts at sunset before
    hol_flag = pd.Series((hours + shift).date).isin(hol).to_numpy()
    vac_flag = pd.Series(hours.date).isin(vac).to_numpy()
    n_days = (hours[-1].normalize() - hours[0].normalize()).days + 1
    sec_day = _security_daily(rng, n_days, cfg["security"])
    day_idx = (hours.normalize() - hours[0].normalize()).days.to_numpy()
    return pd.DataFrame({
        "time": hours,
        "day_of_week": [DOW_NAMES[d] for d in hours.dayofweek],
        "holiday": hol_flag.astype(int),
        "vacation": vac_flag.astype(int),
        "holiday_or_vacation": (hol_flag | vac_flag).astype(int),
        "security_threat": sec_day[day_idx],
        "temperature_c": _temperature_hourly(rng, hours, cfg["weather"]),
    }), hol


# ---------------------------------------------------------------------------
# 2. staff
# ---------------------------------------------------------------------------

def make_staff(rng, cfg: dict, wards: list[str], n_shifts: int, t0: pd.Timestamp):
    """Roster, shift staffing and who is on duty in every (ward, shift).

    Shift k starts at hour 8k - 1 counted from t0 (midnight), i.e. 23:00 the
    evening before t0 for k = 0, then 07:00, 15:00, 23:00, ...
    """
    sc = cfg["staff"]
    roster, on_duty, staffing = [], {}, []
    for w in wards:
        wc = cfg["wards"][w]
        for role in ROLES:
            day_n = wc["staff_per_shift"][role][0]
            if max(wc["staff_per_shift"][role]) <= 0:
                continue
            n_pool = max(3, int(np.ceil(sc["pool_per_role_factor"] * max(day_n, 1))))
            mean, sd = sc["seniority_years"][role]
            sen = _trunc_normal(rng, mean, sd, 0, 40, n_pool)
            male = rng.random(n_pool) < sc["male_prob"][role]
            for i in range(n_pool):
                roster.append({"staff_id": f"{w}-{role[:4]}-{i:03d}", "ward": w, "role": role,
                               "seniority_years": round(float(sen[i]), 1), "male": int(male[i])})
    roster = pd.DataFrame(roster)
    role_code = roster.role.map({r: i for i, r in enumerate(ROLES)}).to_numpy()

    pos = {23: 2, 7: 0, 15: 1}
    for w in wards:
        wc = cfg["wards"][w]
        idx_by_role = {r: np.flatnonzero((roster.ward == w).to_numpy() & (roster.role == r).to_numpy())
                       for r in ROLES}
        for k in range(n_shifts):
            start = t0 + pd.Timedelta(hours=8 * k - 1)
            p = pos[start.hour]
            members, counts = [], {}
            for r in ROLES:
                mean = wc["staff_per_shift"][r][p]
                if mean <= 0 or len(idx_by_role[r]) == 0:
                    counts[r] = 0
                    continue
                n = int(round(mean * (1 + sc["head_count_sd"] * rng.normal())))
                n = int(np.clip(n, 1 if mean >= 1 else 0, len(idx_by_role[r])))
                counts[r] = n
                members.append(rng.choice(idx_by_role[r], n, replace=False))
            g = int(np.clip(rng.poisson(wc["guards_per_shift"][p]), 0, 5))
            on_duty[(w, k)] = np.concatenate(members) if members else np.array([], int)
            staffing.append({"time": start, "ward": w, "shift_k": k,
                             "shift": f"{start.hour:02d}-{(start.hour + 8) % 24:02d}",
                             "n_doctors": counts["resident"] + counts["specialist"],
                             "n_nurses": counts["nursing"], "n_reception": counts["reception"],
                             "n_technical": counts["technical"], "n_guards": g,
                             "n_staff": int(sum(counts.values()))})
    return roster, role_code, on_duty, pd.DataFrame(staffing)


# ---------------------------------------------------------------------------
# 3. patients
# ---------------------------------------------------------------------------

def make_patients(rng, cfg: dict, ward: str, ext: pd.DataFrame, doctors_by_hour: np.ndarray,
                  ref_doctors: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    wc, pc, ac = cfg["wards"][ward], cfg["patients"], cfg["arrivals"]
    H = len(ext)
    h = np.arange(H)
    hod = ext.time.dt.hour.to_numpy()
    dow_f = np.array([ac["day_of_week"][d] for d in ext.day_of_week])
    hol_f = np.where(ext.holiday.to_numpy() == 1, ac["holiday_factor"], 1.0)
    prof = np.asarray(ac["hourly_profile"], float)
    lam = wc["arrivals_per_day"] / 24 * (prof / prof.mean())[hod] * dow_f * hol_f
    counts = rng.poisson(lam)
    arr = np.repeat(h, counts) + rng.random(counts.sum())
    n = len(arr)

    child = rng.random(n) < wc["under16_share"]
    a = pc["age_adult"]
    age = np.where(child, rng.integers(pc["age_child"]["min"], pc["age_child"]["max"] + 1, n),
                   np.round(_trunc_normal(rng, a["mean"], a["sd"], a["min"], a["max"], n)))
    male = rng.random(n) < pc["male_prob"]
    has_escort = child | (rng.random(n) < wc["escort_prob"])
    e1, e2 = pc["escort_age"], pc["escort_age_child_patient"]
    esc_age = np.where(child, _trunc_normal(rng, e2["mean"], e2["sd"], e2["min"], e2["max"], n),
                       _trunc_normal(rng, e1["mean"], e1["sd"], e1["min"], e1["max"], n)).round()
    esc_male = rng.random(n) < pc["escort_male_prob"]
    psych = np.minimum(rng.poisson(pc["psych_hospitalizations_mean"][ward], n), 6)
    pv = pc["past_violence_prob"][ward] + pc["past_violence_per_psych"] * psych
    past_v = rng.random(n) < pv
    diag = rng.choice(np.arange(1, 6), n, p=np.array(pc["diagnosis_severity_probs"][ward]) / np.sum(pc["diagnosis_severity_probs"][ward]))
    vp = np.array(pc["vas_pain_probs"][ward], float)
    vas = rng.choice(np.arange(11), n, p=vp / vp.sum())
    n_cons = np.minimum(rng.poisson(pc["consultations_mean"][ward], n), 6)

    th = wc["treatment_hours"]
    treat_h = _lognormal(rng, th["mean"], th["sd"], n)

    # first pass: census without the wait, to set the wait itself
    prov = _census(arr, np.minimum(arr + treat_h + wc["wait_base_min"] / 60, H), H)
    crowd_prov = prov / wc["capacity"]
    # doctors on duty relative to the usual number in that shift: a short-staffed
    # shift means longer waits, while the daily curve of the wait follows crowding
    doc_factor = np.maximum(doctors_by_hour, 0.5) / np.maximum(ref_doctors, 0.5)
    exp_wait = wc["wait_base_min"] * crowd_prov / doc_factor * rng.lognormal(0, 0.2, H)
    exp_wait = np.clip(exp_wait, wc["wait_min_floor"], 12 * 60)
    ah = np.minimum(arr.astype(int), H - 1)
    wait_min = np.clip(exp_wait[ah] * rng.lognormal(0, 0.35, n), wc["wait_min_floor"], 12 * 60)
    dis = arr + wait_min / 60 + treat_h

    pats = pd.DataFrame({
        "ward": ward, "arr_h": arr, "dis_h": dis, "age": age.astype(int), "male": male.astype(int),
        "has_escort": has_escort.astype(int), "escort_age": np.where(has_escort, esc_age, np.nan),
        "escort_male": np.where(has_escort, esc_male.astype(float), np.nan),
        "psych_hospitalizations": psych, "past_violence": past_v.astype(int),
        "diagnosis_severity": diag, "vas_pain": vas, "consultations_total": n_cons,
        "wait_min": wait_min.round(1),
    })
    return pats, exp_wait


# ---------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------

def generate(start=None, end=None, cfg: dict | None = None, rules: dict | None = None,
             seed: int | None = None, keep_patient_hours: bool = False,
             intercepts: dict[str, float] | None = None) -> RecordData:
    """Run the generator. `intercepts` fixes the ward baselines instead of solving
    them, for what-if runs (e.g. the same hospital without holidays) that must
    share the baselines of the original run."""
    cfg = cfg or load_config()
    rules = rules or load_rules()
    seed = cfg.get("seed", 0) if seed is None else seed
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start or cfg["start"]).normalize()
    end = pd.Timestamp(end).normalize() if end is not None else start + pd.Timedelta(days=365)
    t0 = start - pd.Timedelta(days=cfg["warmup_days"])
    hours = pd.date_range(t0, end, freq="h", inclusive="left")
    H = len(hours)
    wards = list(cfg["wards"])
    W = len(wards)

    # 1. outside world
    ext, hol = make_external(rng, hours, cfg)

    # 2. staff
    n_shifts = (H + 1) // 8 + 1
    roster, role_code, on_duty, staffing = make_staff(rng, cfg, wards, n_shifts, t0)
    shift_of_hour = (np.arange(H) + 1) // 8
    st_idx = staffing.set_index(["ward", "shift_k"])

    # 3. patients
    pats, ward_hour = [], []
    for wi, w in enumerate(wards):
        s = st_idx.loc[w]
        doctors = s.n_doctors.to_numpy()[shift_of_hour]
        ref = cfg["wards"][w]["staff_per_shift"]
        ref_shift = np.array([ref["resident"][q] + ref["specialist"][q] for q in range(3)], float)
        ref_doc = ref_shift[(shift_of_hour + 2) % 3]      # shift 0 starts at 23:00
        p, exp_wait = make_patients(rng, cfg, w, ext, doctors, ref_doc)
        census = _census(p.arr_h.to_numpy(), np.minimum(p.dis_h.to_numpy(), H), H)
        n_staff = s.n_staff.to_numpy()[shift_of_hour]
        ward_hour.append(pd.DataFrame({
            "time": hours, "ward": w, "hour_i": np.arange(H), "n_present": census.round(2),
            "crowding": census / cfg["wards"][w]["capacity"], "wait_time_min": exp_wait,
            "n_staff": n_staff, "staff_patient_ratio": n_staff / np.maximum(census, 1.0),
            "n_guards": s.n_guards.to_numpy()[shift_of_hour]}))
        pats.append(p)
    pats = pd.concat(pats, ignore_index=True)
    pats.insert(0, "patient_id", [f"P{i:07d}" for i in range(len(pats))])
    ward_code = pats.ward.map({w: i for i, w in enumerate(wards)}).to_numpy()
    wh = pd.concat(ward_hour, ignore_index=True)          # row = wi * H + h

    # 4. patient-hours
    a = pats.arr_h.to_numpy()
    d = np.minimum(pats.dis_h.to_numpy(), H)
    first = np.floor(a).astype(int)
    n_rows = np.maximum(np.ceil(d).astype(int) - first, 1)
    pid = np.repeat(np.arange(len(pats)), n_rows)
    off = np.arange(n_rows.sum()) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    hr = first[pid] + off
    keep = hr < H
    pid, hr = pid[keep], hr[keep]
    order = np.argsort(hr, kind="stable")
    pid, hr = pid[order], hr[order]
    lo = np.maximum(hr, a[pid])
    hi = np.minimum(hr + 1, d[pid])
    expo = np.clip(hi - lo, 0, 1)
    mid = (lo + hi) / 2
    since = mid - a[pid]
    wait_h = pats.wait_min.to_numpy()[pid] / 60
    stage = (since >= wait_h).astype(int)                 # 0 waiting, 1 in care
    wi_row = ward_code[pid]
    whr = wi_row * H + hr

    # consultations so far: consult times uniform over the in-care part of the stay
    ncons = pats.consultations_total.to_numpy()
    seen = a + pats.wait_min.to_numpy() / 60
    cons_so_far = np.zeros(len(pid))
    if ncons.max() > 0:
        u = np.sort(rng.random((len(pats), int(ncons.max()))), axis=1)
        ct = seen[:, None] + u * np.maximum(d - seen, 0)[:, None]
        ct = np.where(np.arange(ct.shape[1])[None, :] < ncons[:, None], ct, np.inf)
        cons_so_far = (ct[pid] <= mid[:, None]).sum(axis=1)

    # escort present
    hod = hr % 24
    day_only = np.array([cfg["wards"][w]["escort_daytime_only"] for w in wards])[wi_row]
    dh = cfg["escort_presence"]["daytime_hours"]
    esc_here = (pats.has_escort.to_numpy()[pid] == 1) & (~day_only | ((hod >= dh[0]) & (hod < dh[1])))

    # staff member met in this hour
    k_row = shift_of_hour[hr]
    staff_row = np.full(len(pid), -1)
    cw = cfg["staff"]["contact_weights"]
    grp = (wi_row.astype(np.int64) * n_shifts + k_row) * 2 + stage
    gorder = np.argsort(grp, kind="stable")
    bounds = np.flatnonzero(np.diff(grp[gorder])) + 1
    for chunk in np.split(gorder, bounds):
        g = grp[chunk[0]]
        st = int(g % 2)
        k = int((g // 2) % n_shifts)
        w = wards[int(g // 2 // n_shifts)]
        members = on_duty[(w, k)]
        if len(members) == 0:
            continue
        wts = np.array([cw[STAGES[st]][ROLES[c]] for c in role_code[members]], float)
        if wts.sum() == 0:
            wts = np.ones(len(members))
        staff_row[chunk] = rng.choice(members, len(chunk), p=wts / wts.sum())
    has_staff = staff_row >= 0
    sidx = np.where(has_staff, staff_row, 0)
    t_shift0 = 8 * k_row - 1
    into_shift = mid - t_shift0

    day_row = hr // 24
    ext_dow = pd.Categorical(ext.day_of_week, categories=list(rules_dow_order(rules))).codes

    # values of every rule variable on every patient-hour
    pcol = lambda c: pats[c].to_numpy()[pid]
    values = {
        ("department", "crowding"): wh.crowding.to_numpy()[whr],
        ("department", "wait_time_min"): wh.wait_time_min.to_numpy()[whr],
        ("department", "n_guards"): wh.n_guards.to_numpy()[whr],
        ("department", "staff_patient_ratio"): wh.staff_patient_ratio.to_numpy()[whr],
        ("patient", "consultations"): cons_so_far,
        ("patient", "age"): pcol("age"),
        ("patient", "male"): pcol("male"),
        ("patient", "hours_since_admission"): since,
        ("patient", "vas_pain"): pcol("vas_pain"),
        ("patient", "psych_hospitalizations"): pcol("psych_hospitalizations"),
        ("patient", "past_violence"): pcol("past_violence"),
        ("patient", "diagnosis_severity"): pcol("diagnosis_severity"),
        ("escort", "escort_age"): np.nan_to_num(pcol("escort_age"), nan=50.0),
        ("escort", "escort_male"): np.nan_to_num(pcol("escort_male"), nan=0.0),
        ("staff", "seniority_years"): roster.seniority_years.to_numpy()[sidx],
        ("staff", "hours_into_shift"): into_shift,
        ("staff", "male"): roster.male.to_numpy()[sidx],
        ("calendar", "holiday_or_vacation"): ext.holiday_or_vacation.to_numpy()[hr],
        ("external", "security_threat"): ext.security_threat.to_numpy()[hr],
        ("external", "temperature_c"): ext.temperature_c.to_numpy()[hr],
    }

    # contributions per rule (R5 needs the day loop and is added there)
    dc = cfg["decision"]
    rl = rules["rules"]
    names = [r["id"] for r in rl]
    C = np.zeros((len(pid), len(rl)), dtype=np.float32)
    channel = []                                   # "shared" | "patient" | "escort" | "split"
    sat_rule = None
    for j, r in enumerate(rl):
        key = (r["level"], r["variable"])
        wgt = weight(r, rules)
        if key == ("department", "ward_satisfaction"):
            sat_rule = (j, r, wgt)
            channel.append("shared")
            continue
        if key == ("staff", "role"):
            eff = _cat_effect(r, role_code[sidx], ROLES) * has_staff
        elif key == ("calendar", "day_of_week"):
            eff = _cat_effect(r, ext_dow[hr], rules_dow_order(rules))
        else:
            if key not in values:
                raise KeyError(f"{r['id']}: generator has no variable {key}")
            eff = _rule_effect(r, values[key])
            if r["level"] == "staff":
                eff = eff * has_staff
        C[:, j] = wgt * eff
        if r["variable"] == "vas_pain" and dc["split_pain_by_actor"]:
            channel.append("split")
        else:
            channel.append("shared" if r["actor"] == "either" else r["actor"])
    channel = np.array(channel)

    vas = values[("patient", "vas_pain")]
    low_pain = vas < dc["pain_split_at"]
    shared = C[:, channel == "shared"].sum(1)
    p_part = C[:, channel == "patient"].sum(1)
    e_part = C[:, channel == "escort"].sum(1) + dc["escort_offset"]
    if (channel == "split").any():
        sp = C[:, channel == "split"].sum(1)
        p_part = p_part + np.where(low_pain, sp, 0.0)
        e_part = e_part + np.where(low_pain, 0.0, sp)

    # ward-hour mix: what a hospital could compute from admission and shift records
    nwh = W * H
    wsum = np.bincount(whr, weights=expo, minlength=nwh)
    wmean = lambda x, m=None: (np.bincount(whr, weights=expo * x * (1 if m is None else m), minlength=nwh)
                               / np.maximum(np.bincount(whr, weights=expo * (1 if m is None else m), minlength=nwh), 1e-9))
    esc_w = esc_here.astype(float)
    adult = (values[("patient", "age")] >= 16).astype(float)
    wh["mean_age"] = wmean(values[("patient", "age")], adult)
    wh["share_male"] = wmean(values[("patient", "male")])
    wh["share_escort_present"] = wmean(esc_w)
    wh["mean_escort_age"] = np.where(np.bincount(whr, weights=expo * esc_w, minlength=nwh) > 0,
                                     wmean(values[("escort", "escort_age")], esc_w), 0.0)
    wh["share_escort_male"] = wmean(values[("escort", "escort_male")] * esc_w)
    wh["mean_psych_hosp"] = wmean(values[("patient", "psych_hospitalizations")])
    wh["share_past_violence"] = wmean(values[("patient", "past_violence")])
    wh["mean_diagnosis_severity"] = wmean(values[("patient", "diagnosis_severity")])
    wh["mean_vas_pain"] = wmean(values[("patient", "vas_pain")])
    wh["share_waiting"] = wmean(1.0 - stage)
    wh["mean_hours_since_admission"] = wmean(np.minimum(since, 240.0))
    wh.loc[wsum == 0, ["mean_age", "mean_psych_hosp", "mean_diagnosis_severity", "mean_vas_pain"]] = 0.0
    sen_k, male_k, low_k = {}, {}, {}
    for (w, k), m in on_duty.items():
        if len(m):
            sen_k[(w, k)] = roster.seniority_years.to_numpy()[m].mean()
            male_k[(w, k)] = roster.male.to_numpy()[m].mean()
            low_k[(w, k)] = np.isin(role_code[m], [0, 1]).mean()
    for col, dct in (("mean_staff_seniority", sen_k), ("share_male_staff", male_k), ("share_low_rank_staff", low_k)):
        wh[col] = [dct.get((w, k), 0.0) for w, k in zip(wh.ward, shift_of_hour[wh.hour_i.to_numpy()])]

    in_range = hr >= cfg["warmup_days"] * 24
    n_days_total = int(day_row.max()) + 1
    u_draw = rng.random((len(pid), 4))             # occurrence, actor, severity, location
    sc_cfg = cfg["patients"]["satisfaction"]
    resp = rng.random(len(pats)) < sc_cfg["response_prob"]
    sat_noise = rng.normal(0, sc_cfg["sd"], len(pats))
    dis_day = np.floor(np.minimum(pats.dis_h.to_numpy(), H + 1e-9) / 24).astype(int)
    dis_day = np.where(pats.dis_h.to_numpy() >= H, -1, dis_day)
    pats_by_dis_day = pd.Series(np.arange(len(pats))).groupby(dis_day).apply(np.array).to_dict()
    day_bounds = np.searchsorted(day_row, np.arange(n_days_total + 1))
    win = cfg["patients"]["satisfaction_window_days"]

    def run(b0: np.ndarray, sat_by_day: np.ndarray | None):
        """Day-by-day decision. sat_by_day None -> compute R5 from surveys as we go."""
        occ = np.zeros(len(pid), bool)
        pp_all = np.zeros(len(pid))
        pe_all = np.zeros(len(pid))
        viol_count = np.zeros(len(pats))
        surv_sum = np.zeros((W, n_days_total))
        surv_cnt = np.zeros((W, n_days_total))
        sat_day = np.full((W, n_days_total), sc_cfg["base"])
        satisfaction = np.full(len(pats), np.nan)
        for dd in range(n_days_total):
            s0, s1 = day_bounds[dd], day_bounds[dd + 1]
            if sat_by_day is None:
                lo_d = max(0, dd - win)
                cnt = surv_cnt[:, lo_d:dd].sum(1)
                sat_day[:, dd] = np.where(cnt > 0, surv_sum[:, lo_d:dd].sum(1) / np.maximum(cnt, 1),
                                          sc_cfg["base"])
            else:
                sat_day[:, dd] = sat_by_day[:, dd]
            if s1 > s0:
                sl = slice(s0, s1)
                r5 = sat_rule[2] * _rule_effect(sat_rule[1], sat_day[wi_row[sl], dd]) if sat_rule else 0.0
                base = b0[wi_row[sl]] + shared[sl] + r5
                pp = _sigmoid(base + p_part[sl])
                pe = _sigmoid(base + e_part[sl]) * esc_here[sl]
                p_hr = 1 - ((1 - pp) * (1 - pe)) ** expo[sl]
                pp_all[sl], pe_all[sl] = pp, pe
                o = u_draw[sl, 0] < p_hr
                occ[sl] = o
                np.add.at(viol_count, pid[sl][o], 1)
            for i in pats_by_dis_day.get(dd, []):
                if resp[i]:
                    v = (sc_cfg["base"] + sc_cfg["per_wait_hour"] * pats.wait_min.iat[i] / 60
                         + sc_cfg["per_violence_in_stay"] * viol_count[i] + sat_noise[i])
                    satisfaction[i] = float(np.clip(np.round(v), 1, 5))
                    surv_sum[ward_code[i], dd] += satisfaction[i]
                    surv_cnt[ward_code[i], dd] += 1
        return occ, pp_all, pe_all, sat_day, satisfaction

    def expected(b0, sat_by_day):
        r5 = sat_rule[2] * _rule_effect(sat_rule[1], sat_by_day[wi_row, day_row]) if sat_rule else 0.0
        base = b0[wi_row] + shared + r5
        pp = _sigmoid(base + p_part)
        pe = _sigmoid(base + e_part) * esc_here
        return 1 - ((1 - pp) * (1 - pe)) ** expo

    def solve(sat_by_day):
        n_days = (end - start).days
        b0 = np.zeros(W)
        for wi, w in enumerate(wards):
            m = (wi_row == wi) & in_range
            target = cfg["target_incidents_per_day"][w] * n_days
            lo_b, hi_b = -20.0, 5.0
            r5 = sat_rule[2] * _rule_effect(sat_rule[1], sat_by_day[wi, day_row[m]]) if sat_rule else 0.0
            base0 = shared[m] + r5
            for _ in range(50):
                mid_b = (lo_b + hi_b) / 2
                pp = _sigmoid(mid_b + base0 + p_part[m])
                pe = _sigmoid(mid_b + base0 + e_part[m]) * esc_here[m]
                tot = (1 - ((1 - pp) * (1 - pe)) ** expo[m]).sum()
                lo_b, hi_b = (mid_b, hi_b) if tot < target else (lo_b, mid_b)
            b0[wi] = (lo_b + hi_b) / 2
        return b0

    prior = np.full((W, n_days_total), sc_cfg["base"])
    if intercepts is None:
        b0 = solve(prior)
        _, _, _, sat_day, _ = run(b0, None)
        b0 = solve(sat_day)                         # re-solve with the realised satisfaction
    else:
        b0 = np.array([intercepts[w] for w in wards], float)
    occ, pp_all, pe_all, sat_day, satisfaction = run(b0, None)
    p_hr = expected(b0, sat_day)

    # ---- incidents -------------------------------------------------------
    vi = np.flatnonzero(occ)
    ppv, pev = pp_all[vi], pe_all[vi]
    actor_escort = u_draw[vi, 1] < pev / np.maximum(ppv + pev, 1e-12)
    r5_all = sat_rule[2] * _rule_effect(sat_rule[1], sat_day[wi_row, day_row]) if sat_rule else np.zeros(len(pid))
    lp = b0[wi_row] + shared + r5_all + p_part
    ward_mean_lp = pd.Series(lp[in_range]).groupby(wi_row[in_range]).mean().reindex(range(W)).fillna(0).to_numpy()
    le = b0[wi_row] + shared + r5_all + e_part
    actor_lp = np.where(actor_escort, le[vi], lp[vi])
    shift_s = dc["severity_shift_per_logodds"] * (actor_lp - ward_mean_lp[wi_row[vi]])
    probs = np.array(rules["outcome"]["severity"]["probs"], float)
    cum = np.cumsum(probs)[:-1]
    cl = np.log(cum / (1 - cum))
    cdf = _sigmoid(cl[None, :] - shift_s[:, None])
    sev = 1 + (u_draw[vi, 2][:, None] > cdf).sum(1)
    locs = rules["outcome"]["location"]["levels"]
    loc_p = {s: np.array([dc["location_by_stage"][s].get(l, 0.0) for l in locs]) for s in STAGES}
    loc = []
    for k, i in enumerate(vi):
        pr = loc_p[STAGES[stage[i]]]
        cdf_l = np.cumsum(pr / pr.sum())
        loc.append(locs[min(int(np.searchsorted(cdf_l, u_draw[i, 3])), len(locs) - 1)])

    # top factors: contributions above the ward's average for that rule
    Cv = C[vi].astype(float).copy()
    if sat_rule:
        Cv[:, sat_rule[0]] = r5_all[vi]
    C_in = C[in_range].astype(float)
    if sat_rule:
        C_in[:, sat_rule[0]] = r5_all[in_range]
    rule_mean = pd.DataFrame(C_in).groupby(wi_row[in_range]).mean().reindex(range(W)).fillna(0)
    rule_mean.index = wards
    rule_mean.columns = names
    dev = Cv - rule_mean.to_numpy()[wi_row[vi]]
    excl = np.zeros_like(dev, bool)
    excl[:, channel == "escort"] = ~actor_escort[:, None]
    excl[:, channel == "patient"] = actor_escort[:, None]
    dev[excl] = -np.inf
    var_name = {r["id"]: r["variable"] for r in rl}
    top = [", ".join(f"{names[j]} {var_name[names[j]]}" for j in np.argsort(-row)[:3] if np.isfinite(row[j]) and row[j] > 0)
           for row in dev]

    contrib = pd.DataFrame(Cv, columns=names)
    contrib.loc[:, [n for n, c in zip(names, channel) if c == "escort"]] *= actor_escort[:, None]
    contrib.loc[:, [n for n, c in zip(names, channel) if c == "patient"]] *= ~actor_escort[:, None]
    if (channel == "split").any():
        sp_names = [n for n, c in zip(names, channel) if c == "split"]
        side = np.where(actor_escort, ~low_pain[vi], low_pain[vi])
        contrib.loc[:, sp_names] *= side[:, None]
    contrib.insert(0, "baseline", b0[wi_row[vi]])
    contrib.insert(1, "escort_offset", np.where(actor_escort, dc["escort_offset"], 0.0))
    contrib["log_odds_actor"] = actor_lp
    contrib["p_patient"] = ppv
    contrib["p_escort"] = pev
    contrib["exposure"] = expo[vi]
    contrib["p_hour"] = p_hr[vi]
    contrib["u_draw"] = u_draw[vi, 0]              # incident because u_draw < p_hour

    event_time = hours[0] + pd.to_timedelta(np.maximum(hr[vi], a[pid[vi]]) * 3600
                                            + u_draw[vi, 3] * expo[vi] * 3600, unit="s")
    violence = pd.DataFrame({
        "time": event_time.floor("min"), "ward": [wards[i] for i in wi_row[vi]],
        "location": loc, "severity": sev.astype(int),
        "actor": np.where(actor_escort, "escort", "patient"),
        "patient_id": pats.patient_id.to_numpy()[pid[vi]],
        "staff_id": np.where(has_staff[vi], roster.staff_id.to_numpy()[sidx[vi]], ""),
        "stage": [STAGES[s] for s in stage[vi]],
        "p_hour": p_hr[vi].round(4), "top_factors": top,
    })
    contrib.insert(0, "time", violence.time.to_numpy())
    contrib.insert(1, "ward", violence.ward.to_numpy())
    contrib.insert(2, "actor", violence.actor.to_numpy())
    contrib.insert(3, "patient_id", violence.patient_id.to_numpy())

    # ---- tables ------------------------------------------------------------
    to_time = lambda x: hours[0] + pd.to_timedelta(np.asarray(x) * 3600, unit="s")
    pats["admit_time"] = to_time(pats.arr_h).floor("min")
    pats["discharge_time"] = to_time(np.minimum(pats.dis_h, H)).floor("min")
    pats["discharged"] = pats.dis_h < H
    pats["satisfaction"] = satisfaction
    pats["n_violence"] = pd.Series(occ.astype(int)).groupby(pid).sum().reindex(range(len(pats))).fillna(0).astype(int).to_numpy()

    wh["ward_satisfaction"] = sat_day[wh.ward.map({w: i for i, w in enumerate(wards)}).to_numpy(), wh.hour_i.to_numpy() // 24]

    truth = pd.DataFrame({"ward": [wards[i] for i in wi_row], "hour_i": hr, "p": p_hr})
    truth = truth.groupby(["ward", "hour_i"]).p.sum().rename("expected_incidents").reset_index()
    truth["time"] = hours[truth.hour_i.to_numpy()]

    crop = lambda df, col="time": df[(df[col] >= start) & (df[col] < end)].reset_index(drop=True)
    adm_cols = ["admit_time", "ward", "patient_id", "age", "male", "has_escort", "escort_age", "escort_male",
                "psych_hospitalizations", "past_violence", "diagnosis_severity", "vas_pain"]
    dis_cols = ["discharge_time", "ward", "patient_id", "consultations_total", "wait_min", "satisfaction"]
    admissions = crop(pats[adm_cols].rename(columns={"admit_time": "time"}))
    discharges = crop(pats[pats.discharged][dis_cols].rename(
        columns={"discharge_time": "time", "consultations_total": "consultations"}))
    shift_rows = staffing.copy()
    st_events = []
    for r in shift_rows.itertuples():
        for m in on_duty[(r.ward, r.shift_k)]:
            st_events.append((r.time, r.ward, m, "start"))
            st_events.append((r.time + pd.Timedelta(hours=8), r.ward, m, "end"))
    se = pd.DataFrame(st_events, columns=["time", "ward", "ri", "event"])
    se = se.join(roster[["staff_id", "role", "seniority_years", "male"]], on="ri").drop(columns="ri")
    se = crop(se.sort_values(["time", "ward", "event"], kind="stable"))
    tables = {
        "patient_admission": admissions,
        "patient_discharge": discharges,
        "shift_staffing": crop(staffing.drop(columns="shift_k")),
        "staff_shift_event": se,
        "staff_roster": roster,
        "ward_hour": crop(wh.drop(columns="hour_i")),
        "external_hour": crop(ext),
        "violence": crop(violence.sort_values("time")),
    }

    ph = None
    if keep_patient_hours:
        ph = pd.DataFrame({k[1] if k[0] != "staff" else f"staff_{k[1]}": v.astype(np.float32)
                           for k, v in values.items()})
        ph.insert(0, "time", hours[hr])
        ph.insert(1, "ward", pd.Categorical([wards[i] for i in wi_row], categories=wards))
        ph["patient_idx"] = pid
        ph["exposure"] = expo.astype(np.float32)
        ph["stage"] = stage.astype(np.int8)
        ph["escort_present"] = esc_here.astype(np.int8)
        ph["staff_role"] = pd.Categorical.from_codes(np.where(has_staff, role_code[sidx], -1), categories=list(ROLES))
        ph["day_of_week"] = pd.Categorical.from_codes(ext_dow[hr], categories=list(rules_dow_order(rules)))
        ph["ward_satisfaction"] = sat_day[wi_row, day_row].astype(np.float32)
        ph["p"] = p_hr.astype(np.float32)
        ph["violence"] = occ.astype(np.int8)
        ph = ph[in_range].reset_index(drop=True)

    info = {"n_patient_hours": int(in_range.sum()), "seed": seed,
            "incident_contributions": crop(contrib.sort_values("time")),
            "channel": dict(zip(names, channel))}
    return RecordData(tables=tables, truth=crop(truth.drop(columns="hour_i")), wards=wards,
                      start=start, end=end, holidays={x for x in hol if start.date() <= x < end.date()},
                      intercepts=dict(zip(wards, b0.tolist())), patient_hours=ph,
                      rule_means=rule_mean, info=info)


def rules_dow_order(rules: dict) -> tuple[str, ...]:
    r = next(r for r in rules["rules"] if r["variable"] == "day_of_week")
    return tuple(r["levels"])


def to_dataset(rd: RecordData):
    """The data contract (hif.schema.Dataset): violence events + hourly ward context.

    Context = the ward-hour table (crowding, wait, staffing, guards, 30-day
    satisfaction, patient and staff mix) joined with the outside world
    (temperature, security situation, vacation). All of it is computable by a
    hospital at that hour; simulator-only probabilities are not included.
    """
    from hif.schema import Dataset
    ev = rd.tables["violence"][["time", "ward", "severity", "location", "actor"]].copy()
    wh = rd.tables["ward_hour"]
    ext = rd.tables["external_hour"][["time", "temperature_c", "security_threat", "vacation"]]
    ctx = wh.merge(ext, on="time", how="left")
    ctx["ward"] = ctx["ward"].astype(str)
    ev["ward"] = ev["ward"].astype(str)
    return Dataset(events=ev, context=ctx, wards=rd.wards, start=rd.start, end=rd.end,
                   holidays=set(rd.holidays)).validate()
