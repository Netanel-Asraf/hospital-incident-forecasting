"""Rule-based latent-risk simulator of violent incidents (v1).

Resolution: HOURLY, so the output can be aggregated to any unit / bin later.

For every ward and hour:
    log_rate = log(base_rate_per_shift / 8)
             + b_crowd * crowding + b_night * is_night
             + b_short * shortage + sum_g b_holiday[g] * is_holiday_g
             + b_combo * [crowding > combo_crowd_thr AND shortage > combo_short_thr]
             + trend_per_year * years_since_start
             + regime_shift * [time >= regime_date]
    rate     = exp(log_rate) + contagion
    true incidents ~ Poisson(rate)
    each incident gets a severity 1..3 (see below)
    each incident is RECORDED with prob report_prob (night: report_prob_night;
        severity >= 2: report_prob_severe)

Staff shortage (0..0.5) depends on the ward and on crowding:
    shortage = clip(short_base_per_ward[ward] + short_night * is_night
                    + short_weekend * is_weekend + short_crowd * crowding
                    + Normal(0, 0.05), 0, 0.5)

Severity: 1 = verbal / threat, 2 = physical, 3 = injury. Drawn from
severity_probs, shifted toward more severe in cumulative-logit terms by
b_sev_contagion * (share of this hour's risk that comes from contagion):
incidents in the middle of an escalation tend to be worse.

Contagion is Hawkes-style and driven by TRUE incidents (unrecorded ones
still raise tension). It is parametrised in expert-friendly terms:
    branching   = expected number of extra incidents one incident triggers
    half_life_h = hours until that extra risk halves

Holidays are the REAL Israeli calendar (hif.calendars): Jewish holidays and
Israeli national days from the Hebrew calendar, Muslim holidays from the Hijri
calendar. `holiday_groups` picks which calendars are used, `b_holiday` gives
each group its own effect ({group: b}, or one number for all).
Hebrew and Hijri days begin at sunset, so the holiday effect for date d runs
from `holiday_start_hour` on d-1 to the same hour on d (0 = civil midnight).
Dataset.holidays stays a set of civil dates.

Any parameter can be overridden per ward with `ward_overrides`,
e.g. {"ER": {"b_crowd": 0.8}}.

All values come from configs/assumptions.yaml. The defaults below exist
only so the code runs without a config; they are PLACEHOLDERS.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from hif.calendars import GROUPS, holiday_dates
from hif.schema import Dataset

PER_WARD = ("b_crowd", "b_night", "b_short", "b_holiday", "b_combo",
            "combo_crowd_thr", "combo_short_thr", "branching", "half_life_h",
            "trend_per_year", "regime_shift", "report_prob", "report_prob_night",
            "report_prob_severe", "short_night", "short_weekend", "short_crowd",
            "severity_probs", "b_sev_contagion")
SEVERITY_LEVELS = (1, 2, 3)          # verbal / threat, physical, injury


@dataclass
class SimConfig:
    # --- base rates ---
    base_rate_per_shift: dict[str, float] = field(default_factory=lambda: {
        "ER": 0.10, "Psych": 0.14, "Internal": 0.03, "Surgery": 0.015})
    n_days: int = 730
    start: str = "2024-01-01"
    # --- log-risk effects ---
    b_crowd: float = 0.5
    b_night: float = 0.4
    b_short: float = 1.2
    b_holiday: dict[str, float] = field(default_factory=lambda: {   # float -> same for all groups
        "jewish": 0.3, "israeli": 0.3, "muslim": 0.3})
    # --- interaction: crowded AND understaffed (off by default) ---
    b_combo: float = 0.0
    combo_crowd_thr: float = 0.75
    combo_short_thr: float = 0.15
    # --- contagion ---
    branching: float = 0.375
    half_life_h: float = 11.0
    # --- non-stationarity (off by default) ---
    trend_per_year: float = 0.0
    regime_date: str | None = None
    regime_shift: float = 0.0
    # --- recording (perfect by default) ---
    report_prob: float = 1.0
    report_prob_night: float | None = None     # None -> same as report_prob
    report_prob_severe: float | None = None    # severity >= 2; None -> same as minor
    # --- severity ---
    severity_probs: tuple[float, ...] = (0.6, 0.3, 0.1)   # P(severity 1, 2, 3)
    b_sev_contagion: float = 1.0
    # --- covariate generation ---
    crowd_persistence_h: float = 0.972
    crowd_evening_peak: float = 0.6
    short_base_per_ward: dict[str, float] = field(default_factory=lambda: {
        "ER": 0.05, "Psych": 0.03, "Internal": 0.02, "Surgery": 0.0})
    short_night: float = 0.15
    short_weekend: float = 0.15
    short_crowd: float = 0.05                  # shortage per +1 SD crowding
    weekend_days: tuple[int, ...] = (4, 5)     # Fri, Sat (Israel)
    holiday_groups: tuple[str, ...] = GROUPS   # real calendar: jewish, israeli, muslim
    holiday_start_hour: int = 18               # holiday begins at ~sunset the evening before
    # --- per-ward overrides of any PER_WARD parameter ---
    ward_overrides: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.weekend_days = tuple(self.weekend_days)
        self.holiday_groups = tuple(self.holiday_groups)
        bad = set(self.holiday_groups) - set(GROUPS)
        if bad:
            raise ValueError(f"holiday_groups: unknown {sorted(bad)}; have {GROUPS}")
        if not isinstance(self.b_holiday, dict):
            self.b_holiday = {g: float(self.b_holiday) for g in GROUPS}
        bad = set(self.b_holiday) - set(GROUPS)
        if bad:
            raise ValueError(f"b_holiday: unknown groups {sorted(bad)}; have {GROUPS}")
        self.b_holiday = {g: float(self.b_holiday.get(g, 0.0)) for g in GROUPS}
        self.severity_probs = tuple(float(p) for p in self.severity_probs)
        _check(self)
        for ward, ov in self.ward_overrides.items():
            if ward not in self.base_rate_per_shift:
                raise ValueError(f"ward_overrides: unknown ward {ward!r}")
            bad = set(ov) - set(PER_WARD)
            if bad:
                raise ValueError(f"ward_overrides[{ward}]: not overridable: {sorted(bad)}")
            _check(self.for_ward(ward))

    def for_ward(self, ward: str) -> "SimConfig":
        """Effective config for one ward (overrides applied, no overrides left)."""
        ov = self.ward_overrides.get(ward, {})
        return dataclasses.replace(self, ward_overrides={}, **ov) if ov else self

    @property
    def decay_per_hour(self) -> float:
        return 0.5 ** (1.0 / self.half_life_h)

    @property
    def alpha_per_hour(self) -> float:
        # sum_{k>=1} alpha * d^k = alpha * d / (1 - d) = branching
        d = self.decay_per_hour
        return self.branching * (1 - d) / d

    def to_dict(self) -> dict:
        return asdict(self)


def _check(c: SimConfig) -> None:
    if not 0 <= c.branching < 1:
        raise ValueError(f"branching must be in [0, 1), got {c.branching}")
    if c.half_life_h <= 0:
        raise ValueError("half_life_h must be positive")
    for name in ("report_prob", "report_prob_night", "report_prob_severe"):
        v = getattr(c, name)
        if v is not None and not 0 < v <= 1:
            raise ValueError(f"{name} must be in (0, 1], got {v}")
    p = c.severity_probs
    if len(p) != len(SEVERITY_LEVELS) or min(p) <= 0 or abs(sum(p) - 1) > 1e-6:
        raise ValueError(f"severity_probs must be {len(SEVERITY_LEVELS)} positive numbers summing to 1, got {p}")
    if not 0 <= c.holiday_start_hour <= 23:
        raise ValueError(f"holiday_start_hour must be 0..23, got {c.holiday_start_hour}")


@dataclass
class SimResult:
    dataset: Dataset
    truth: pd.DataFrame      # hourly (time, ward, true_rate, true_count, recorded, holiday). NEVER a feature.
    config: SimConfig


def simulate(config: SimConfig | None = None, seed: int = 0) -> SimResult:
    cfg = config or SimConfig()
    rng = np.random.default_rng(seed)

    start = pd.Timestamp(cfg.start)
    n = cfg.n_days * 24
    t = pd.date_range(start, periods=n, freq="h")
    hour = t.hour.to_numpy()
    night = (hour < 8).astype(float)
    evening = (hour >= 16).astype(float)
    weekend = np.isin(t.dayofweek, cfg.weekend_days).astype(float)
    years = np.arange(n) / (24 * 365.25)
    after_regime = (t >= pd.Timestamp(cfg.regime_date)).astype(float) if cfg.regime_date else np.zeros(n)

    end = start + pd.Timedelta(days=cfg.n_days)
    holidays = holiday_dates(start, end, cfg.holiday_groups)
    # holiday "day" of each hour: date d covers [d-1 start_hour, d start_hour)
    hol_day = pd.Index((t + pd.Timedelta(hours=(24 - cfg.holiday_start_hour) % 24)).date)
    hol_by_group = {g: hol_day.isin(list(holiday_dates(start, end + pd.Timedelta(days=1), (g,))))
                    .astype(float) for g in cfg.holiday_groups}
    any_holiday = np.clip(sum(hol_by_group.values(), np.zeros(n)), 0, 1)

    events, context, truth = [], [], []
    for ward, base_shift in cfg.base_rate_per_shift.items():
        c = cfg.for_ward(ward)

        # crowding: sticky AR(1) with stationary variance 1, + evening peak, standardised
        eps = rng.normal(0, np.sqrt(1 - c.crowd_persistence_h ** 2), n)
        crowd = np.zeros(n)
        for i in range(1, n):
            crowd[i] = c.crowd_persistence_h * crowd[i - 1] + eps[i]
        crowd += c.crowd_evening_peak * evening
        crowd = (crowd - crowd.mean()) / crowd.std()

        shortage = np.clip(cfg.short_base_per_ward.get(ward, 0.0) + c.short_night * night
                           + c.short_weekend * weekend + c.short_crowd * crowd
                           + rng.normal(0, 0.05, n), 0, 0.5)
        combo = ((crowd > c.combo_crowd_thr) & (shortage > c.combo_short_thr)).astype(float)

        lam0 = np.exp(np.log(base_shift / 8) + c.b_crowd * crowd + c.b_night * night
                      + c.b_short * shortage + c.b_combo * combo
                      + sum(c.b_holiday[g] * h for g, h in hol_by_group.items())
                      + c.trend_per_year * years + c.regime_shift * after_regime)

        d, alpha = c.decay_per_hour, c.alpha_per_hour
        y = np.zeros(n, dtype=int)
        lam = np.zeros(n)
        e = 0.0
        for i in range(n):
            lam[i] = lam0[i] + alpha * e
            y[i] = rng.poisson(lam[i])
            e = d * (e + y[i])

        # one row per TRUE incident: severity, then whether it gets recorded
        idx = np.repeat(np.arange(n), y)
        sev = _draw_severity(c, 1 - lam0[idx] / lam[idx], rng)
        p_minor = np.where(night[idx] == 1,
                           c.report_prob if c.report_prob_night is None else c.report_prob_night,
                           c.report_prob)
        p_rep = p_minor if c.report_prob_severe is None else np.where(sev >= 2, c.report_prob_severe, p_minor)
        rec = rng.random(len(idx)) < p_rep
        idx, sev = idx[rec], sev[rec]
        recorded = np.bincount(idx, minlength=n)

        ev_time = t[idx] + pd.to_timedelta(rng.random(len(idx)) * 3600, unit="s")
        events.append(pd.DataFrame({"time": ev_time, "ward": ward, "severity": sev}))
        context.append(pd.DataFrame({"time": t, "ward": ward,
                                     "crowding": crowd.round(3), "shortage": shortage.round(3)}))
        truth.append(pd.DataFrame({"time": t, "ward": ward, "true_rate": lam,
                                   "true_count": y, "recorded": recorded,
                                   "holiday": any_holiday}))

    ev = pd.concat(events, ignore_index=True).sort_values(["time", "ward"]).reset_index(drop=True)
    ds = Dataset(
        events=ev,
        context=pd.concat(context, ignore_index=True),
        wards=list(cfg.base_rate_per_shift),
        start=start,
        end=end,
        holidays=holidays,
    ).validate()
    return SimResult(ds, pd.concat(truth, ignore_index=True), cfg)


def _draw_severity(c: SimConfig, contagion_share: np.ndarray, rng) -> np.ndarray:
    """Severity 1..3 per incident: cumulative logits of severity_probs, shifted
    toward more severe by b_sev_contagion * contagion_share."""
    p = np.asarray(c.severity_probs)
    at_least = np.cumsum(p[::-1])[::-1][1:]                # P(sev >= 2), P(sev >= 3)
    logit = np.log(at_least / (1 - at_least))
    shifted = 1 / (1 + np.exp(-(logit[None, :] + c.b_sev_contagion * contagion_share[:, None])))
    u = rng.random(len(contagion_share))
    return (1 + (u[:, None] < shifted).sum(axis=1)).astype(int)
