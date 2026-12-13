"""Rule-based latent-risk simulator of violent incidents (v1).

Resolution: HOURLY, so the output can be aggregated to any unit / bin later.

For every ward and hour:
    log_rate = log(base_rate_per_shift / 8)
             + b_crowd * crowding + b_night * is_night
             + b_short * shortage + b_holiday * is_holiday
             + b_combo * [crowding > combo_crowd_thr AND shortage > combo_short_thr]
             + trend_per_year * years_since_start
             + regime_shift * [time >= regime_date]
    rate     = exp(log_rate) + contagion
    true incidents ~ Poisson(rate)
    RECORDED incidents ~ Binomial(true, report_prob (night: report_prob_night))

Contagion is Hawkes-style and driven by TRUE incidents (unrecorded ones
still raise tension). It is parametrised in expert-friendly terms:
    branching   = expected number of extra incidents one incident triggers
    half_life_h = hours until that extra risk halves

Holidays are the REAL Israeli calendar (hif.calendars): Jewish holidays and
Israeli national days from the Hebrew calendar, Muslim holidays from the Hijri
calendar. `holiday_groups` picks which of them raise risk.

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
            "trend_per_year", "regime_shift", "report_prob", "report_prob_night")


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
    b_holiday: float = 0.3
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
    # --- covariate generation ---
    crowd_persistence_h: float = 0.972
    crowd_evening_peak: float = 0.6
    weekend_days: tuple[int, ...] = (4, 5)     # Fri, Sat (Israel)
    holiday_groups: tuple[str, ...] = GROUPS   # real calendar: jewish, israeli, muslim
    # --- per-ward overrides of any PER_WARD parameter ---
    ward_overrides: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.weekend_days = tuple(self.weekend_days)
        self.holiday_groups = tuple(self.holiday_groups)
        bad = set(self.holiday_groups) - set(GROUPS)
        if bad:
            raise ValueError(f"holiday_groups: unknown {sorted(bad)}; have {GROUPS}")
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
    for name in ("report_prob", "report_prob_night"):
        v = getattr(c, name)
        if v is not None and not 0 < v <= 1:
            raise ValueError(f"{name} must be in (0, 1], got {v}")


@dataclass
class SimResult:
    dataset: Dataset
    truth: pd.DataFrame      # hourly (time, ward, true_rate, true_count). NEVER a feature.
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

    holidays = holiday_dates(start, start + pd.Timedelta(days=cfg.n_days), cfg.holiday_groups)
    holiday = pd.Index(t.date).isin(list(holidays)).astype(float)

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

        shortage = np.clip(0.15 * night + 0.15 * weekend + rng.normal(0, 0.05, n), 0, 0.5)
        combo = ((crowd > c.combo_crowd_thr) & (shortage > c.combo_short_thr)).astype(float)

        lam0 = np.exp(np.log(base_shift / 8) + c.b_crowd * crowd + c.b_night * night
                      + c.b_short * shortage + c.b_holiday * holiday + c.b_combo * combo
                      + c.trend_per_year * years + c.regime_shift * after_regime)

        d, alpha = c.decay_per_hour, c.alpha_per_hour
        y = np.zeros(n, dtype=int)
        lam = np.zeros(n)
        e = 0.0
        for i in range(n):
            lam[i] = lam0[i] + alpha * e
            y[i] = rng.poisson(lam[i])
            e = d * (e + y[i])

        p_night = c.report_prob if c.report_prob_night is None else c.report_prob_night
        p_rep = np.where(night == 1, p_night, c.report_prob)
        recorded = rng.binomial(y, p_rep)

        idx = np.repeat(np.arange(n), recorded)
        ev_time = t[idx] + pd.to_timedelta(rng.random(len(idx)) * 3600, unit="s")
        events.append(pd.DataFrame({"time": ev_time, "ward": ward}))
        context.append(pd.DataFrame({"time": t, "ward": ward,
                                     "crowding": crowd.round(3), "shortage": shortage.round(3)}))
        truth.append(pd.DataFrame({"time": t, "ward": ward, "true_rate": lam,
                                   "true_count": y, "recorded": recorded}))

    ev = pd.concat(events, ignore_index=True).sort_values(["time", "ward"]).reset_index(drop=True)
    ds = Dataset(
        events=ev,
        context=pd.concat(context, ignore_index=True),
        wards=list(cfg.base_rate_per_shift),
        start=start,
        end=start + pd.Timedelta(days=cfg.n_days),
        holidays=holidays,
    ).validate()
    return SimResult(ds, pd.concat(truth, ignore_index=True), cfg)
