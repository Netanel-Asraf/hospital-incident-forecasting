"""Rule-based latent-risk simulator of violent incidents (v0).

Port of the learning-book simulator, moved from 8-hour shifts to HOURLY
resolution so the output can be aggregated to any unit / bin later.

For every ward and hour:
    log_rate = log(base_rate_per_hour)
             + b_crowd * crowding + b_night * is_night
             + b_short * shortage + b_holiday * is_holiday
    rate     = exp(log_rate) + contagion
    count    ~ Poisson(rate); each incident gets a uniform time inside the hour.

Contagion is Hawkes-style: each incident adds a bump to future rates that
decays geometrically. It is parametrised in expert-friendly terms:
    branching   = expected number of extra incidents one incident triggers
    half_life_h = hours until that extra risk halves

EVERY DEFAULT BELOW IS A PLACEHOLDER (invented for teaching), not a fact
about real hospitals. They will be replaced by the assumptions register.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from hif.schema import Dataset


@dataclass
class SimConfig:
    # base incidents per 8-hour shift, per ward
    base_rate_per_shift: dict[str, float] = field(default_factory=lambda: {
        "ER": 0.10, "Psych": 0.14, "Internal": 0.03, "Surgery": 0.015})
    n_days: int = 730
    start: str = "2024-01-01"
    b_crowd: float = 0.5        # log-risk per 1 SD of crowding
    b_night: float = 0.4        # hours 00-08
    b_short: float = 1.2        # per unit of shortage (shortage is 0..0.5)
    b_holiday: float = 0.3
    branching: float = 0.375    # extra incidents per incident; must be < 1
    half_life_h: float = 11.0
    crowd_persistence_h: float = 0.972   # AR(1) per hour (~0.8 per shift)
    crowd_evening_peak: float = 0.6      # added 16:00-24:00
    weekend_days: tuple[int, ...] = (4, 5)  # Fri, Sat (Israel)
    holidays_per_30_days: float = 1.0

    def __post_init__(self):
        if not 0 <= self.branching < 1:
            raise ValueError(f"branching must be in [0, 1), got {self.branching}")
        if self.half_life_h <= 0:
            raise ValueError("half_life_h must be positive")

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


@dataclass
class SimResult:
    dataset: Dataset
    truth: pd.DataFrame      # (time, ward, true_rate) hourly. NEVER a feature.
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

    n_hol = int(round(cfg.n_days * cfg.holidays_per_30_days / 30))
    hol_idx = rng.choice(cfg.n_days, size=n_hol, replace=False)
    holidays = {(start + pd.Timedelta(days=int(i))).date() for i in hol_idx}
    holiday = np.isin(np.arange(n) // 24, hol_idx).astype(float)

    d, alpha = cfg.decay_per_hour, cfg.alpha_per_hour
    events, context, truth = [], [], []
    for ward, base_shift in cfg.base_rate_per_shift.items():
        # crowding: sticky AR(1) noise + evening peak, standardised
        # noise scaled so the AR(1) has stationary variance 1
        eps = rng.normal(0, np.sqrt(1 - cfg.crowd_persistence_h ** 2), n)
        crowd = np.zeros(n)
        for i in range(1, n):
            crowd[i] = cfg.crowd_persistence_h * crowd[i - 1] + eps[i]
        crowd += cfg.crowd_evening_peak * evening
        crowd = (crowd - crowd.mean()) / crowd.std()

        shortage = np.clip(0.15 * night + 0.15 * weekend + rng.normal(0, 0.05, n), 0, 0.5)

        lam0 = np.exp(np.log(base_shift / 8) + cfg.b_crowd * crowd + cfg.b_night * night
                      + cfg.b_short * shortage + cfg.b_holiday * holiday)

        y = np.zeros(n, dtype=int)
        lam = np.zeros(n)
        e = 0.0
        for i in range(n):
            lam[i] = lam0[i] + alpha * e
            y[i] = rng.poisson(lam[i])
            e = d * (e + y[i])

        idx = np.repeat(np.arange(n), y)
        ev_time = t[idx] + pd.to_timedelta(rng.random(len(idx)) * 3600, unit="s")
        events.append(pd.DataFrame({"time": ev_time, "ward": ward}))
        context.append(pd.DataFrame({"time": t, "ward": ward,
                                     "crowding": crowd.round(3), "shortage": shortage.round(3)}))
        truth.append(pd.DataFrame({"time": t, "ward": ward, "true_rate": lam}))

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
