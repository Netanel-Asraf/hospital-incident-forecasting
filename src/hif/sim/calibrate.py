"""Tune the simulator so its profile matches real data.

Only parameters that the incident log itself can identify are tuned:
  - base rate per ward        -> matched directly (moment matching)
  - b_night                   -> night/day ratio
  - branching, half_life_h    -> lag-1 autocorrelation and dispersion
Effects of crowding / staffing can only be calibrated if the real data has
those columns; until then they stay at the register values (and the
sensitivity analysis over worlds tells you whether that matters).

Method:
  1. For each contagion candidate on a grid (branching x half_life), moment-match
     the base rates (mean per shift) and b_night (night/day ratio) directly.
  2. Score the candidate by the z-score distance of its profile to the real one
     (eval/compare.py). All candidates use the SAME seeds (common random
     numbers), so differences between candidates are not just luck.
Note: base rate and contagion trade off (high base + weak contagion gives the
same mean as low base + strong contagion); only the mean is pinned down, and
dispersion / autocorrelation decide the contagion.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd

from hif.eval.compare import compare, distance, sim_profiles
from hif.eval.profile import profile
from hif.schema import Dataset
from hif.sim.hospital import SimConfig, simulate

GRID = {                              # within the register ranges
    "branching": (0.0, 0.15, 0.3, 0.45, 0.6, 0.7),
    "half_life_h": (4.0, 8.0, 16.0, 32.0),
}


def _matched(cfg: SimConfig, real: Dataset, seed: int, iters: int = 3) -> SimConfig:
    """Moment-match: base rate per ward -> mean per shift; b_night -> night/day ratio."""
    target = profile(real)
    for _ in range(iters):
        sim = profile(simulate(cfg, seed=seed).dataset)
        rates = {w: cfg.base_rate_per_shift[w] * target.loc[w, "mean_per_shift"]
                 / max(sim.loc[w, "mean_per_shift"], 1e-9) for w in real.wards}
        ratio = target.loc["ALL", "shift0_vs_shift1"] / sim.loc["ALL", "shift0_vs_shift1"]
        b_night = cfg.b_night + float(np.log(ratio)) if np.isfinite(ratio) and ratio > 0 else cfg.b_night
        cfg = dataclasses.replace(cfg, base_rate_per_shift=rates, b_night=b_night)
    return cfg


def calibrate(real: Dataset, start: SimConfig, grid: dict | None = None, seeds=(0, 1, 2),
              n_days: int | None = None, scale_seeds: int = 8) -> tuple[SimConfig, pd.DataFrame]:
    """Returns (best config, table of all candidates sorted by distance)."""
    grid = grid or GRID
    n_days = n_days or (real.end - real.start).days
    # the simulator must have exactly the real wards
    base = {w: start.base_rate_per_shift.get(w, np.mean(list(start.base_rate_per_shift.values())))
            for w in real.wards}
    start = dataclasses.replace(start, base_rate_per_shift=base,
                                ward_overrides={w: o for w, o in start.ward_overrides.items() if w in base},
                                start=str(real.start.date()), n_days=n_days)

    keys = list(grid)
    candidates = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]

    # noise scale per (ward, stat), estimated ONCE on many seeds of the matched start world
    ref = _matched(start, real, seed=1000)
    scale = sim_profiles(lambda s: simulate(ref, seed=s).dataset, range(500, 500 + scale_seeds)) \
        .groupby(level="ward").std()

    trials = []
    for params in candidates:
        cfg = _matched(dataclasses.replace(start, **params), real, seed=1000)
        sims = sim_profiles(lambda s: simulate(cfg, seed=s).dataset, seeds)
        d = distance(compare(real, None, sims=sims, scale=scale))
        trials.append({**params, "b_night": cfg.b_night, "distance": d, "config": cfg})

    table = pd.DataFrame(trials).sort_values("distance").reset_index(drop=True)
    return table.config.iloc[0], table.drop(columns="config")


def config_to_world(cfg: SimConfig, reference: SimConfig) -> dict:
    """Overrides (vs. the register) that define the calibrated world, for YAML."""
    out = {}
    for f in dataclasses.fields(SimConfig):
        v = getattr(cfg, f.name)
        if f.name in ("n_days", "start"):
            continue
        if v != getattr(reference, f.name):
            if isinstance(v, dict):
                v = {k: round(float(x), 5) if isinstance(x, float) else x for k, x in v.items()}
            elif isinstance(v, float):
                v = round(v, 4)
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
    return out
