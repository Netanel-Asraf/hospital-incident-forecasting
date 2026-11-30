"""Compare a real dataset with a simulated world, in units of the simulator's
own seed-to-seed wobble (z-scores). |z| > 2 = a real mismatch, not luck."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from hif.eval.profile import profile
from hif.schema import Dataset

STATS = ["mean_per_shift", "share_zero_days", "dispersion_day", "acf_lag1_shift", "acf_lag3_shift",
         "repeat_24h", "shift0_vs_shift1"]


def sim_profiles(make_sim: Callable[[int], Dataset], seeds=range(5)) -> pd.DataFrame:
    return pd.concat({s: profile(make_sim(s)) for s in seeds}, names=["seed", "ward"])


def compare(real: Dataset, make_sim: Callable[[int], Dataset], seeds=range(5),
            sims: pd.DataFrame | None = None, scale: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows (ward, stat): real, sim_mean, sim_std, z, flag.

    scale: optional fixed (ward x stat) std table. Pass one estimated on many
    seeds when comparing many candidates with few seeds each; a std from 2-3
    seeds is too noisy to divide by.
    """
    sims = sim_profiles(make_sim, seeds) if sims is None else sims
    r = profile(real)
    rows = []
    for ward in r.index:
        if ward not in sims.index.get_level_values("ward"):
            continue
        s = sims.xs(ward, level="ward")
        for stat in STATS:
            mu = s[stat].mean()
            sd = scale.loc[ward, stat] if scale is not None else s[stat].std()
            # floor the wobble so a near-deterministic stat doesn't give infinite z
            sd = max(sd, 0.02 * abs(mu), 1e-6)
            z = (r.loc[ward, stat] - mu) / sd
            rows.append({"ward": ward, "stat": stat, "real": r.loc[ward, stat],
                         "sim_mean": mu, "sim_std": sd, "z": z, "mismatch": abs(z) > 2})
    return pd.DataFrame(rows)


def distance(cmp: pd.DataFrame) -> float:
    """One number for 'how far is the simulator': mean of z^2 (capped per stat)."""
    return float(np.mean(np.minimum(cmp.z.to_numpy() ** 2, 100)))
