"""End-to-end smoke run: simulate -> validate -> aggregate -> profile.

    python scripts/smoke.py
"""
import time

import pandas as pd

from hif.data.aggregate import aggregate
from hif.eval.profile import profile, profile_spread
from hif.sim.hospital import SimConfig, simulate

pd.set_option("display.width", 160)

t0 = time.time()
res = simulate(SimConfig(n_days=1460), seed=0)
ds = res.dataset
print(f"simulated {len(ds.events)} incidents, {len(ds.wards)} wards, "
      f"{ds.start.date()}..{ds.end.date()} in {time.time() - t0:.1f}s")

day = aggregate(ds, "D")
print("\nward-day table:", day.shape)
print(day.head().round({"crowding": 3, "shortage": 3}).to_string(index=False))

print("\nprofile (seed 0):")
print(profile(ds).round(3).to_string())

print("\nseed-to-seed spread over 5 seeds (mean, std):")
spread = profile_spread(lambda s: simulate(SimConfig(n_days=1460), seed=s).dataset)
print(spread.loc[:, (["mean_per_shift", "dispersion_day", "acf_lag1_shift"], slice(None))]
      .round(3).to_string())
