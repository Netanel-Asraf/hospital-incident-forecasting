"""Create a FAKE 'hospital export' to rehearse the real-data path.

It looks like a messy real export (Hebrew column and ward names, day-first
dates, an unmapped ward, duplicates, a bad timestamp, non-violent rows) and is
generated from a HIDDEN world whose parameters differ from the register, so
calibration has something to find:
    base rates x1.4, b_night 0.6, branching 0.55, half_life 20h

    python scripts/make_fake_real_data.py     -> data/fake_real/*.csv
"""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from hif.sim.config import world_config
from hif.sim.hospital import simulate

HIDDEN = dict(b_night=0.6, branching=0.55, half_life_h=20.0)
NAMES = {"ER": "מיון", "Psych": "פסיכיאטריה", "Internal": "פנימית א", "Surgery": "כירורגיה"}


def make(out_dir: Path, n_days: int = 1095, seed: int = 42) -> Path:
    cfg = world_config("base", n_days=n_days, start="2023-01-01", **HIDDEN)
    cfg = dataclasses.replace(cfg, base_rate_per_shift={w: r * 1.4 for w, r in cfg.base_rate_per_shift.items()})
    res = simulate(cfg, seed=seed)
    ev = res.dataset.events
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "תאריך_ושעה": ev.time.dt.strftime("%d/%m/%Y %H:%M"),
        "מחלקה": ev.ward.map(NAMES),
        "סוג_אירוע": "אלימות פיזית",
        "חומרה": rng.integers(1, 4, len(ev)),
    })
    noise = pd.DataFrame({                       # rows the loader must clean
        "תאריך_ושעה": ["31/02/2024 10:00", "05/05/2024 12:00", "06/05/2024 09:30"],
        "מחלקה": ["מיון", "יולדות", "מיון"],
        "סוג_אירוע": ["אלימות פיזית", "אלימות פיזית", "נפילה"],
        "חומרה": [1, 1, 1],
    })
    df = pd.concat([df, noise, df.iloc[:5]], ignore_index=True)      # + 5 duplicates
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "incidents.csv", index=False)

    ctx = res.dataset.context
    pd.DataFrame({"time": ctx.time, "ward": ctx.ward.map(NAMES),
                  "occupancy_z": ctx.crowding, "missing_staff": ctx.shortage}).to_csv(
        out_dir / "occupancy.csv", index=False)
    pd.DataFrame({"date": sorted(res.dataset.holidays)}).to_csv(out_dir / "holidays.csv", index=False)
    return out_dir


if __name__ == "__main__":
    out = make(Path(__file__).resolve().parents[1] / "data" / "fake_real")
    print(f"wrote fake export to {out}")
