"""Run the whole real-data path in one command.

    python scripts/check_real_data.py configs/real_data.yaml [--full]

Steps (each prints a section and writes to outputs/real/):
  1. load + clean       -> load report (what was dropped and why)
  2. decision point     -> GO / NO-GO for switching main experiments to real data
  3. real vs simulator  -> profile z-scores against the register's base world
  4. calibrate          -> tune the simulator to the real profile; save as a world
  5. models on real     -> the same ladder, same harness, on real data
  6. sim-to-real        -> train on (calibrated) simulation, test on real
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from hif.data.real import load_real
from hif.eval.compare import compare, distance
from hif.eval.harness import evaluate, paired_diff, summarize
from hif.eval.sim2real import sim_to_real
from hif.features import TaskSpec, make_table
from hif.models.baselines import GradientBoosting, Logistic, WardRate, full_ladder, ladder
from hif.sim.calibrate import calibrate, config_to_world
from hif.sim.config import world_config
from hif.sim.hospital import simulate

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--full", action="store_true", help="also MiniRocket and LSTM")
ap.add_argument("--out", default="outputs/real")
a = ap.parse_args()
pd.set_option("display.width", 200)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
md = []


def section(title, body=""):
    print(f"\n=== {title} ===\n{body}")
    md.append(f"## {title}\n\n```\n{body}\n```\n")


# 1. load -----------------------------------------------------------------------
ds, rep = load_real(a.config)
section("1. Load report", str(rep))

# 2. decision point ---------------------------------------------------------------
crit = yaml.safe_load(Path(a.config).read_text()).get("decision", {})
days = (ds.end - ds.start).days
per_ward = ds.events.ward.value_counts().reindex(ds.wards, fill_value=0)
checks = {
    f"days >= {crit.get('min_days', 365)}": days >= crit.get("min_days", 365),
    f"every ward has >= {crit.get('min_events_per_ward', 30)} events":
        bool((per_ward >= crit.get("min_events_per_ward", 30)).all()),
    f"context columns present: {crit.get('required_context', [])}":
        set(crit.get("required_context", [])) <= set(ds.context_columns),
}
verdict = "GO: switch main experiments to real data" if all(checks.values()) else \
    "NO-GO: keep synthetic data as the main track; use real data for comparison only"
section("2. Decision point", "\n".join(f"[{'x' if v else ' '}] {k}" for k, v in checks.items()) + f"\n\n{verdict}")

# 3. real vs register base world ---------------------------------------------------
base = world_config("base", n_days=days, start=str(ds.start.date()))
base_wards = {w: base.base_rate_per_shift.get(w, 0.05) for w in ds.wards}
base = world_config("base", n_days=days, start=str(ds.start.date()), base_rate_per_shift=base_wards,
                    ward_overrides={})
cmp0 = compare(ds, lambda s: simulate(base, seed=s).dataset, seeds=range(5))
cmp0.to_csv(out / "compare_base.csv", index=False)
mism = cmp0[cmp0.mismatch]
section("3. Real vs simulator (register base world)",
        f"distance (mean z^2): {distance(cmp0):.2f}\nmismatches |z|>2:\n" +
        (mism[["ward", "stat", "real", "sim_mean", "sim_std", "z"]].round(3).to_string(index=False) if len(mism) else "none"))

# 4. calibrate --------------------------------------------------------------------
best, trials = calibrate(ds, base)
trials.to_csv(out / "calibration_trials.csv", index=False)
cmp1 = compare(ds, lambda s: simulate(best, seed=s).dataset, seeds=range(5))
cmp1.to_csv(out / "compare_calibrated.csv", index=False)
world = config_to_world(best, world_config("base"))
(out / "calibrated_world.yaml").write_text(yaml.safe_dump({"calibrated": world}, allow_unicode=True, sort_keys=False))
section("4. Calibrated simulator",
        f"best of {len(trials)} candidates:\n{trials.head(5).round(3).to_string(index=False)}\n\n"
        f"distance before {distance(cmp0):.2f} -> after {distance(cmp1):.2f}\n"
        f"remaining mismatches: {int(cmp1.mismatch.sum())}\n"
        f"world overrides written to {out / 'calibrated_world.yaml'} (paste under `worlds:` to use it)")

# 5. models on real data -------------------------------------------------------------
task = TaskSpec(seq_len=28 if a.full else 0)
table = make_table(ds, task)
res, preds = evaluate(table, (full_ladder if a.full else ladder)(0), task)
res.to_csv(out / "real_results.csv", index=False)
preds.to_csv(out / "real_predictions.csv", index=False)
summ = summarize(res.assign(seed=0))
lines = [summ.round(3).to_string(), "", "paired PR-AUC vs logistic:"]
for m in dict.fromkeys(res.model):
    if m != "logistic":
        d = paired_diff(res.assign(seed=0), m, "logistic")
        lines.append(f"  {m:12s} {d['mean']:+.3f} +- {d['std']:.3f}")
section("5. Model ladder on REAL data", "\n".join(lines))

# 6. sim-to-real ---------------------------------------------------------------------
sim = simulate(best, seed=123).dataset
s2r = sim_to_real(ds, sim, lambda: [WardRate(), Logistic(), GradientBoosting()], TaskSpec())
s2r.to_csv(out / "sim2real.csv", index=False)
tbl = s2r.pivot_table(index="model", columns="regime", values="pr_auc", aggfunc="mean")[["real", "sim", "sim+real"]]
tbl["gap_real_minus_sim"] = tbl["real"] - tbl["sim"]
section("6. Sim-to-real (PR-AUC on real test blocks)", tbl.round(3).to_string())

(out / "summary.md").write_text("# Real-data check\n\n" + "\n".join(md))
print(f"\nwrote {out}/summary.md and CSVs")
