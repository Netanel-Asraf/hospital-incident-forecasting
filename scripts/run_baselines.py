"""Phase 1 experiment: the baseline ladder on simulated data.

    python scripts/run_baselines.py [--freq D] [--horizon 1] [--seeds 5]

5 simulated worlds (same rules, different seeds) x 4 rolling-origin folds.
"""
import argparse

import pandas as pd

from hif.eval.harness import evaluate, paired_diff, run, summarize
from hif.eval.metrics import alert_table, calibration_table
from hif.features import TaskSpec, make_table
from hif.models.baselines import ladder
from hif.sim.hospital import SimConfig, simulate

ap = argparse.ArgumentParser()
ap.add_argument("--freq", default="D")
ap.add_argument("--horizon", type=int, default=1)
ap.add_argument("--gap", type=int, default=0)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--days", type=int, default=1460)
a = ap.parse_args()

pd.set_option("display.width", 200)
task = TaskSpec(freq=a.freq, horizon=a.horizon, gap=a.gap)
make_ds = lambda s: simulate(SimConfig(n_days=a.days), seed=s).dataset

res = run(make_ds, ladder, task, seeds=range(a.seeds))
print(f"task: {task}\nruns per model: {res.groupby('model').size().iloc[0]} (seeds x folds)\n")
print(summarize(res).round(3).to_string())

print("\nIs each rung better than the one below? (paired PR-AUC difference)")
names = list(dict.fromkeys(res.model))
for lo, hi in zip(names, names[1:]):
    d = paired_diff(res, hi, lo)
    print(f"  {hi:12s} - {lo:12s}: {d['mean']:+.3f} +- {d['std']:.3f}  wins {d['share_a_wins']:.0%}")

# detail for one world, last fold: what staff would see
table = make_table(make_ds(0), task)
_, preds = evaluate(table, ladder(0), task)
last = preds[(preds.model == "gbm") & (preds.fold == preds.fold.max())]
print("\nGBM, world 0, last fold - alert budget:")
print(alert_table(last.y, last.p).round(3).to_string(index=False))
print("\nGBM calibration:")
print(calibration_table(last.y, last.p).round(3).to_string())
print("\nGBM PR-AUC per ward (last fold):")
from hif.eval.metrics import pr_auc
print(last.groupby("ward").apply(lambda g: pd.Series({"prevalence": g.y.mean(), "pr_auc": pr_auc(g.y, g.p)}),
                                 include_groups=False).round(3).to_string())
