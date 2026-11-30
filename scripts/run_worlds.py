"""Phase 2 experiment: does the model ranking survive a change of world?

    python scripts/run_worlds.py [--seeds 5] [--days 1460] [--worlds base drift ...]

For every world in configs/assumptions.yaml: profile, then the baseline
ladder (seeds x rolling-origin folds), then the GBM-vs-logistic gap and the
optimism of a (wrong) shuffled split.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from hif.eval.harness import paired_diff, run
from hif.eval.metrics import pr_auc
from hif.eval.profile import profile
from hif.features import TaskSpec, make_table
from hif.models.baselines import GradientBoosting, full_ladder, ladder
from pathlib import Path
from hif.sim.config import world_config, world_names
from hif.sim.hospital import simulate

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--days", type=int, default=1460)
ap.add_argument("--worlds", nargs="*", default=None)
ap.add_argument("--full", action="store_true", help="include MiniRocket and LSTM (slow)")
ap.add_argument("--out", default="outputs/worlds")
a = ap.parse_args()
pd.set_option("display.width", 220)

task = TaskSpec(seq_len=28 if a.full else 0)
models = full_ladder if a.full else ladder
worlds = a.worlds or world_names()
profiles, results, shuffle = {}, [], {}

for w in worlds:
    make_ds = lambda s, w=w: simulate(world_config(w, n_days=a.days), seed=s).dataset
    profiles[w] = profile(make_ds(0)).loc["ALL"]
    res = run(make_ds, models, task, seeds=range(a.seeds)).assign(world=w)
    results.append(res)

    # the wrong way: shuffled 5-fold on world seed 0
    table = make_table(make_ds(0), task)
    sc = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(table):
        p = GradientBoosting().fit(table.iloc[tr]).predict(table.iloc[te])
        sc.append(pr_auc(table.target.iloc[te], p))
    honest = res[(res.model == "gbm") & (res.seed == 0)].pr_auc.mean()
    shuffle[w] = {"time_split": honest, "shuffled": np.mean(sc), "optimism": np.mean(sc) - honest}
    print(f"done: {w}", flush=True)

res = pd.concat(results, ignore_index=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
res.to_csv(out / "results.csv", index=False)
pd.DataFrame(profiles).T.to_csv(out / "profiles.csv")
pd.DataFrame(shuffle).T.to_csv(out / "shuffle.csv")
order = list(dict.fromkeys(res.model))

print("\nProfiles (all wards, seed 0):")
print(pd.DataFrame(profiles).T[["mean_per_shift", "dispersion_day", "acf_lag1_shift", "shift0_vs_shift1"]]
      .round(3).to_string())

for metric in ("pr_auc", "within_ward_lift"):
    m = res.groupby(["world", "model"])[metric].agg(["mean", "std"])
    tbl = (m["mean"].round(3).astype(str) + " +- " + m["std"].round(3).astype(str)).unstack()[order]
    print(f"\n{metric} (mean +- std over seeds x folds):")
    print(tbl.loc[worlds].to_string())

rank = res.groupby(["world", "model"]).pr_auc.mean().unstack()[order].rank(axis=1, ascending=False)
print("\nRank by PR-AUC (1 = best):")
print(rank.loc[worlds].astype(int).to_string())

print("\nEach model - logistic, paired PR-AUC difference (mean +- std):")
diffs = {w: {m: paired_diff(res[res.world == w], m, "logistic") for m in order if m != "logistic"} for w in worlds}
print(pd.DataFrame({w: {m: f"{d['mean']:+.3f} +- {d['std']:.3f}" for m, d in dm.items()} for w, dm in diffs.items()}).T.to_string())

print("\nShuffled split vs time split (GBM, seed 0):")
print(pd.DataFrame(shuffle).T.loc[worlds].round(3).to_string())
