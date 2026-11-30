"""Phase 4: turn experiment outputs into report tables and figures.

    python scripts/run_worlds.py --full --seeds 3     # -> outputs/worlds/
    python scripts/make_report.py                     # -> outputs/report/

Reads outputs/worlds/{results,profiles,shuffle}.csv and, if present,
outputs/real/ (from check_real_data.py). Writes report.md + PNG figures.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hif.eval.harness import paired_diff

ap = argparse.ArgumentParser()
ap.add_argument("--worlds", default="outputs/worlds")
ap.add_argument("--real", default="outputs/real")
ap.add_argument("--out", default="outputs/report")
a = ap.parse_args()
src, out = Path(a.worlds), Path(a.out)
out.mkdir(parents=True, exist_ok=True)

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LEARNED, TRIVIAL = "#257de0", "#b3b3b3"
TRIVIAL_MODELS = {"constant", "persistence", "ward_rate"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": TEXT, "axes.titlecolor": TEXT})

res = pd.read_csv(src / "results.csv")
worlds = list(dict.fromkeys(res.world))
models = list(dict.fromkeys(res.model))


def small_multiples(metric, xlabel, ref=None, fname=None):
    g = res.groupby(["world", "model"])[metric].agg(["mean", "std"])
    cols = 3
    rows = -(-len(worlds) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.1 * rows + 0.6), sharex=True, squeeze=False)
    for ax, w in zip(axes.flat, worlds):
        d = g.loc[w].reindex(models)[::-1]
        colors = [TRIVIAL if m in TRIVIAL_MODELS else LEARNED for m in d.index]
        ax.barh(d.index, d["mean"], xerr=d["std"], color=colors, height=0.6,
                error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 0})
        if ref is not None:
            ax.axvline(ref, color=MUTED, lw=1, ls="--")
        ax.set_title(w, loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for ax in axes.flat[len(worlds):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=160)
    plt.close(fig)


small_multiples("pr_auc", "PR-AUC on future test blocks (mean +- std over seeds x folds)", fname="pr_auc_by_world.png")
small_multiples("within_ward_lift", "within-ward lift (1 = no better than knowing the ward)", ref=1.0,
                fname="within_ward_lift_by_world.png")

# ---- tables ----------------------------------------------------------------------
def fmt(metric):
    g = res.groupby(["world", "model"])[metric].agg(["mean", "std"])
    t = (g["mean"].map("{:.3f}".format) + " ± " + g["std"].map("{:.3f}".format)).unstack()[models]
    return t.loc[worlds].to_markdown()


diff_rows = {}
for w in worlds:
    r = res[res.world == w]
    diff_rows[w] = {m: f"{d['mean']:+.3f} ± {d['std']:.3f}"
                    for m in models if m != "logistic"
                    for d in [paired_diff(r, m, "logistic")]}
diffs = pd.DataFrame(diff_rows).T

rank = res.groupby(["world", "model"]).pr_auc.mean().unstack()[models].rank(axis=1, ascending=False).astype(int)

md = ["# Results report", "",
      "All numbers below are on SIMULATED data with placeholder assumptions "
      "(configs/assumptions.yaml). They test the pipeline and compare methods; "
      "they are not findings about hospitals.", "",
      f"Runs per (world, model): {res.groupby(['world', 'model']).size().iloc[0]} (seeds x rolling-origin folds).", "",
      "## PR-AUC", "", "![PR-AUC](pr_auc_by_world.png)", "", fmt("pr_auc"), "",
      "## Within-ward lift", "",
      "PR-AUC / prevalence inside each ward, averaged. 1.0 = the model knows only which ward is dangerous.", "",
      "![lift](within_ward_lift_by_world.png)", "", fmt("within_ward_lift"), "",
      "## Paired difference vs logistic regression (PR-AUC)", "",
      "Same world, seed and fold for both models. A gap smaller than its std is a tie.", "",
      diffs.to_markdown(), "",
      "## Rank by mean PR-AUC (1 = best)", "", rank.loc[worlds].to_markdown(), ""]

if (src / "profiles.csv").exists():
    prof = pd.read_csv(src / "profiles.csv", index_col=0)
    md += ["## World profiles (all wards, seed 0)", "", prof.round(3).to_markdown(), ""]
if (src / "shuffle.csv").exists():
    sh = pd.read_csv(src / "shuffle.csv", index_col=0)
    md += ["## Shuffled vs time-ordered split (GBM, seed 0)", "", sh.round(3).to_markdown(), ""]

real = Path(a.real)
if (real / "summary.md").exists():
    md += ["## Real data", "", f"See `{real / 'summary.md'}` (load report, decision point, "
           "calibration, models on real data, sim-to-real).", ""]

(out / "report.md").write_text("\n".join(md))
print(f"wrote {out / 'report.md'} and figures")
