"""Timeline of daily predictions vs what happened: hits, misses, false alarms.

    python scripts/run_timeline.py [--world base] [--seed 0] [--model logistic]
                                   [--alert-rate 0.3] [--show-days 90]

Trains the model with the usual rolling-origin folds, so every day in the test
period gets an honest out-of-sample risk. Staff get an alert on the riskiest
--alert-rate share of ward-days (the same "alert budget" as alert_table).
Each ward-day with an incident is then a HIT (alerted) or a MISS (not alerted);
an alert on a quiet day is a FALSE ALARM.

Every run overwrites, in docs/results/:
    timeline.png   the chart
    weights.md     logistic-regression weights before training, after the first
                   training (fold 0) and after the last (fold 3)
    events.csv     the simulated incidents of the first 4 years (or fewer), one row each:
                   reported      False = happened but never reported (hidden from the model)
                   true_rate     simulator's expected incidents per hour, that ward and hour
                   predicted_risk, alert, day_outcome
                                 the model's risk for that ward-day, whether it alerted, and
                                 hit / miss / false_alarm / quiet (empty before the test period)
and appends one line to docs/results/run_history.md.
"""
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hif.eval.harness import evaluate
from hif.eval.metrics import pr_auc
from hif.eval.splits import rolling_origin
from hif.features import TaskSpec, make_table
from hif.models.baselines import Logistic, ladder
from hif.sim.config import world_config
from hif.sim.hospital import simulate

ap = argparse.ArgumentParser()
ap.add_argument("--world", default="base")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="logistic",
                choices=["constant", "persistence", "ward_rate", "logistic", "gbm"])
ap.add_argument("--alert-rate", type=float, default=0.3, help="share of ward-days that get an alert")
ap.add_argument("--show-days", type=int, default=90, help="days shown in the chart (end of test period)")
ap.add_argument("--days", type=int, default=1460, help="total simulated days (train + test)")
ap.add_argument("--test-years", type=float, default=None,
                help="length of the test period in years (default: last half of the data)")
ap.add_argument("--out", default="docs/results")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

# ---- predict ---------------------------------------------------------------------
task = TaskSpec()
sim = simulate(world_config(a.world, n_days=a.days), seed=a.seed)
ds = sim.dataset
table = make_table(ds, task)
model = next(m for m in ladder(a.seed) if m.name == a.model)
N_FOLDS = 4
n_bins = table.time.nunique()
test_frac = 0.125 if a.test_years is None else a.test_years * 365 / (N_FOLDS * n_bins)
_, preds = evaluate(table, [model], task, n_folds=N_FOLDS, test_frac=test_frac)
d = preds.sort_values(["time", "ward"]).reset_index(drop=True)

# alert on the top alert-rate share of ward-days (ties broken reproducibly, as in alert_table)
order = np.lexsort((np.random.default_rng(20261130).random(len(d)), -d.p.to_numpy()))
k = max(1, int(round(a.alert_rate * len(d))))
d["alert"] = False
d.loc[order[:k], "alert"] = True
threshold = d.p.iloc[order[k - 1]]
d["outcome"] = np.select([d.alert & (d.y == 1), ~d.alert & (d.y == 1), d.alert & (d.y == 0)],
                         ["hit", "miss", "false_alarm"], "quiet")

n = d.outcome.value_counts().reindex(["hit", "miss", "false_alarm", "quiet"], fill_value=0)
recall = n.hit / max(n.hit + n.miss, 1)
precision = n.hit / max(n.hit + n.false_alarm, 1)
score = pr_auc(d.y, d.p)

# ---- chart -----------------------------------------------------------------------
TEXT, MUTED, GRID, LINE = "#191919", "#666666", "#e6e6e6", "#257de0"
STYLE = {"hit": dict(marker="o", color="#1a9e50", s=34, label="hit (incident, alerted)", zorder=4),
         "miss": dict(marker="X", color="#d63a3a", s=46, label="miss (incident, no alert)", zorder=4),
         "false_alarm": dict(marker="o", facecolors="none", edgecolors="#e08a00", s=34,
                             linewidths=1.3, label="false alarm (alert, no incident)", zorder=3)}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TEXT})

start = d.time.max() - pd.Timedelta(days=a.show_days - 1)
view = d[d.time >= start]
wards = list(dict.fromkeys(ds.wards))
fig, axes = plt.subplots(len(wards), 1, figsize=(11, 1.75 * len(wards) + 1.2), sharex=True, sharey=True)
for ax, w in zip(np.atleast_1d(axes), wards):
    v = view[view.ward == w]
    ax.plot(v.time, v.p, color=LINE, lw=1.4, label="predicted risk")
    ax.axhline(threshold, color=MUTED, lw=1, ls="--", label="alert threshold")
    for kind, style in STYLE.items():
        s = v[v.outcome == kind]
        ax.scatter(s.time, s.p, **style)
    c = v.outcome.value_counts()
    ax.set_title(f"{w}   ·   {c.get('hit', 0)} hits, {c.get('miss', 0)} misses, "
                 f"{c.get('false_alarm', 0)} false alarms", loc="left", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_ylabel("risk")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 0.96))
fig.suptitle(f"Daily incident risk, last {a.show_days} days   ·   world '{a.world}', seed {a.seed}, "
             f"{a.model}, alerts on top {a.alert_rate:.0%} of ward-days", x=0.01, ha="left",
             fontsize=11, fontweight="bold", color=TEXT)
fig.text(0.01, 0.005, f"Whole test period ({d.time.min():%d %b %Y} - {d.time.max():%d %b %Y}): "
         f"{n.hit} hits, {n.miss} misses (recall {recall:.0%}), {n.false_alarm} false alarms "
         f"(precision {precision:.0%}), PR-AUC {score:.3f}.  Simulated data.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig(out / "timeline.png", dpi=160)
plt.close(fig)

# ---- run history -----------------------------------------------------------------
hist = out / "run_history.md"
if not hist.exists():
    hist.write_text("# Run history\n\nOne line per run, newest last. Simulated data.\n\n", encoding="utf-8")
line = (f"- {datetime.now():%Y-%m-%d %H:%M} | timeline | {a.world}, seed {a.seed}, {a.days / 365:g}y data "
        f"(test {(d.time.max() - d.time.min()).days / 365:.1f}y), {a.model}, "
        f"alert top {a.alert_rate:.0%} | PR-AUC {score:.3f} | {n.hit} hits, {n.miss} misses "
        f"(recall {recall:.0%}), {n.false_alarm} false alarms (precision {precision:.0%})\n")
with open(hist, "a", encoding="utf-8") as f:
    f.write(line)

# ---- weights: before training, after the first fold, after the last fold ----------
setting = (f"world '{a.world}', seed {a.seed}, {a.days / 365:g} years of data, "
           f"generated {datetime.now():%Y-%m-%d %H:%M}")
folds = list(rolling_origin(table.time, N_FOLDS, test_frac, task.purge, task.freq))
fitted = []
for f in (folds[0], folds[-1]):
    lr = Logistic().fit(table[f.train])
    est = lr.clf[-1]
    names = ["(intercept)"] + list(lr._X(table.head(1)).columns)
    fitted.append((f, pd.Series([est.intercept_[0], *est.coef_[0]], index=names)))
(f0, w0), (f1, w1) = fitted
w = pd.DataFrame({"start (before training)": 0.0,
                  f"after first training (data to {f0.cut:%Y-%m-%d})": w0,
                  f"end: after last training (data to {f1.cut:%Y-%m-%d})": w1})
w["change"] = w.iloc[:, 2] - w.iloc[:, 1]
w = w.reindex(["(intercept)"] + list(w0.drop("(intercept)").abs().sort_values(ascending=False).index))
(out / "weights.md").write_text(
    "# Logistic regression weights\n\n"
    f"{setting}. Always the logistic model, whatever --model was.\n\n"
    "- Training starts with every weight at 0 (the solver's starting point).\n"
    "- Features are standardised first, so a weight is the change in log-odds of an incident\n"
    "  when that feature rises by one standard deviation. Positive = more risk.\n"
    f"- The model is retrained {N_FOLDS} times on a growing window; this shows the first and last.\n"
    "- Rows are sorted by the size of the first trained weight.\n\n"
    + w.round(3).to_markdown() + "\n", encoding="utf-8")

# ---- events: the incident list, first 4 years at most -------------------------------
# recorded incidents, plus the ones that happened but were never reported (from the
# simulator's hidden truth; a random minute in their hour, own rng so the sim is unchanged)
truth = sim.truth
missed = truth[truth.true_count > truth.recorded]
missed = missed.loc[missed.index.repeat(missed.true_count - missed.recorded)]
rng_ev = np.random.default_rng(a.seed + 1)
ev = pd.concat([
    ds.events.assign(reported=True),
    pd.DataFrame({"time": missed.time.to_numpy() + pd.to_timedelta(rng_ev.random(len(missed)) * 3600, unit="s"),
                  "ward": missed.ward.to_numpy(), "reported": False}),
], ignore_index=True).sort_values(["time", "ward"]).reset_index(drop=True)
ev = ev[ev.time < ev.time.min().normalize() + pd.DateOffset(years=4)]

# true_rate: the simulator's expected incidents per hour, for that ward and hour
ev["hour"] = ev.time.dt.floor("h")
ev = ev.merge(truth[["time", "ward", "true_rate"]].rename(columns={"time": "hour"}),
              on=["hour", "ward"], how="left")
# the model's prediction for that ward-day (test period only; empty before it)
ev["day"] = ev.time.dt.floor("D")
ev = ev.merge(d[["time", "ward", "p", "alert", "outcome"]].rename(columns={"time": "day"}),
              on=["day", "ward"], how="left")
pd.DataFrame({"time": ev.time.dt.strftime("%Y-%m-%d %H:%M"), "ward": ev.ward.values,
              "reported": ev.reported.values, "true_rate": ev.true_rate.round(4).values,
              "predicted_risk": ev.p.round(4).values, "alert": ev.alert.values,
              "day_outcome": ev.outcome.values}).to_csv(out / "events.csv", index=False)

print(f"wrote {out / 'timeline.png'}, {out / 'weights.md'}, {out / 'events.csv'} ({len(ev)} events)")
print(f"added to {hist}:\n{line}", end="")
