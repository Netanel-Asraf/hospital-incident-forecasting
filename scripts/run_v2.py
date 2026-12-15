"""Generator v2 end to end: several years of records -> forecasting models -> rule recovery.

    python scripts/run_v2.py [--start 2023-01-01] [--end 2026-01-01] [--seeds 3]

1. Generates the years (seed 0 is also written to outputs/v2/years/ as CSV).
2. Forecasting task: at the start of each 8-hour shift (07, 15, 23), will
   the ward have at least one violent incident during the shift? The
   baseline ladder runs in the rolling-origin harness, one simulated
   hospital per seed. "oracle" is a ceiling, not a model: it uses the
   simulator's true probabilities for the shift, including patients who
   have not arrived yet.
3. Rule recovery: a logistic regression on the patient-hour records (seed 0)
   with every rule variable cut into bins. Its coefficients are compared to
   the curves in configs/rules.yaml: which rules can three years of data
   show, and which are lost in the noise.
Writes docs/results/v2_results.md and figures next to it.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from hif.eval.harness import evaluate, paired_diff, summarize
from hif.eval.metrics import alert_table, pr_auc
from hif.features import TaskSpec, feature_columns, make_table
from hif.models.baselines import Model, ladder
from hif.sim.records import generate, load_config, to_dataset
from hif.sim.rules import load_rules, weight

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2023-01-01")
ap.add_argument("--end", default="2026-01-01")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--out", default="outputs/v2/years")
ap.add_argument("--docs", default="docs/results")
a = ap.parse_args()
pd.set_option("display.width", 200)
docs = Path(a.docs)
docs.mkdir(parents=True, exist_ok=True)

TASK = TaskSpec(freq="8h", origin="07:00", horizon=1, gap=0, n_lags=6, windows=(3, 21), context_window=3)


class Oracle(Model):
    """Ceiling: P(at least one incident in the shift) from the simulator's own probabilities."""
    name = "oracle (ceiling)"

    def __init__(self, truth_by_bin: pd.Series):
        self.t = truth_by_bin

    def predict(self, test):
        lam = self.t.reindex(pd.MultiIndex.from_frame(test[["ward", "time"]])).fillna(0).to_numpy()
        return 1 - np.exp(-lam)


def shift_truth(rd) -> pd.Series:
    tr = rd.truth.copy()
    off = pd.Timedelta(hours=7)
    tr["time"] = (tr.time - off).dt.floor("8h") + off
    return tr.groupby(["ward", "time"]).expected_incidents.sum()


# ---------------------------------------------------------------------------
# 1 + 2. years and forecasting
# ---------------------------------------------------------------------------
cfg, rules = load_config(), load_rules()
results, rd0, table0, preds0 = [], None, None, None
yearly = []
for s in range(a.seeds):
    rd = generate(a.start, a.end, cfg=cfg, rules=rules, seed=s, keep_patient_hours=(s == 0))
    ds = to_dataset(rd)
    table = make_table(ds, TASK)
    models = ladder(s) + [Oracle(shift_truth(rd))]
    res, preds = evaluate(table, models, TASK)
    results.append(res.assign(seed=s))
    v = rd.tables["violence"]
    yearly.append(v.groupby([v.time.dt.year, "ward"]).size().rename(f"seed{s}"))
    if s == 0:
        rd0, table0, preds0 = rd, table, preds
    print(f"seed {s}: {len(rd.tables['violence'])} incidents, {len(table)} shift rows")
results = pd.concat(results, ignore_index=True)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for k, v in rd0.tables.items():
    v.to_csv(out / f"{k}.csv.gz", index=False)
rd0.truth.to_csv(out / "truth_expected_per_hour.csv.gz", index=False)
rd0.info["incident_contributions"].to_csv(out / "incident_breakdown.csv.gz", index=False)
(out / "meta.json").write_text(json.dumps({"start": a.start, "end": a.end, "seed": 0,
                                           "intercepts": {k: float(v) for k, v in rd0.intercepts.items()},
                                           "n_patient_hours": rd0.info["n_patient_hours"]}, indent=2))

summ = summarize(results)
print(summ.round(3).to_string())
names = [m for m in dict.fromkeys(results.model) if not m.startswith("oracle")]
pairs = [(hi, lo) for lo, hi in zip(names, names[1:])] + [("oracle (ceiling)", "gbm")]
diffs = pd.DataFrame([{"comparison": f"{hi} - {lo}", **paired_diff(results, hi, lo).to_dict()} for hi, lo in pairs])

# per ward, all seeds, all folds
per_ward = results.groupby("model")[["pr_auc"]].mean()
pw = []
for m in names[-2:] + ["oracle (ceiling)"]:
    p = preds0[preds0.model == m]
    for w, g in p.groupby("ward"):
        pw.append({"model": m, "ward": w, "prevalence": g.y.mean(), "pr_auc": pr_auc(g.y, g.p),
                   "pr_auc / prevalence": pr_auc(g.y, g.p) / g.y.mean()})
pw = pd.DataFrame(pw)

# alert budget, last fold, seed 0
last = preds0[preds0.fold == preds0.fold.max()]
alerts = []
for m in ("gbm", "oracle (ceiling)"):
    t = alert_table(last[last.model == m].y, last[last.model == m].p).assign(model=m)
    alerts.append(t)
alerts = pd.concat(alerts)[["model", "alert_rate", "precision", "recall", "lift"]]

# what the GBM leans on: permutation importance on the last fold (seed 0)
from hif.eval.splits import rolling_origin
from hif.models.baselines import GradientBoosting
folds = list(rolling_origin(table0.time, 4, 0.125, TASK.purge, TASK.freq))
tr, te = table0[folds[-1].train], table0[folds[-1].test]
gbm = GradientBoosting(seed=0).fit(tr)


pi = permutation_importance(gbm.clf, te[gbm.cols].astype(float), te.target, scoring="average_precision",
                            n_repeats=5, random_state=0)
imp = pd.DataFrame({"feature": gbm.cols, "pr_auc_drop": pi.importances_mean,
                    "sd": pi.importances_std}).sort_values("pr_auc_drop", ascending=False).head(12)

# ---------------------------------------------------------------------------
# 3. rule recovery on the patient-hour records
# ---------------------------------------------------------------------------
ph = rd0.patient_hours
rl = {r["id"]: r for r in rules["rules"]}
esc = ph.escort_present.to_numpy() == 1
BINS = {   # rule id -> (column, bin edges or None for categories, rows it applies to)
    "R1": ("crowding", [0, .4, .6, .8, 1.0, 1.2, 9], None),
    "R2": ("wait_time_min", [0, 30, 60, 90, 120, 180, 240, 1e9], None),
    "R3": ("n_guards", None, None),
    "R4": ("staff_patient_ratio", [0, .1, .2, .3, .4, .5, 9], None),
    "R5": ("ward_satisfaction", [0, 3.0, 3.25, 3.5, 3.75, 9], None),
    "R6": ("consultations", None, None),
    "R7": ("age", [16, 30, 45, 60, 75, 200], "adult"),
    "R8": ("male", None, None),
    "R9": ("hours_since_admission", [0, 3, 6, 12, 24, 48, 72, 1e9], None),
    "R10": ("vas_pain", None, None),
    "R11": ("psych_hospitalizations", [0, 1, 2, 3, 99], None),
    "R12": ("past_violence", None, None),
    "R13": ("diagnosis_severity", None, None),
    "R14": ("escort_age", [16, 25, 35, 45, 55, 65, 200], "escort"),
    "R15": ("escort_male", None, "escort"),
    "R16": ("staff_seniority_years", [0, 2, 5, 10, 15, 20, 99], None),
    "R17": ("staff_role", None, None),
    "R18": ("staff_hours_into_shift", [0, 1, 2, 3, 4, 5, 6, 7, 9], None),
    "R19": ("staff_male", None, None),
    "R20": ("day_of_week", None, None),
    "R21": ("holiday_or_vacation", None, None),
    "R22": ("security_threat", [0, .1, .3, .6, 2], None),
    "R23": ("temperature_c", [-20, 5, 10, 15, 20, 25, 30, 35, 60], None),
}


def true_contrib(rid: str) -> np.ndarray:
    r = rl[rid]
    col = BINS[rid][0]
    w = weight(r, rules)
    x = ph[col]
    if r["shape"] == "categorical":
        return w * x.astype(str).map(r["levels"]).fillna(0).to_numpy(float)
    xs, ys = zip(*r["points"])
    e = np.interp(x.to_numpy(float), xs, ys)
    if r.get("applies_from") is not None:
        e = np.where(x.to_numpy(float) < r["applies_from"], 0, e)
    return w * e


cols, binned = [], {}
for rid, (col, edges, scope) in BINS.items():
    x = ph[col]
    lab = (x.astype(str) if edges is None else
           pd.cut(x.astype(float), edges, right=False, include_lowest=True).astype(str))
    lab = pd.Series(lab.to_numpy(), dtype=object)
    if scope == "escort":
        lab[~esc] = "no escort"
    if scope == "adult":
        lab[(ph.age < 16).to_numpy()] = "under 16"
    binned[rid] = lab
design = pd.concat([pd.get_dummies(binned[rid], prefix=rid, prefix_sep="=", dtype=np.int8) for rid in BINS]
                   + [pd.get_dummies(ph.ward.astype(str), prefix="ward", dtype=np.int8)], axis=1)
y = ph.violence.to_numpy()
rng = np.random.default_rng(0)
neg_keep = 0.05
keep = (y == 1) | (rng.random(len(y)) < neg_keep)
clf = LogisticRegression(C=1.0, max_iter=5000)
clf.fit(design[keep].to_numpy(np.float32), y[keep])
coef = pd.Series(clf.coef_[0], index=design.columns)

rec_rows, curves = [], {}
for rid, (col, edges, scope) in BINS.items():
    lab = binned[rid]
    tc = pd.Series(true_contrib(rid))
    if scope == "escort":
        tc[~esc] = np.nan
    if scope == "adult":
        tc[(ph.age < 16).to_numpy()] = np.nan
    g = pd.DataFrame({"bin": lab, "true": tc}).dropna().groupby("bin")
    t = g.true.mean()
    n = g.size()
    learned = coef[[f"{rid}={b}" for b in t.index]].to_numpy()
    w = n.to_numpy() / n.sum()
    t_c = t.to_numpy() - np.sum(w * t.to_numpy())
    l_c = learned - np.sum(w * learned)
    if edges is not None:
        order = np.argsort([float(str(b).split(",")[0].strip("[(")) for b in t.index])
    else:
        pref = ["sun", "mon", "tue", "wed", "thu", "fri", "sat",
                "reception", "technical", "nursing", "resident", "specialist"]
        def key(b):
            try:
                return (0, float(b))
            except ValueError:
                return (1, pref.index(b) if b in pref else 99)
        order = \
            np.array(sorted(range(len(t.index)), key=lambda i: key(str(t.index[i]))))
    curves[rid] = (np.array(t.index)[order], t_c[order], l_c[order], n.to_numpy()[order])
    rho = spearmanr(t_c, l_c).statistic if len(t_c) > 2 and np.ptp(t_c) > 0 else np.nan
    same_sign = (np.sign(l_c[np.argmax(t_c)] - l_c[np.argmin(t_c)]) > 0) if np.ptp(t_c) > 0 else np.nan
    rec_rows.append({"rule": rid, "variable": rl[rid]["variable"], "strength": rl[rid]["strength"],
                     "true_range": np.ptp(t_c), "learned_range": np.ptp(l_c),
                     "spearman": rho, "direction_ok": bool(same_sign) if same_sign == same_sign else None})
rec = pd.DataFrame(rec_rows)

fig, axes = plt.subplots(4, 6, figsize=(18, 11))
for ax, (rid, (b, t, l, n)) in zip(axes.flat, curves.items()):
    x = np.arange(len(b))
    ax.plot(x, t, "o-", color="#5b8def", label="rule (true)")
    ax.plot(x, l, "s--", color="#e4572e", label="learned")
    ax.set_xticks(x, [str(s)[:9] for s in b], rotation=60, fontsize=6)
    ax.set_title(f"{rid} {rl[rid]['variable']} ({rl[rid]['strength']})", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
for ax in list(axes.flat)[len(curves):]:
    ax.axis("off")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Rule recovery from 3 years of patient-hour records: centred log-odds per bin "
             "(blue = rules.yaml, red = logistic regression on the generated data)", fontsize=10)
fig.tight_layout()
fig.savefig(docs / "v2_rule_recovery.png", dpi=100)
plt.close(fig)

# PR-AUC per model figure
fig, ax = plt.subplots(figsize=(8, 3.5))
order_m = list(dict.fromkeys(results.model))
bx = [results[results.model == m].pr_auc for m in order_m]
ax.boxplot(bx, tick_labels=order_m)
ax.set_ylabel("PR-AUC (per seed x fold)")
ax.set_title("Will this ward have an incident this shift? (3 wards, 8-hour shifts)", fontsize=9)
fig.tight_layout()
fig.savefig(docs / "v2_pr_auc.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
fmt = dict(index=False, floatfmt=".3f")
sm = summ.copy()
sm.columns = [f"{c[0]} {c[1]}" for c in sm.columns]
yr = pd.concat(yearly, axis=1)
md = [
    "# Results: generator v2 (Eran's rules, 14.12.2026)", "",
    f"`python scripts/run_v2.py --start {a.start} --end {a.end} --seeds {a.seeds}`. "
    "Every number in the generator is a placeholder, so these results say what the rules make "
    "learnable, not anything about a real hospital.", "",
    "## Data", "",
    f"{a.seeds} simulated hospitals (seeds), each {a.start} to {a.end}, wards {', '.join(rd0.wards)}. "
    f"Seed 0: {rd0.info['n_patient_hours']:,} patient-hours, "
    f"{len(rd0.tables['patient_admission']):,} admissions, {len(rd0.tables['violence']):,} incidents.", "",
    "Incidents per year and ward:", "", yr.reset_index().to_markdown(index=False), "",
    "## Forecasting: incident in this ward during the next shift?", "",
    f"Task: `{TASK}`. Rows = (ward, 8-hour shift starting 07/15/23). Features: past incidents, "
    "the previous shift's ward context (crowding, wait, staffing, guards, satisfaction, patient and staff mix, "
    "weather, security), and calendar facts of the shift itself. Rolling-origin, 4 folds, "
    f"{a.seeds} seeds.", "",
    "![pr_auc](v2_pr_auc.png)", "",
    sm.reset_index().to_markdown(index=False, floatfmt=".3f"), "",
    "Paired PR-AUC differences (same seed and fold):", "", diffs.to_markdown(**fmt), "",
    "Per ward, seed 0, all folds:", "", pw.to_markdown(**fmt), "",
    "Alert budget, seed 0, last fold:", "", alerts.to_markdown(**fmt), "",
    "What the GBM leans on (permutation importance, PR-AUC drop, seed 0, last fold):", "",
    imp.to_markdown(**fmt), "",
    "## Rule recovery from the records", "",
    "Logistic regression on all patient-hours of seed 0 (every positive, 5% of the negatives), every "
    "rule variable in bins, escort variables only while an escort is present. `true_range` is how much "
    "the rule moves the log-odds across the bins, `learned_range` the same for the fitted model, "
    "`spearman` how well the shapes agree, `direction_ok` whether the bin the rule says is worst is "
    "above the bin it says is best.", "",
    rec.to_markdown(**fmt), "",
    "![recovery](v2_rule_recovery.png)", "",
]
(docs / "v2_results.md").write_text("\n".join(md), encoding="utf-8")
results.to_csv(out / "model_results.csv", index=False)
rec.to_csv(out / "rule_recovery.csv", index=False)
print(diffs.round(3).to_string(index=False))
print(pw.round(3).to_string(index=False))
print(imp.round(4).to_string(index=False))
print(rec.round(3).to_string(index=False))
print(yr)
