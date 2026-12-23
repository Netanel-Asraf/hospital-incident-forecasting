"""Sample data for the generator review: one normal week and one holiday week.

    python scripts/make_sample_weeks.py [--out outputs/v2/sample_weeks]

Both weeks come from the same simulated hospital (the multi-year run with the
seed in configs/generator.yaml), so they differ only by what the calendar and
the draws bring. Writes the record tables of each week as CSV, figures to
docs/generator_v2/ and the summary tables to docs/generator_v2/sample_weeks.md.

A third run repeats the holiday week with the holidays switched off: same
patients, staff, weather and random draws, so the difference is the holiday
rule alone. One week has few incidents, so the script also shows how much the
count moves when only the violence draws are repeated.
"""
import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hif.sim.records import generate, load_config
from hif.sim.rules import load_rules, weight

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2023-01-01")
ap.add_argument("--end", default="2026-01-01")
ap.add_argument("--normal", default="2025-11-16", help="Sunday that starts the normal week")
ap.add_argument("--holiday", default="2025-04-13", help="Sunday that starts the holiday week (Pesach 2025)")
ap.add_argument("--out", default="outputs/v2/sample_weeks")
ap.add_argument("--docs", default="docs/generator_v2")
a = ap.parse_args()

out, docs = Path(a.out), Path(a.docs)
docs.mkdir(parents=True, exist_ok=True)
cfg, rules = load_config(), load_rules()
rd = generate(a.start, a.end, cfg=cfg, rules=rules)
T = rd.tables
cfg_off = copy.deepcopy(cfg)
cfg_off["calendar"].update(holiday_groups=[], hebrew_vacations=[])
rd_off = generate(a.start, a.end, cfg=cfg_off, rules=rules, intercepts=rd.intercepts)
# "avg by hour of the day" chart in the 14.12 document
CHART = np.array([42.06, 37.40, 34.11, 32.01, 31.28, 31.20, 31.79, 32.92, 34.99, 40.36, 46.82, 53.02,
                  58.15, 61.72, 63.12, 64.40, 62.90, 61.81, 61.20, 59.45, 57.73, 54.68, 50.13, 46.01])
contrib = rd.info["incident_contributions"]
SEV_COLOR = {1: "#f2b134", 2: "#e4572e", 3: "#7b1e1e"}
WEEKS = {"normal": pd.Timestamp(a.normal), "holiday": pd.Timestamp(a.holiday)}


def week_slice(t0):
    t1 = t0 + pd.Timedelta(days=7)
    inw = lambda df, c="time": df[(df[c] >= t0) & (df[c] < t1)].reset_index(drop=True)
    tabs = {k: inw(v) for k, v in T.items() if k != "staff_roster"}
    # admissions of everyone present during the week, also those admitted before it
    adm_all = T["patient_admission"]
    dis_all = T["patient_discharge"].set_index("patient_id").time
    dis = adm_all.patient_id.map(dis_all)
    present = (adm_all.time < t1) & (dis.isna() | (dis >= t0))
    tabs["patient_admission"] = adm_all[present].reset_index(drop=True)
    tabs["staff_roster"] = T["staff_roster"]
    tabs["truth_expected_per_hour"] = inw(rd.truth)
    tabs["incident_breakdown"] = inw(contrib)
    return tabs


summary_rows, daily = [], []
for name, t0 in WEEKS.items():
    tabs = week_slice(t0)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for k, v in tabs.items():
        v.to_csv(d / f"{k}.csv", index=False)
    v = tabs["violence"]
    ext = tabs["external_hour"]
    tr = tabs["truth_expected_per_hour"]
    wh = tabs["ward_hour"]
    for w in rd.wards:
        vw = v[v.ward == w]
        summary_rows.append({
            "week": name, "ward": w,
            "admissions": int(((tabs["patient_admission"].ward == w) & (tabs["patient_admission"].time >= t0)).sum()),
            "mean_crowding": wh[wh.ward == w].crowding.mean(),
            "mean_wait_min": wh[wh.ward == w].wait_time_min.mean(),
            "expected_incidents": tr[tr.ward == w].expected_incidents.sum(),
            "incidents": len(vw),
            "by_escort": int((vw.actor == "escort").sum()),
            "severity_2plus": int((vw.severity >= 2).sum()),
        })
    for day, g in tr.groupby(tr.time.dt.normalize()):
        for w in rd.wards:
            daily.append({"week": name, "day": day, "ward": w,
                          "expected": g[g.ward == w].expected_incidents.sum(),
                          "observed": int(((v.ward == w) & (v.time.dt.normalize() == day)).sum()),
                          "holiday": int(ext[ext.time.dt.normalize() == day].holiday.max()),
                          "vacation": int(ext[ext.time.dt.normalize() == day].vacation.max())})

    # ---- timeline figure ---------------------------------------------------
    fig, axes = plt.subplots(len(rd.wards), 1, figsize=(13, 2.6 * len(rd.wards)), sharex=True)
    for ax, w in zip(axes, rd.wards):
        trw = tr[tr.ward == w]
        ax.fill_between(trw.time, trw.expected_incidents, step="post", color="#5b8def", alpha=0.35,
                        label="expected incidents per hour (simulator only)")
        ax.set_ylabel(w)
        ax2 = ax.twinx()
        whw = wh[wh.ward == w]
        ax2.plot(whw.time, whw.crowding, color="#333333", lw=1, label="crowding")
        ax2.set_ylim(0, max(1.6, whw.crowding.max() * 1.1))
        ax2.set_ylabel("crowding", fontsize=8)
        for t, s in v[v.ward == w][["time", "severity"]].itertuples(index=False):
            ax.axvline(t, color=SEV_COLOR[s], lw=2)
        hol = ext[ext.holiday == 1].time
        vac = ext[ext.vacation == 1].time
        for t in vac:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="#c7e9c0", alpha=0.25, lw=0)
        for t in hol:
            ax.axvspan(t, t + pd.Timedelta(hours=1), color="#74c476", alpha=0.35, lw=0)
        ax.set_ylim(0, max(0.12, trw.expected_incidents.max() * 1.15))
    axes[0].set_title(f"{name} week from {t0.date()}: hourly risk (blue), crowding (black), incidents "
                      f"(lines: yellow verbal, red physical, dark injury); green = holiday / vacation")
    fig.tight_layout()
    fig.savefig(docs / f"week_{name}.png", dpi=110)
    plt.close(fig)

summary = pd.DataFrame(summary_rows)
daily = pd.DataFrame(daily)

# ---- daily comparison figure ---------------------------------------------
fig, axes = plt.subplots(1, len(rd.wards), figsize=(14, 3.6), sharey=False)
for ax, w in zip(axes, rd.wards):
    for name, c in (("normal", "#5b8def"), ("holiday", "#e4572e")):
        dw = daily[(daily.week == name) & (daily.ward == w)]
        x = np.arange(len(dw))
        ax.plot(x, dw.expected, "-o", color=c, label=f"{name}: expected")
        ax.plot(x, dw.observed, "x", color=c, ms=9, label=f"{name}: observed")
    ax.set_xticks(range(7), ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    ax.set_title(w)
axes[0].set_ylabel("incidents per day")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(docs / "weeks_daily.png", dpi=110)
plt.close(fig)

# ---- what the holiday itself does, and how noisy one week is ---------------
def week_total(r, t0):
    t1 = t0 + pd.Timedelta(days=7)
    f = lambda d: d[(d.time >= t0) & (d.time < t1)]
    return float(f(r.truth).expected_incidents.sum()), len(f(r.tables["violence"]))


effect = pd.DataFrame(
    [("normal week", *week_total(rd, WEEKS["normal"])),
     ("holiday week, holidays switched off", *week_total(rd_off, WEEKS["holiday"])),
     ("holiday week", *week_total(rd, WEEKS["holiday"]))],
    columns=["week", "expected_incidents", "incidents"])
# Hourly probabilities are small, so repeating only the violence draws gives a Poisson count.
redraw = np.random.default_rng(1).poisson(effect.expected_incidents.to_numpy()[:, None], (3, 100_000))
effect["redraw_p5"], effect["redraw_p95"] = np.percentile(redraw, [5, 95], axis=1)
p_more = float((redraw[2] > redraw[0]).mean())
fig, ax = plt.subplots(figsize=(9, 3.4))
for k, c in ((0, "#5b8def"), (2, "#e4572e")):
    n_, f_ = np.unique(redraw[k], return_counts=True)
    ax.bar(n_ + (0.2 if k else -0.2), f_ / redraw.shape[1], 0.4, color=c,
           label=f"{effect.week[k]}: expected {effect.expected_incidents[k]:.1f}, this sample {effect.incidents[k]}")
ax.set_xlabel("incidents in the week, all wards")
ax.set_ylabel("share of re-draws")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(docs / "weeks_redraw.png", dpi=110)
plt.close(fig)

# ---- rule curves -----------------------------------------------------------
rl = rules["rules"]
n = len(rl)
cols = 6
fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(16, 2.3 * np.ceil(n / cols)))
for ax, r in zip(axes.flat, rl):
    wgt = weight(r, rules)
    if r["shape"] == "categorical":
        ks = list(r["levels"])
        ax.bar(range(len(ks)), [wgt * r["levels"][k] for k in ks], color="#5b8def")
        ax.set_xticks(range(len(ks)), [k[:4] for k in ks], fontsize=7)
    else:
        xs = [p[0] for p in r["points"]]
        span = xs[-1] - xs[0]
        x = np.linspace(xs[0] - 0.1 * span, xs[-1] + 0.1 * span, 200)
        y = np.interp(x, xs, [p[1] for p in r["points"]])
        if r.get("applies_from") is not None:
            y = np.where(x < r["applies_from"], 0, y)
        ax.plot(x, wgt * y, color="#5b8def")
    ax.set_title(f"{r['id']} {r['variable']} ({r['actor']})", fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=7)
for ax in list(axes.flat)[n:]:
    ax.axis("off")
fig.suptitle("Log-odds added by each rule (weight x effect)", fontsize=10)
fig.tight_layout()
fig.savefig(docs / "rule_curves.png", dpi=110)
plt.close(fig)

# ---- hour-of-day and day-of-week profiles over the whole run -------------
v_all = T["violence"]
wh_all = T["ward_hour"]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
for w in rd.wards:
    hw = wh_all[wh_all.ward == w]
    prof = hw.groupby(hw.time.dt.hour).crowding.mean()
    axes[0].plot(prof.index, prof / prof.mean(), label=f"{w} crowding")
axes[0].plot(range(24), CHART / CHART.mean(), "k:", lw=2, label="chart in the 14.12 document")
eh = rd.truth.groupby(rd.truth.time.dt.hour).expected_incidents.sum()
axes[0].plot(eh.index, eh / eh.mean(), "--", color="#e4572e", label="expected incidents")
axes[0].set_xlabel("hour of day")
axes[0].set_ylabel("relative to daily mean")
axes[0].legend(fontsize=7)
order = [6, 0, 1, 2, 3, 4, 5]
vd = v_all.groupby(v_all.time.dt.dayofweek).size().reindex(order)
ed = rd.truth.groupby(rd.truth.time.dt.dayofweek).expected_incidents.sum().reindex(order)
axes[1].bar(range(7), ed / ed.mean(), color="#5b8def", label="expected")
axes[1].plot(range(7), vd / vd.mean(), "kx", label="drawn")
axes[1].legend(fontsize=7)
axes[1].set_xticks(range(7), ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
axes[1].set_ylabel("incidents relative to mean day")
axes[1].set_title(f"{a.start} to {a.end}", fontsize=9)
fig.tight_layout()
fig.savefig(docs / "profiles.png", dpi=110)
plt.close(fig)

# ---- one worked example of the decision function ---------------------------
hw_ = contrib[(contrib.time >= WEEKS["holiday"]) & (contrib.time < WEEKS["holiday"] + pd.Timedelta(days=7))]
ex = hw_.sort_values("log_odds_actor").iloc[-1]
rule_cols = [r["id"] for r in rl]
ex_tab = pd.DataFrame({"term": ["baseline", "escort_offset"] + rule_cols,
                       "variable": ["ward baseline", "escort channel offset"] + [r["variable"] for r in rl],
                       "log_odds": [ex["baseline"], ex["escort_offset"]] + [ex[c] for c in rule_cols]})
ex_tab = ex_tab[ex_tab.log_odds.abs() > 1e-9]

md = ["# Sample weeks (generator v2)", "",
      f"Generated by `python scripts/make_sample_weeks.py` from one simulated hospital, "
      f"{a.start} to {a.end}, seed {rd.info['seed']}. All numbers are placeholders.", "",
      "## The two weeks", "",
      summary.to_markdown(index=False, floatfmt=".2f"), "",
      "Expected incidents are the sum of the simulator's hourly probabilities; observed are the draws.", "",
      "![daily](weeks_daily.png)", "",
      "## What the holiday itself does", "",
      effect.to_markdown(index=False, floatfmt=".1f"), "",
      "The middle row is the holiday week with the same patients, staff, weather and random draws, but no "
      f"holiday. `redraw` is the 5% to 95% range of the count when only the violence draws are repeated: one week "
      f"is noisy, and the holiday week has more incidents than the normal week in {p_more:.0%} of the re-draws.", "",
      "![redraw](weeks_redraw.png)", "",
      "### Normal week", "", "![normal](week_normal.png)", "",
      "### Holiday week (Pesach 2025: holiday on Sunday and Saturday, school vacation all week)", "",
      "![holiday](week_holiday.png)", "",
      "## Whole run: hour of day and day of week", "", "![profiles](profiles.png)", "",
      "## Rule curves", "", "![rules](rule_curves.png)", "",
      f"## Worked example: the highest-risk incident of the holiday week", "",
      f"{ex['time']} in {ex['ward']}, actor = {ex['actor']}. The log-odds of the actor's channel is the sum "
      f"of the terms below ({ex['log_odds_actor']:.2f}), so P = sigmoid = "
      f"{1 / (1 + np.exp(-ex['log_odds_actor'])):.4f} for a full hour. Both channels over the time the patient was "
      f"there give P = {ex['p_hour']:.4f}; the uniform draw was {ex['u_draw']:.4f}, below P, so an incident happened.", "",
      ex_tab.to_markdown(index=False, floatfmt=".3f"), "",
      "Every incident has the same breakdown in `incident_breakdown.csv` of its week.", ""]
(docs / "sample_weeks.md").write_text("\n".join(md), encoding="utf-8")
effect.to_csv(out / "holiday_effect.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)
daily.to_csv(out / "daily.csv", index=False)
print(summary.round(2).to_string(index=False))
print(effect.round(2).to_string(index=False), f"\nP(holiday > normal) = {p_more:.2f}")
print(f"\nwrote {out}/ and {docs}/")
