# hospital-incident-forecasting

Forecasting violent incidents in hospitals from time-series data.
Ben-Gurion University of the Negev, Computer Science project.

## Core idea: a data contract

Real data is not available yet. Everything is built against a fixed schema
(`src/hif/schema.py`), so the synthetic generator today and the hospital
loader later are interchangeable:

```
generator (synthetic)   -+
                         +-> Dataset (events + context) -> aggregate(unit, bin) -> features -> models -> eval
real-data loader (later) +
```

- `events`: one row per incident (`time`, `ward`, optional extras).
- `context`: covariates known at that time, per (`ward`, `time`), numeric.
- Simulator-only ground truth (`true_rate`) is returned separately and is never a feature.

## Layout

```
src/hif/schema.py          data contract + validation
configs/assumptions.yaml   assumptions register + named simulated worlds
src/hif/sim/hospital.py    rule-based latent-risk simulator (hourly, contagion, interaction, drift, under-reporting)
src/hif/sim/config.py      load register / worlds into SimConfig
src/hif/data/aggregate.py  event log -> (ward, bin) count table, any bin / shift origin
src/hif/eval/profile.py    fingerprint of a dataset; compare synthetic vs real
src/hif/features.py        supervised table; row t = prediction at the START of bin t
src/hif/eval/splits.py     rolling-origin (walk-forward) splits with purging
src/hif/eval/metrics.py    PR-AUC, alert-budget table, calibration, within-ward lift
src/hif/eval/harness.py    same table / splits / metrics for every model, over seeds
src/hif/models/baselines.py constant, persistence, ward rate, logistic, gradient boosting
tests/                     pytest suite (incl. a leakage test)
scripts/smoke.py           end-to-end run of the data side
scripts/run_baselines.py   phase-1 experiment: the baseline ladder
scripts/run_worlds.py      phase-2 experiment: ladder across all worlds
scripts/render_register.py docs/assumptions.md for expert interviews
docs/findings.md           log of results and lessons
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/smoke.py
python scripts/run_baselines.py
```

## Plan

| Phase | When | Output |
|---|---|---|
| 0. Skeleton | Dec 2026, week 1 | schema, simulator v0, aggregation, profile, tests |
| 1. Evaluation harness + baselines | Dec 2026 | rolling-origin split, PR-AUC, alert-budget table, per-ward breakdown; constant / yesterday / ward rate / LR / GBM |
| 2. Generator v1 | Jan 2027 | config from the assumptions register, several "worlds", recover-planted-truth tests |
| 3. Model ladder | Feb-Mar 2027 | MiniRocket, LSTM/TCN, optionally PatchTST / Chronos, same harness, 5+ seeds |
| Parallel: real data | ~end Feb 2027 | loader to schema, profile vs synthetic, calibrate generator, sim-to-real test |
| 4. Report | after phase 3 | the ladder: what each step of complexity bought |

All simulator parameters are placeholders until replaced by expert input or real data.

## Authors

Netanel Asraf, Yeeli Meliar, Dvir Dayan
