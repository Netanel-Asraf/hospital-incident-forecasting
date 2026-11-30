# How it works

## One picture

```
                    configs/assumptions.yaml          configs/real_data.yaml
                    (register + worlds)               (column names, ward map)
                            |                                  |
                            v                                  v
                  hif/sim/hospital.py                 hif/data/real.py
                  simulate(cfg, seed)                 load_real(cfg)
                            \                                  /
                             \----------> Dataset <-----------/      hif/schema.py
                                   events  (time, ward, ...)          (the contract)
                                   context (time, ward, numeric...)
                                   holidays
                                         |
                       hif/data/aggregate.py: counts per (ward, bin)
                                         |
                       hif/features.py: make_table(ds, TaskSpec)
                       row (ward, t) = prediction at the START of bin t
                       features: lags, rolling sums, lagged context, calendar
                       (+ raw windows seq__* for sequence models)
                       target: any incident in [t+gap, t+gap+horizon)
                                         |
          hif/eval/harness.py: evaluate(table, models, task)
          rolling-origin folds (hif/eval/splits.py) x models (hif/models/)
          metrics (hif/eval/metrics.py): PR-AUC, ROC-AUC, recall@10% FPR,
          lift@10%, within-ward lift, Brier
                                         |
        run(): repeat over seeds  ->  summarize() / paired_diff()
                                         |
     scripts/run_worlds.py (synthetic)        scripts/check_real_data.py (real)
                     \                              /
                      scripts/make_report.py -> outputs/report/
```

## The modules

| Module | Job | Key idea |
|---|---|---|
| `schema.py` | data contract | every source produces the same `Dataset`; simulator truth is kept outside it so it can't leak |
| `sim/hospital.py` | synthetic hospital | hourly latent risk: `exp(effects)` + Hawkes contagion -> Poisson -> recorded with probability `report_prob` |
| `sim/config.py` | load register / worlds | the YAML is the only place parameters live; tests enforce it |
| `sim/calibrate.py` | fit simulator to real data | moment-match base rates, random search over night effect and contagion |
| `data/aggregate.py` | event log -> counts | any bin (`h`, `8h`, `D`), any shift start (`origin`), empty bins kept as 0 |
| `data/real.py` | hospital export -> Dataset | column/ward mapping, type filter, time zones, duplicates, load report |
| `features.py` | supervised table | timing convention; `drop_unlabeled=False` gives the rows to predict in production |
| `eval/splits.py` | walk-forward splits | train on past, test on next block, purge rows whose target crosses the cut |
| `eval/metrics.py` | rare-event metrics | no accuracy; alert-budget table; within-ward lift |
| `eval/profile.py` | dataset fingerprint | rate, zero days, dispersion, lag-1 ACF, night/day; same code for sim and real |
| `eval/compare.py` | real vs sim | z-scores against the simulator's seed-to-seed spread |
| `eval/sim2real.py` | does sim help? | train on real / sim / sim+real, test on the same real blocks |
| `eval/harness.py` | one experiment loop | same table, splits, metrics for every model; paired differences |
| `models/baselines.py` | the ladder | constant, persistence, ward rate, logistic, gradient boosting |
| `models/sequence.py` | window models | MiniRocket (+ time-ordered C choice), LSTM (+ time-ordered early stopping) |

## Rules the code enforces (tests)

- **No leakage:** deleting all data from time t onward must not change row t's
  features or windows (`test_features_use_only_the_past`, `test_sequence_window_has_no_leakage`).
  Verified that a planted leak makes it fail.
- **Splits are time-ordered and purged** (`test_rolling_origin_is_ordered_and_purged`).
- **Register = code:** every simulator parameter is in the register and the
  values match (`test_register_covers_every_parameter`, `test_register_matches_code_defaults`).
- **The simulator does what it claims:** Poisson regression recovers the planted
  effects; contagion and night effects show up in the profile; under-reporting
  rates are right.
- **Metrics are sane:** a constant score has PR-AUC = prevalence and lift ~1;
  the ward-rate model has within-ward lift exactly 1.
- **Real-data path works end to end** on a fake export with Hebrew names,
  bad rows, unmapped wards and duplicates.

## Adding a model

Write a class with `name`, `fit(train_table) -> self`, `predict(test_table) -> probabilities`,
pick its columns from the table (`feature_columns` or `sequence_array`), and add it
to a ladder. It is then evaluated exactly like every other model.

## Changing the task

Everything is driven by `TaskSpec`: `freq` (bin), `origin` (shift start),
`horizon`, `gap`, lag/window sizes, `seq_len`. Example - "at the start of each
8h shift starting 07:00, predict any incident in the next shift":
`TaskSpec(freq="8h", origin="07:00", gap=1, horizon=1)`.
