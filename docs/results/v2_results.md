# Results: generator v2 (Eran's rules, 14.12.2026)

`python scripts/run_v2.py --start 2023-01-01 --end 2026-01-01 --seeds 3`. Every number in the generator is a placeholder, so these results say what the rules make learnable, not anything about a real hospital.

## Data

3 simulated hospitals (seeds), each 2023-01-01 to 2026-01-01, wards ER, Internal, Psych. Seed 0: 3,326,275 patient-hours, 179,806 admissions, 1,765 incidents.

Incidents per year and ward:

|   time | ward     |   seed0 |   seed1 |   seed2 |
|-------:|:---------|--------:|--------:|--------:|
|   2023 | ER       |     366 |     369 |     318 |
|   2023 | Internal |      82 |     119 |      94 |
|   2023 | Psych    |     123 |     135 |     136 |
|   2024 | ER       |     343 |     396 |     386 |
|   2024 | Internal |      80 |      86 |      92 |
|   2024 | Psych    |     151 |     152 |     155 |
|   2025 | ER       |     373 |     395 |     391 |
|   2025 | Internal |      93 |      87 |      82 |
|   2025 | Psych    |     154 |     140 |     165 |

## Forecasting: incident in this ward during the next shift?

Task: `TaskSpec(freq='8h', origin='07:00', horizon=1, gap=0, n_lags=6, windows=(3, 21), context_window=3, seq_len=0)`. Rows = (ward, 8-hour shift starting 07/15/23). Features: past incidents, the previous shift's ward context (crowding, wait, staffing, guards, satisfaction, patient and staff mix, weather, security), and calendar facts of the shift itself. Rolling-origin, 4 folds, 3 seeds.

![pr_auc](v2_pr_auc.png)

| model            |   pr_auc mean |   pr_auc std |   roc_auc mean |   roc_auc std |   recall@fpr10 mean |   recall@fpr10 std |   lift@10 mean |   lift@10 std |   within_ward_lift mean |   within_ward_lift std |   brier mean |   brier std |   prevalence mean |   prevalence std |
|:-----------------|--------------:|-------------:|---------------:|--------------:|--------------------:|-------------------:|---------------:|--------------:|------------------------:|-----------------------:|-------------:|------------:|------------------:|-----------------:|
| constant         |         0.164 |        0.020 |          0.500 |         0.000 |               0.000 |              0.000 |          0.870 |         0.198 |                   1.000 |                  0.000 |        0.137 |       0.014 |             0.164 |            0.020 |
| persistence      |         0.259 |        0.035 |          0.661 |         0.021 |               0.173 |              0.027 |          1.676 |         0.219 |                   1.116 |                  0.083 |        0.256 |       0.022 |             0.164 |            0.020 |
| ward_rate        |         0.291 |        0.041 |          0.690 |         0.016 |               0.264 |              0.029 |          2.362 |         0.278 |                   1.122 |                  0.073 |        0.127 |       0.011 |             0.164 |            0.020 |
| logistic         |         0.318 |        0.044 |          0.696 |         0.022 |               0.305 |              0.053 |          2.365 |         0.274 |                   1.410 |                  0.159 |        0.126 |       0.011 |             0.164 |            0.020 |
| gbm              |         0.308 |        0.041 |          0.687 |         0.022 |               0.297 |              0.040 |          2.316 |         0.201 |                   1.308 |                  0.136 |        0.127 |       0.011 |             0.164 |            0.020 |
| oracle (ceiling) |         0.369 |        0.047 |          0.727 |         0.022 |               0.349 |              0.042 |          2.662 |         0.287 |                   1.649 |                  0.198 |        0.122 |       0.011 |             0.164 |            0.020 |

Paired PR-AUC differences (same seed and fold):

| comparison              |   mean |   std |      n |   share_a_wins |
|:------------------------|-------:|------:|-------:|---------------:|
| persistence - constant  |  0.095 | 0.019 | 12.000 |          1.000 |
| ward_rate - persistence |  0.033 | 0.017 | 12.000 |          1.000 |
| logistic - ward_rate    |  0.026 | 0.021 | 12.000 |          0.917 |
| gbm - logistic          | -0.010 | 0.018 | 12.000 |          0.417 |
| oracle (ceiling) - gbm  |  0.061 | 0.027 | 12.000 |          1.000 |

Per ward, seed 0, all folds:

| model            | ward     |   prevalence |   pr_auc |   pr_auc / prevalence |
|:-----------------|:---------|-------------:|---------:|----------------------:|
| logistic         | ER       |        0.282 |    0.385 |                 1.367 |
| logistic         | Internal |        0.079 |    0.110 |                 1.387 |
| logistic         | Psych    |        0.133 |    0.171 |                 1.289 |
| gbm              | ER       |        0.282 |    0.365 |                 1.295 |
| gbm              | Internal |        0.079 |    0.085 |                 1.076 |
| gbm              | Psych    |        0.133 |    0.168 |                 1.263 |
| oracle (ceiling) | ER       |        0.282 |    0.453 |                 1.608 |
| oracle (ceiling) | Internal |        0.079 |    0.115 |                 1.451 |
| oracle (ceiling) | Psych    |        0.133 |    0.196 |                 1.477 |

Alert budget, seed 0, last fold:

| model            |   alert_rate |   precision |   recall |   lift |
|:-----------------|-------------:|------------:|---------:|-------:|
| gbm              |        0.050 |       0.361 |    0.101 |  2.025 |
| gbm              |        0.100 |       0.385 |    0.216 |  2.163 |
| gbm              |        0.200 |       0.331 |    0.372 |  1.856 |
| gbm              |        0.300 |       0.316 |    0.532 |  1.775 |
| oracle (ceiling) |        0.050 |       0.361 |    0.101 |  2.025 |
| oracle (ceiling) |        0.100 |       0.418 |    0.234 |  2.347 |
| oracle (ceiling) |        0.200 |       0.384 |    0.431 |  2.154 |
| oracle (ceiling) |        0.300 |       0.332 |    0.560 |  1.866 |

What the GBM leans on (permutation importance, PR-AUC drop, seed 0, last fold):

| feature                         |   pr_auc_drop |    sd |
|:--------------------------------|--------------:|------:|
| bin_of_day                      |         0.023 | 0.005 |
| vacation_lag1                   |         0.012 | 0.004 |
| share_waiting_mean3             |         0.011 | 0.004 |
| mean_escort_age_mean3           |         0.011 | 0.005 |
| temperature_c_lag1              |         0.005 | 0.002 |
| share_waiting_lag1              |         0.005 | 0.008 |
| security_threat_lag1            |         0.004 | 0.002 |
| wait_time_min_mean3             |         0.004 | 0.002 |
| mean_hours_since_admission_lag1 |         0.004 | 0.003 |
| mean_staff_seniority_mean3      |         0.003 | 0.001 |
| n_guards_mean3                  |         0.003 | 0.002 |
| share_escort_present_lag1       |         0.003 | 0.002 |

## Rule recovery from the records

Logistic regression on all patient-hours of seed 0 (every positive, 5% of the negatives), every rule variable in bins, escort variables only while an escort is present. `true_range` is how much the rule moves the log-odds across the bins, `learned_range` the same for the fitted model, `spearman` how well the shapes agree, `direction_ok` whether the bin the rule says is worst is above the bin it says is best.

| rule   | variable               | strength   |   true_range |   learned_range |   spearman | direction_ok   |
|:-------|:-----------------------|:-----------|-------------:|----------------:|-----------:|:---------------|
| R1     | crowding               | medium     |        0.327 |           0.306 |      0.725 | True           |
| R2     | wait_time_min          | medium     |        0.448 |           0.385 |      0.857 | True           |
| R3     | n_guards               | medium     |        0.500 |           0.712 |      0.754 | True           |
| R4     | staff_patient_ratio    | medium     |        0.500 |           0.346 |      1.000 | True           |
| R5     | ward_satisfaction      | medium     |        0.111 |           0.121 |     -0.100 | False          |
| R6     | consultations          | medium     |        0.500 |           0.652 |      0.964 | True           |
| R7     | age                    | weak       |        0.180 |           0.170 |      0.300 | True           |
| R8     | male                   | weak       |        0.200 |           0.235 |    nan     | True           |
| R9     | hours_since_admission  | medium     |        0.491 |           0.585 |      0.964 | True           |
| R10    | vas_pain               | medium     |        0.500 |           0.392 |      0.863 | True           |
| R11    | psych_hospitalizations | medium     |        0.500 |           0.328 |      0.800 | True           |
| R12    | past_violence          | medium     |        0.500 |           0.334 |    nan     | True           |
| R13    | diagnosis_severity     | medium     |        0.500 |           0.623 |      1.000 | True           |
| R14    | escort_age             | strong     |        0.809 |           0.282 |      0.829 | True           |
| R15    | escort_male            | strong     |        1.000 |           0.414 |    nan     | True           |
| R16    | seniority_years        | medium     |        0.488 |           0.424 |      1.000 | True           |
| R17    | role                   | medium     |        0.500 |           0.704 |      0.400 | True           |
| R18    | hours_into_shift       | medium     |        0.438 |           0.481 |      0.976 | True           |
| R19    | male                   | weak       |        0.200 |           0.205 |    nan     | True           |
| R20    | day_of_week            | medium     |        0.375 |           0.388 |      0.937 | True           |
| R21    | holiday_or_vacation    | medium     |        0.500 |           0.541 |    nan     | True           |
| R22    | security_threat        | medium     |        0.442 |           0.480 |      0.800 | True           |
| R23    | temperature_c          | weak       |        0.139 |           0.225 |      0.533 | True           |

![recovery](v2_rule_recovery.png)
