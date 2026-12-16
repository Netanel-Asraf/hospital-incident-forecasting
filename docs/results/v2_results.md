# Results: generator v2 (Eran's rules, 14.12.2026)

`python scripts/run_v2.py --start 2023-01-01 --end 2026-01-01 --seeds 3`. Every number in the generator is a placeholder, so these results say what the rules make learnable, not anything about a real hospital.

## Data

3 simulated hospitals (seeds), each 2023-01-01 to 2026-01-01, wards ER, Internal, Psych. Seed 0: 3,400,517 patient-hours, 179,855 admissions, 1,838 incidents.

Incidents per year and ward:

|   time | ward     |   seed0 |   seed1 |   seed2 |
|-------:|:---------|--------:|--------:|--------:|
|   2023 | ER       |     388 |     400 |     358 |
|   2023 | Internal |      88 |      91 |      82 |
|   2023 | Psych    |     154 |     149 |     137 |
|   2024 | ER       |     372 |     380 |     393 |
|   2024 | Internal |      92 |      81 |      85 |
|   2024 | Psych    |     133 |     110 |     140 |
|   2025 | ER       |     362 |     342 |     351 |
|   2025 | Internal |      75 |      87 |      87 |
|   2025 | Psych    |     174 |     146 |     136 |

## Forecasting: incident in this ward during the next shift?

Task: `TaskSpec(freq='8h', origin='07:00', horizon=1, gap=0, n_lags=6, windows=(3, 21), context_window=3, seq_len=0)`. Rows = (ward, 8-hour shift starting 07/15/23). Features: past incidents, the previous shift's ward context (crowding, wait, staffing, guards, satisfaction, patient and staff mix, weather, security), and calendar facts of the shift itself. Rolling-origin, 4 folds, 3 seeds.

![pr_auc](v2_pr_auc.png)

| model            |   pr_auc mean |   pr_auc std |   roc_auc mean |   roc_auc std |   recall@fpr10 mean |   recall@fpr10 std |   lift@10 mean |   lift@10 std |   within_ward_lift mean |   within_ward_lift std |   brier mean |   brier std |   prevalence mean |   prevalence std |
|:-----------------|--------------:|-------------:|---------------:|--------------:|--------------------:|-------------------:|---------------:|--------------:|------------------------:|-----------------------:|-------------:|------------:|------------------:|-----------------:|
| constant         |         0.155 |        0.014 |          0.500 |         0.000 |               0.000 |              0.000 |          0.979 |         0.143 |                   1.000 |                  0.000 |        0.131 |       0.009 |             0.155 |            0.014 |
| persistence      |         0.250 |        0.029 |          0.661 |         0.020 |               0.168 |              0.042 |          1.617 |         0.351 |                   1.141 |                  0.051 |        0.245 |       0.018 |             0.155 |            0.014 |
| ward_rate        |         0.281 |        0.029 |          0.685 |         0.019 |               0.285 |              0.024 |          2.545 |         0.177 |                   1.136 |                  0.050 |        0.122 |       0.008 |             0.155 |            0.014 |
| logistic         |         0.311 |        0.040 |          0.696 |         0.023 |               0.307 |              0.032 |          2.430 |         0.297 |                   1.522 |                  0.210 |        0.122 |       0.009 |             0.155 |            0.014 |
| gbm              |         0.299 |        0.033 |          0.685 |         0.020 |               0.298 |              0.038 |          2.426 |         0.294 |                   1.345 |                  0.121 |        0.123 |       0.009 |             0.155 |            0.014 |
| oracle (ceiling) |         0.365 |        0.042 |          0.728 |         0.023 |               0.368 |              0.037 |          2.872 |         0.295 |                   1.774 |                  0.131 |        0.117 |       0.008 |             0.155 |            0.014 |

Paired PR-AUC differences (same seed and fold):

| comparison              |   mean |   std |      n |   share_a_wins |
|:------------------------|-------:|------:|-------:|---------------:|
| persistence - constant  |  0.095 | 0.022 | 12.000 |          1.000 |
| ward_rate - persistence |  0.031 | 0.017 | 12.000 |          1.000 |
| logistic - ward_rate    |  0.029 | 0.028 | 12.000 |          0.750 |
| gbm - logistic          | -0.012 | 0.025 | 12.000 |          0.250 |
| oracle (ceiling) - gbm  |  0.067 | 0.022 | 12.000 |          1.000 |

Per ward, seed 0, all folds:

| model            | ward     |   prevalence |   pr_auc |   pr_auc / prevalence |
|:-----------------|:---------|-------------:|---------:|----------------------:|
| logistic         | ER       |        0.280 |    0.369 |                 1.319 |
| logistic         | Internal |        0.069 |    0.091 |                 1.309 |
| logistic         | Psych    |        0.133 |    0.188 |                 1.415 |
| gbm              | ER       |        0.280 |    0.385 |                 1.374 |
| gbm              | Internal |        0.069 |    0.085 |                 1.231 |
| gbm              | Psych    |        0.133 |    0.190 |                 1.433 |
| oracle (ceiling) | ER       |        0.280 |    0.457 |                 1.632 |
| oracle (ceiling) | Internal |        0.069 |    0.114 |                 1.647 |
| oracle (ceiling) | Psych    |        0.133 |    0.256 |                 1.928 |

Alert budget, seed 0, last fold:

| model            |   alert_rate |   precision |   recall |   lift |
|:-----------------|-------------:|------------:|---------:|-------:|
| gbm              |        0.050 |       0.377 |    0.112 |  2.251 |
| gbm              |        0.100 |       0.393 |    0.234 |  2.349 |
| gbm              |        0.200 |       0.339 |    0.405 |  2.023 |
| gbm              |        0.300 |       0.278 |    0.498 |  1.659 |
| oracle (ceiling) |        0.050 |       0.508 |    0.151 |  3.034 |
| oracle (ceiling) |        0.100 |       0.451 |    0.268 |  2.692 |
| oracle (ceiling) |        0.200 |       0.400 |    0.478 |  2.388 |
| oracle (ceiling) |        0.300 |       0.332 |    0.595 |  1.985 |

What the GBM leans on (permutation importance, PR-AUC drop, seed 0, last fold):

| feature                          |   pr_auc_drop |    sd |
|:---------------------------------|--------------:|------:|
| staff_patient_ratio_lag1         |         0.033 | 0.009 |
| vacation_lag1                    |         0.021 | 0.002 |
| mean_hours_since_admission_lag1  |         0.015 | 0.008 |
| n_staff_lag1                     |         0.012 | 0.003 |
| share_waiting_mean3              |         0.009 | 0.004 |
| share_escort_present_lag1        |         0.006 | 0.004 |
| temperature_c_lag1               |         0.005 | 0.001 |
| mean_hours_since_admission_mean3 |         0.005 | 0.005 |
| share_male_staff_mean3           |         0.005 | 0.004 |
| mean_vas_pain_lag1               |         0.005 | 0.001 |
| share_waiting_lag1               |         0.005 | 0.005 |
| wait_time_min_mean3              |         0.003 | 0.002 |

## Rule recovery from the records

Logistic regression on all patient-hours of seed 0 (every positive, 5% of the negatives), every rule variable in bins, escort variables only while an escort is present. `true_range` is how much the rule moves the log-odds across the bins, `learned_range` the same for the fitted model, `spearman` how well the shapes agree, `direction_ok` whether the bin the rule says is worst is above the bin it says is best.

| rule   | variable               | strength   |   true_range |   learned_range |   spearman | direction_ok   |
|:-------|:-----------------------|:-----------|-------------:|----------------:|-----------:|:---------------|
| R1     | crowding               | medium     |        0.331 |           0.406 |      0.928 | True           |
| R2     | wait_time_min          | medium     |        0.450 |           0.655 |      0.964 | True           |
| R3     | n_guards               | medium     |        0.500 |           0.511 |      0.928 | True           |
| R4     | staff_patient_ratio    | medium     |        0.500 |           0.665 |      0.829 | True           |
| R5     | ward_satisfaction      | medium     |        0.120 |           0.185 |     -0.700 | False          |
| R6     | consultations          | medium     |        0.500 |           0.436 |      0.889 | True           |
| R7     | age                    | weak       |        0.180 |           0.117 |      0.300 | True           |
| R8     | male                   | weak       |        0.200 |           0.141 |    nan     | True           |
| R9     | hours_since_admission  | medium     |        0.491 |           0.637 |      0.857 | True           |
| R10    | vas_pain               | medium     |        0.500 |           0.368 |      0.779 | True           |
| R11    | psych_hospitalizations | medium     |        0.500 |           0.302 |      1.000 | True           |
| R12    | past_violence          | medium     |        0.500 |           0.441 |    nan     | True           |
| R13    | diagnosis_severity     | medium     |        0.500 |           0.420 |      0.900 | True           |
| R14    | escort_age             | strong     |        0.806 |           0.548 |      0.657 | True           |
| R15    | escort_male            | strong     |        1.000 |           0.411 |    nan     | True           |
| R16    | seniority_years        | medium     |        0.488 |           0.408 |      0.943 | True           |
| R17    | role                   | medium     |        0.500 |           0.225 |      0.900 | True           |
| R18    | hours_into_shift       | medium     |        0.437 |           0.526 |      0.952 | True           |
| R19    | male                   | weak       |        0.200 |           0.097 |    nan     | True           |
| R20    | day_of_week            | medium     |        0.375 |           0.406 |      0.685 | True           |
| R21    | holiday_or_vacation    | medium     |        0.500 |           0.540 |    nan     | True           |
| R22    | security_threat        | medium     |        0.440 |           0.413 |      1.000 | True           |
| R23    | temperature_c          | weak       |        0.139 |           0.134 |      0.051 | False          |

![recovery](v2_rule_recovery.png)
