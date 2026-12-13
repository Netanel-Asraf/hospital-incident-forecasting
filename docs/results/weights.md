# Logistic regression weights

world 'base', seed 9, 4 years of data, generated 2026-12-13 18:17. Always the logistic model, whatever --model was.

- Training starts with every weight at 0 (the solver's starting point).
- Features are standardised first, so a weight is the change in log-odds of an incident
  when that feature rises by one standard deviation. Positive = more risk.
- The model is retrained 4 times on a growing window; this shows the first and last.
- Rows are sorted by the size of the first trained weight.

|                |   start (before training) |   after first training (data to 2026-01-02) |   end: after last training (data to 2027-07-02) |   change |
|:---------------|--------------------------:|--------------------------------------------:|------------------------------------------------:|---------:|
| (intercept)    |                         0 |                                      -1.065 |                                          -1.051 |    0.014 |
| crowding_lag1  |                         0 |                                       0.54  |                                           0.455 |   -0.084 |
| w_Surgery      |                         0 |                                      -0.476 |                                          -0.525 |   -0.049 |
| w_Psych        |                         0 |                                       0.395 |                                           0.417 |    0.023 |
| w_ER           |                         0 |                                       0.301 |                                           0.292 |   -0.009 |
| inc_lag1       |                         0 |                                       0.285 |                                           0.316 |    0.03  |
| crowding_mean3 |                         0 |                                      -0.227 |                                          -0.115 |    0.112 |
| w_Internal     |                         0 |                                      -0.22  |                                          -0.185 |    0.035 |
| inc_lag2       |                         0 |                                       0.14  |                                           0.054 |   -0.086 |
| shortage_mean3 |                         0 |                                      -0.127 |                                          -0.141 |   -0.014 |
| holiday        |                         0 |                                       0.115 |                                           0.106 |   -0.009 |
| bins_since_inc |                         0 |                                      -0.099 |                                          -0.065 |    0.033 |
| inc_lag7       |                         0 |                                      -0.076 |                                          -0.109 |   -0.033 |
| inc_lag3       |                         0 |                                      -0.075 |                                          -0.056 |    0.018 |
| shortage_lag1  |                         0 |                                       0.074 |                                           0.097 |    0.023 |
| inc_sum7       |                         0 |                                       0.073 |                                           0.068 |   -0.005 |
| hosp_inc_lag1  |                         0 |                                       0.058 |                                           0.025 |   -0.033 |
| dow            |                         0 |                                      -0.051 |                                          -0.051 |   -0     |
| inc_lag4       |                         0 |                                       0.039 |                                           0.023 |   -0.016 |
| month          |                         0 |                                      -0.019 |                                          -0.007 |    0.012 |
| inc_lag6       |                         0 |                                      -0.019 |                                           0.019 |    0.038 |
| inc_sum28      |                         0 |                                      -0.018 |                                          -0.036 |   -0.018 |
| heb_day        |                         0 |                                      -0.016 |                                          -0.027 |   -0.012 |
| heb_month      |                         0 |                                       0.008 |                                           0.005 |   -0.004 |
| inc_lag5       |                         0 |                                      -0.005 |                                           0.027 |    0.031 |
| bin_of_day     |                         0 |                                       0     |                                           0     |    0     |
