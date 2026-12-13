# Logistic regression weights

world 'base', seed 0, 4 years of data, generated 2026-12-13 17:50. Always the logistic model, whatever --model was.

- Training starts with every weight at 0 (the solver's starting point).
- Features are standardised first, so a weight is the change in log-odds of an incident
  when that feature rises by one standard deviation. Positive = more risk.
- The model is retrained 4 times on a growing window; this shows the first and last.
- Rows are sorted by the size of the first trained weight.

|                |   start (before training) |   after first training (data to 2026-01-14) |   end: after last training (data to 2027-07-05) |   change |
|:---------------|--------------------------:|--------------------------------------------:|------------------------------------------------:|---------:|
| (intercept)    |                         0 |                                      -1.045 |                                          -1.08  |   -0.035 |
| w_Surgery      |                         0 |                                      -0.435 |                                          -0.399 |    0.036 |
| w_Psych        |                         0 |                                       0.387 |                                           0.387 |   -0     |
| crowding_lag1  |                         0 |                                       0.348 |                                           0.332 |   -0.016 |
| w_ER           |                         0 |                                       0.261 |                                           0.259 |   -0.003 |
| inc_lag1       |                         0 |                                       0.233 |                                           0.263 |    0.03  |
| w_Internal     |                         0 |                                      -0.214 |                                          -0.246 |   -0.033 |
| bins_since_inc |                         0 |                                      -0.156 |                                          -0.164 |   -0.009 |
| inc_lag3       |                         0 |                                       0.081 |                                           0.046 |   -0.035 |
| holiday        |                         0 |                                       0.077 |                                           0.094 |    0.018 |
| inc_sum28      |                         0 |                                       0.062 |                                           0.038 |   -0.023 |
| inc_lag6       |                         0 |                                      -0.059 |                                           0.004 |    0.064 |
| inc_lag7       |                         0 |                                      -0.05  |                                          -0.035 |    0.016 |
| inc_lag4       |                         0 |                                      -0.042 |                                          -0.052 |   -0.009 |
| shortage_lag1  |                         0 |                                       0.034 |                                           0.073 |    0.039 |
| inc_sum7       |                         0 |                                       0.032 |                                           0.043 |    0.011 |
| crowding_mean3 |                         0 |                                      -0.023 |                                          -0.044 |   -0.021 |
| inc_lag2       |                         0 |                                      -0.019 |                                          -0.001 |    0.017 |
| hosp_inc_lag1  |                         0 |                                      -0.017 |                                          -0.019 |   -0.002 |
| inc_lag5       |                         0 |                                      -0.017 |                                          -0.056 |   -0.04  |
| dow            |                         0 |                                       0.011 |                                           0.009 |   -0.002 |
| shortage_mean3 |                         0 |                                      -0.007 |                                          -0.008 |   -0     |
| bin_of_day     |                         0 |                                       0     |                                           0     |    0     |
