# Assumptions register

Generated from `configs/assumptions.yaml`. Edit the YAML, then run `python scripts/render_register.py`.

| id | param | value | range | assumption | source | check |
|---|---|---|---|---|---|---|
| A1 | base_rate_per_shift | {'ER': 0.1, 'Psych': 0.14, 'Internal': 0.03, 'Surgery': 0.015} | x0.5 to x2 per ward | Recorded violent incidents per 8h shift, per ward | placeholder (learning book) | profile() mean_per_shift per ward |
| A2 | b_crowd | 0.5 | [0.2, 1.0] | +1 SD crowding multiplies risk by exp(b) | placeholder | needs occupancy / waiting-room data per shift |
| A3 | b_night | 0.4 | [0.2, 0.6] | Night shift (00-08) is riskier | placeholder (learning book) | profile() shift0_vs_shift1 |
| A4 | b_short | 1.2 | [0.5, 2.0] | Understaffing raises risk (shortage 0..0.5) | placeholder (learning book) | needs staffing data per shift |
| A5 | b_holiday | 0.3 | [0.0, 0.6] | Holidays are riskier | placeholder | rate on holiday vs non-holiday days |
| A6 | ['b_combo', 'combo_crowd_thr', 'combo_short_thr'] | [0.0, 0.75, 0.15] | b_combo 0 to 2 | Crowded AND understaffed is worse than the sum of the two | placeholder (expert story "ER overflowing and one guard on nights") | rate in crowded-and-short shifts vs main-effects prediction |
| A7 | ['branching', 'half_life_h'] | [0.375, 11.0] | branching 0 to 0.7, half_life 4 to 48 h | One incident raises near-term risk (contagion) | placeholder (learning book) | profile() acf_lag1_shift, dispersion_day |
| A8 | ['trend_per_year', 'regime_date', 'regime_shift'] | [0.0, None, 0.0] | trend -0.2 to 0.2 / year; regime shift -0.7 to 0.3 | Risk is stationary (no trend, no policy change) | placeholder | yearly rates; ask hospital about policy / staffing changes and dates |
| A9 | ['report_prob', 'report_prob_night'] | [1.0, None] | 0.5 to 1.0 | Every incident is recorded | placeholder | ask who records incidents and when; compare to security logs if any |
| A10 | ['crowd_persistence_h', 'crowd_evening_peak'] | [0.972, 0.6] |  | Crowding is sticky (~0.8 per shift) and peaks in the evening | placeholder | needs occupancy data |
| A11 | ['weekend_days', 'holiday_groups'] | [[4, 5], ['jewish', 'israeli', 'muslim']] |  | Weekend is Fri-Sat; real Israeli holidays (Jewish + national from the Hebrew calendar, Muslim from the Hijri calendar) carry the b_holiday effect | hif.calendars (pyluach + hijridate, Umm al-Qura; Muslim dates may differ by 1 day from local sighting) | rate on each group's holidays vs other days, once real data exists |
