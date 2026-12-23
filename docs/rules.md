# Violence rules (generator v2)

Generated from `configs/rules.yaml`. Edit the YAML, then run `python scripts/render_rules.py`.

Shapes and directions come from the meeting with Eran Treister on 2026-12-14. All numbers are placeholders.

| id | variable | level | actor | shape | strength | curve | note |
|---|---|---|---|---|---|---|---|
| R1 | crowding | department | either | linear | medium | [[0.0, 0.0], [1.0, 1.0]] | More crowding, more violence |
| R2 | wait_time_min | department | either | linear | medium | [[0, 0.0], [240, 1.0]] | Longer wait until the patient sees a doctor, more violence |
| R3 | n_guards | department | either | inverse_U | medium | [[0, 0.0], [2, 1.0], [5, 0.0]] | Few guards low risk, a medium number highest, many guards deter |
| R4 | staff_patient_ratio | department | either | linear | medium | [[0.1, 1.0], [0.5, 0.0]] | Fewer staff per patient, more violence |
| R5 | ward_satisfaction | department | either | linear | medium | [[1, 1.0], [5, 0.0]] | Average satisfaction survey in the ward; higher satisfaction, less violence |
| R6 | consultations | patient | either | U | medium | [[0, 1.0], [2, 0.0], [5, 0.5]] | No specialist consultation is worst, a few is best, many is in between |
| R7 | age | patient | patient | linear | weak | [[16, 1.0], [80, 0.0]] | Younger patients (16 and up) are a little more violent; under 16 age is ignored |
| R8 | male | patient | patient | binary | weak | [[0, 0.0], [1, 1.0]] | Male patients are a little more violent |
| R9 | hours_since_admission | patient | either | linear | medium | [[0, 1.0], [72, 0.0]] | The longer the stay, the lower the risk (patient knows the staff) |
| R10 | vas_pain | patient | either | U | medium | [[0, 1.0], [5, 0.0], [10, 1.0]] | No pain, less patience (patient); severe pain, the escort may become violent; medium pain lowest |
| R11 | psych_hospitalizations | patient | patient | linear | medium | [[0, 0.0], [3, 1.0]] | Past psychiatric hospitalizations raise risk |
| R12 | past_violence | patient | patient | binary | medium | [[0, 0.0], [1, 1.0]] | Past violence raises risk |
| R13 | diagnosis_severity | patient | either | linear | medium | [[1, 0.0], [5, 1.0]] | Complexity score of the patient's condition; more severe, more violence |
| R14 | escort_age | escort | escort | linear | strong | [[16, 1.0], [80, 0.0]] | Younger escorts (16 and up) are much more violent |
| R15 | escort_male | escort | escort | binary | strong | [[0, 0.0], [1, 1.0]] | Male escorts are more violent (strength unclear, see Q1) |
| R16 | seniority_years | staff | either | linear | medium | [[0, 1.0], [20, 0.0]] | More experienced staff handle violence better and are attacked less |
| R17 | role | staff | either | categorical | medium | {'reception': 1.0, 'technical': 0.75, 'nursing': 0.5, 'resident': 0.25, 'specialist': 0.0} | The lower the rank, the more violence |
| R18 | hours_into_shift | staff | either | linear | medium | [[0, 0.0], [8, 1.0]] | Later in the shift, the staff member is tired, more violence |
| R19 | male | staff | either | binary | weak | [[0, 0.0], [1, 1.0]] | Male staff are involved in more incidents |
| R20 | day_of_week | calendar | either | categorical | medium | {'sun': 1.0, 'mon': 0.7, 'tue': 0.5, 'wed': 0.35, 'thu': 0.25, 'fri': 0.6, 'sat': 0.6} | Sunday is the peak (after the weekend), then it falls during the week; weekends are higher |
| R21 | holiday_or_vacation | calendar | either | binary | medium | [[0, 0.0], [1, 1.0]] | Holidays, festivals and school vacations raise risk |
| R22 | security_threat | external | either | linear | medium | [[0, 1.0], [1, 0.0]] | A hard security situation lowers violence (solidarity); 0 = calm, 1 = severe |
| R23 | temperature_c | external | either | U | weak | [[0, 1.0], [10, 0.0], [30, 0.0], [42, 1.0]] | Very cold or very hot weather raises violence |

## Open questions

- **Q1** (R15): Escort gender: the English says a strong relationship, the Hebrew note says weak. Which one?
- **Q2** (R10): Pain (VAS): labelled inverse-U, but the description (no pain and severe pain both raise violence) is a U. We used U. Correct?
- **Q3** (R3): Guards: few guards gives low risk and a medium number gives the highest. Is that the intended direction?
- **Q4** (R17): Role and the other staff rules: whose role, the staff member involved in the incident or the shift's mix?
- **Q5** (outcome): Location: which places in a ward should the data use?
- **Q6** (R7): Patients under 16: ignore only their age, or are their escorts the main actors?
- **Q7** (R1): Crowding chart: what are its units (31 to 64), and does it describe the ER only? Wards with stays of days hardly change over the day.
