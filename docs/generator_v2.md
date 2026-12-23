# Generator v2: record-level data from Eran's rules

Code: `src/hif/sim/records.py`. Settings: `configs/generator.yaml` (amounts, distributions, ward sizes) and `configs/rules.yaml` (the 23 violence rules R1 to R23, their shape and strength, and the open questions Q1 to Q7). Every number is a placeholder until the hospital or the advisor gives a real one.

Sample of the output (one normal week, one holiday week, with plots and a worked example): **[generator_v2/sample_weeks.md](generator_v2/sample_weeks.md)**. Results of the models on three simulated years: **[results/v2_results.md](results/v2_results.md)**.

## What comes out

The same kinds of records a hospital would export, one CSV per table:

| table | one row per | main columns |
|---|---|---|
| `patient_admission` | admission | patient id, ward, time, age, gender, escort (age, gender), past psychiatric hospitalizations, past violence, diagnosis severity, pain (VAS), wait until a doctor, consultations |
| `patient_discharge` | discharge | patient id, ward, time, length of stay, satisfaction score |
| `shift_staffing` | ward and 8-hour shift (07-15, 15-23, 23-07) | head count per role, guards |
| `staff_shift_event` | staff member and shift | staff id, ward, shift start and end |
| `staff_roster` | staff member | role, seniority, gender |
| `ward_hour` | ward and hour | crowding, wait time, staff-to-patient ratio, guards, 30-day satisfaction, patient and staff mix |
| `external_hour` | hour | day of week, holiday, vacation, security situation, temperature |
| `violence` | incident | time, ward, actor (patient or escort), severity 1-3, location, patient id, staff id, the three rules that pushed most |

The simulator also keeps what no hospital would have: the probability of an incident in every hour (`truth`). The models never see it; it is used only to measure the best score any model could reach (the "oracle" ceiling).

## How one hospital is generated

1. **Calendar and outside world, hour by hour.** Day of week; real Israeli holidays from the Hebrew calendar (a holiday starts at 18:00 the evening before); school vacations (summer, Sukkot week, Hanukkah, Pesach week); a security situation that is calm most of the time with about 1.5 tense episodes a year of 30 days on average; temperature with a yearly and a daily cycle and occasional heat waves and cold spells.
2. **Staff.** Each ward has a roster (role, seniority, gender). For every 8-hour shift the head count per role and the number of guards are drawn, and that many people from the roster work it.
3. **Patients.** Arrivals per hour follow a daily curve fitted so that ER crowding matches the hourly chart in the document (lowest around 05:00, highest around 15:00); the wait follows crowding. Each patient gets the attributes in the admission table. The wait until a doctor is longer when the ward is crowded and has fewer doctors than usual for that shift.
4. **Patient-hours.** For every hour a patient spends in the ward, the generator knows the ward's situation that hour, the patient's and escort's attributes, the hours since admission, the consultations so far, and which staff member the patient dealt with that hour (drawn by role: mostly reception and nurses while waiting, mostly nurses and doctors once in care).
5. **The decision function.** Every rule adds `strength x effect(value)` to the log-odds of violence in that hour. Strength is weak 0.2, medium 0.5, strong 1.0; the effect is a curve between 0 and 1 in the shape the document gives (rising, falling, U or inverse-U). Rules about the escort count only while an escort is there. There are two channels, the patient and the escort:

   ```
   shared  = ward baseline + rules that apply to either
   patient = shared + patient rules
   escort  = shared + escort rules - 1.0          (only while an escort is present)
   P(incident in this hour) = 1 - (1 - sigmoid(patient)) * (1 - sigmoid(escort))
   ```

   A random draw below P makes an incident. The actor is drawn in proportion to the two channels, the location by where the patient is in the visit (waiting room and triage while waiting, treatment room and corridor in care), and the severity from the configured shares, moved toward severe when that hour's risk is high.
6. **Satisfaction.** At discharge each patient gives a satisfaction score that falls with the wait and with violence during the stay. The ward's 30-day average feeds rule R5, so the generator runs day by day.

The ward baselines are solved so that each ward has the expected number of incidents per day set in the config (now ER 1.0, Internal 0.25, Psych 0.4).

## Choices made where the document is unclear

Each one is a setting that is easy to change once Eran answers (`configs/rules.yaml`, questions Q1 to Q7).

| | document says | what the generator does |
|---|---|---|
| Q1 | escort gender: "strong" in English, "weak" in Hebrew | strong |
| Q2 | pain (VAS): labelled inverse-U, described as U | U, with low pain counted on the escort channel and high pain on the patient channel |
| Q3 | guards: inverse-U (few guards low risk, medium highest) | as written |
| Q4 | staff rules (role, seniority, gender, ratio) | role, seniority and gender are those of the staff member the patient dealt with that hour; ratio is the ward's |
| Q5 | location of incidents | placeholder places by stage of the visit |
| Q6 | patients under 16 | their own age is ignored and they always have an escort |
| Q7 | crowding by hour of day: a chart without units | the chart's shape is used in all wards; it shows in the ER, while wards with stays of days hardly change over the day |

Two more choices the document does not settle: the day-of-week rule (Sunday highest, falling through the week, weekend higher) is applied to violence and not to arrivals, and holidays do not change the number of arrivals.

## Commands

```bash
python scripts/make_sample_weeks.py     # normal + holiday week -> outputs/v2/sample_weeks/, docs/generator_v2/
python scripts/export_sample_xlsx.py    # both weeks in one Excel workbook -> outputs/v2/sample_weeks.xlsx
python scripts/run_v2.py --seeds 3      # 3 years x 3 hospitals, models, rule recovery -> docs/results/v2_results.md
```
