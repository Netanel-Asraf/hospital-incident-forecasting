# When the real data arrives

The whole pipeline already runs on real data. Only one file is new work:
`configs/real_data.yaml`. Nothing in `src/` should need to change.

## Before the data arrives (ask the hospital now)

1. **Which columns exist?** At minimum: incident time and ward. Ideally also an
   incident id, incident type, severity, and per-shift occupancy / staffing.
2. **How are incidents recorded?** Who records them, during or after the shift,
   and what counts as an incident. Under-reporting can hide a real effect
   (see `docs/findings.md`, finding 4).
3. **Shift times.** If shifts start at 07:00, set `TaskSpec(origin="07:00")`.
4. **Approvals.** Helsinki committee approval and anonymisation requirements.
   Ward-level prediction needs no patient identifiers at all - ask for none.
5. **Agree the decision criteria** in the `decision:` block of the config with
   the supervisor *before* seeing the data.

## The day it arrives

```bash
# 1. put the files in data/real/ (git-ignored; never commit patient data)
# 2. copy the template and fill in column names and the ward map
cp configs/real_data.yaml configs/real_data.local.yaml   # edit this one
# 3. run everything
python scripts/check_real_data.py configs/real_data.local.yaml
```

Rehearse first on the fake export (same steps, known answers):

```bash
python scripts/make_fake_real_data.py
python scripts/check_real_data.py configs/fake_real_data.yaml --out outputs/fake_real
```

## What `check_real_data.py` does

| Step | Code | Output | What to look at |
|---|---|---|---|
| 1. Load + clean | `hif/data/real.py` | load report | how many rows were dropped and why; unmapped wards; duplicates |
| 2. Decision point | criteria in config | GO / NO-GO | switch the main track to real data or keep synthetic |
| 3. Real vs simulator | `hif/eval/compare.py` | z-score table | which profile stats differ by more than the simulator's own wobble |
| 4. Calibrate | `hif/sim/calibrate.py` | `calibrated_world.yaml` | distance before/after; paste the world into `configs/assumptions.yaml` |
| 5. Models on real data | same harness as simulation | ladder table | does the ranking match the simulated worlds? |
| 6. Sim-to-real | `hif/eval/sim2real.py` | real / sim / sim+real | gap = how much the simulator misleads for the task |

## After the check

- **Update the assumptions register.** For every row in `configs/assumptions.yaml`,
  fill `source` with what the real data showed (or "not checkable: no column").
- **Add the calibrated world** to `worlds:` and rerun `scripts/run_worlds.py`.
  If conclusions hold in the calibrated world too, they are more trustworthy.
- **If GO:** the headline results come from step 5. Simulation becomes the
  sensitivity analysis.
- **If NO-GO:** the headline results stay on simulation; step 6 shows how far the
  simulator is from reality, which is itself a result.

## Known limits of the loader

- Context is joined at its own resolution. If the hospital gives per-shift
  occupancy and you bin by hour, hours without a row get dropped. Bin by shift
  or day in that case.
- Without `id_column`, deduplication removes identical rows and can merge two
  genuine incidents logged in the same minute.
- Only effects visible in the incident log (rates, night effect, contagion) are
  calibrated. Crowding / staffing effects need those columns.
