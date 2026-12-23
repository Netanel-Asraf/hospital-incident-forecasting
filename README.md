# hospital-incident-forecasting

Forecasting violent incidents in hospitals from time-series data.
Ben-Gurion University of the Negev, Computer Science project.

Real data is not available yet. Everything is built against a fixed data
contract, so the synthetic generator today and the hospital export later are
interchangeable. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for how it
fits together and **[docs/real_data.md](docs/real_data.md)** for what to do when
the real data arrives.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core
pip install -e ".[dev,seq]"      # + MiniRocket and LSTM
pytest                           # ~75 tests, incl. leakage tests

python scripts/smoke.py                     # simulate -> aggregate -> profile
python scripts/run_baselines.py             # baseline ladder, one world
python scripts/run_worlds.py                # baseline ladder, all worlds (~1 min)
python scripts/run_worlds.py --full --seeds 3   # + MiniRocket, LSTM (slow)
python scripts/make_report.py               # tables + figures -> docs/results/
python scripts/run_timeline.py              # risk timeline with hits/misses -> docs/results/timeline.png
                                            # + weights.md, events.csv, one line in run_history.md
python scripts/render_register.py           # docs/assumptions.md for expert interviews
python scripts/render_rules.py              # docs/rules.md: violence rules + open questions
python scripts/make_sample_weeks.py         # generator v2: normal + holiday week -> docs/generator_v2/
python scripts/export_sample_xlsx.py        # both weeks in one Excel workbook (needs openpyxl)
python scripts/run_v2.py --seeds 3          # generator v2: 3 years, models, rule recovery -> docs/results/v2_results.md

# real-data path, rehearsed on a fake export
python scripts/make_fake_real_data.py
python scripts/check_real_data.py configs/fake_real_data.yaml --out outputs/fake_real
```

## Layout

```
configs/assumptions.yaml    assumptions register + named simulated worlds
configs/rules.yaml          violence rules for the record-level generator (v2)
configs/generator.yaml      settings of the record-level generator (v2)
configs/real_data.yaml      template: map the hospital's export to the schema
configs/fake_real_data.yaml same, for the fake rehearsal export
src/hif/schema.py           data contract + validation
src/hif/sim/                simulators (v1 ward-level, v2 record-level records.py), register loader, calibration
src/hif/data/               aggregation, real-data loader
src/hif/features.py         supervised table (row t = prediction at start of bin t)
src/hif/models/             baselines (constant ... GBM), sequence models (MiniRocket, LSTM)
src/hif/eval/               splits, metrics, harness, profile, real-vs-sim, sim-to-real
scripts/                    experiments and reports
docs/                       architecture, real-data guide, findings log, assumptions
tests/                      pytest suite
```

## Plan and status

| Phase | Status | Output |
|---|---|---|
| 0. Skeleton | done | schema, simulator v0, aggregation, profile |
| 1. Evaluation harness + baselines | done | rolling-origin, rare-event metrics, baseline ladder |
| 2. Generator v1 | done | register, 6 worlds, recover-planted-truth tests |
| 3. Model ladder | done | MiniRocket, LSTM in the same harness |
| Real-data path | ready, waiting for data | loader, decision point, comparison, calibration, sim-to-real |
| 4. Report | pipeline done | `scripts/make_report.py`; findings in `docs/findings.md` |
| 5. Generator v2 (rules of 14.12.2026) | first version | record-level data, sample weeks, 3-year results; see `docs/generator_v2.md` |

All simulator parameters are placeholders until replaced by expert input or real data.

## Development notes

- On Windows, set `PYTHONUTF8=1` before running scripts that read the Hebrew
  config files (`check_real_data.py`), or they fail with a UnicodeDecodeError.
- The two phase-3 tests need `pip install -e ".[seq]"`.
- `docs/results/run_history.md` holds one short line per experiment run, newest last.
  `scripts/run_timeline.py` adds its own line. After any other experiment script
  (`run_baselines.py`, `run_worlds.py`, `check_real_data.py`, `make_report.py`, ...),
  add one line in the same format and never edit earlier lines:

  `- YYYY-MM-DD HH:MM | <script> | <world/data, seeds, models> | <headline result>`

## Authors

Netanel Asraf, Yeeli Meliar, Dvir Dayan
