# CLAUDE.md

Forecasting violent incidents in hospital wards (BGU CS project). All data is
simulated until the hospital's export arrives; see README.md and docs/ARCHITECTURE.md.

## Running

- Use the project venv: `.venv/Scripts/python` (Windows) or `.venv/bin/python`.
- On Windows set `PYTHONUTF8=1` before running scripts that read the Hebrew
  config files (`check_real_data.py`), or they fail with a UnicodeDecodeError.
- Tests: `python -m pytest -q`. The two phase-3 tests need `pip install -e ".[seq]"`.

## Run history: update after every run

`docs/results/run_history.md` holds one short line per experiment run, newest last.

- `scripts/run_timeline.py` appends its own line and redraws `docs/results/timeline.png`.
  Do not add a second line for it.
- After running any other experiment script (`run_baselines.py`, `run_worlds.py`,
  `check_real_data.py`, `make_report.py`, ...), append one line yourself in the same format:

  `- YYYY-MM-DD HH:MM | <script> | <world/data, seeds, models> | <headline result>`

  Keep it to one line: the setting and the one or two numbers that matter
  (e.g. best model and its PR-AUC). Never edit or delete earlier lines.
