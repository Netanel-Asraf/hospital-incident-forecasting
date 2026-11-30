# Findings log

Every result here is on SIMULATED data with placeholder assumptions. It says
something about the pipeline and the methods, nothing yet about hospitals.

## 2026-11-30 - Phase 1/2: baseline ladder across 6 worlds

Setup: ward-day rows, predict "any incident today" at midnight, 4 years,
5 seeds x 4 rolling-origin folds (last 2 years). `scripts/run_worlds.py`.

1. **Ranking is identical in all 6 worlds:** logistic > GBM > persistence / ward rate > constant.
   GBM - logistic = -0.010 to -0.018 PR-AUC, inside the spread (std ~0.015). Call it a tie.
2. **Ward base rate alone gives PR-AUC ~0.47** (base world); prevalence ~0.29.
   Report within-ward lift (~1.6-1.8 for logistic), not overall PR-AUC.
3. **Planting an interaction (crowded AND understaffed) did not make GBM win.**
   Diagnostic (`interaction` world, 3 seeds): the interaction acts per hour; daily
   features hold yesterday's daily mean of crowding / shortage, which washes it out.
   Even giving the model the CURRENT bin's mean context (leaky, diagnostic only):
   daily bins GBM - logistic = -0.004 +- 0.018; 8h bins +0.013 +- 0.014.
   Lesson: whether non-linear models pay off depends on the bin and on
   within-bin features (e.g. hours crowded-and-short), not only on the model.
4. **Under-reporting can hide a real effect.** With 50% night recording vs 80% day,
   recorded night/day ratio is 0.93 although true night risk is exp(0.4) = 1.5x higher.
   Ask the hospital how and when incidents are recorded before trusting a night effect.
5. **Shuffled split optimism was small here (<= 0.017),** even in the drift world:
   lag/rolling features track level changes. Not evidence that shuffling is safe on real data.
6. **Contagion is what makes "yesterday" useful:** without it, persistence ~= ward rate
   (0.389 vs 0.394) and within-ward lift of persistence drops to 1.05.

Open: calibration after the drift-world policy change (PR-AUC only measures ranking).

## 2026-11-30 - Phase 3: sequence models across 6 worlds

Setup: as above plus MiniRocket (aeon, 2000 kernels, C chosen on the last 15% of
the training period) and an LSTM (32 units, early stopping on the last 15% of the
training period), both reading the last 28 days of incidents, crowding and
shortage. 3 seeds x 4 folds per world. Full tables: `docs/results/report.md`.

7. **LSTM ties logistic regression in every world** (paired PR-AUC gap -0.013 to
   +0.001, always inside the spread). It ranks 1st only in `interaction`, by +0.001.
8. **MiniRocket is below logistic everywhere** (-0.036 to -0.055 PR-AUC, larger than
   the spread in 4 of 6 worlds) and has the lowest within-ward lift of the learned
   models (~1.3 vs ~1.65). Random convolution features on sparse integer counts
   carry less than simple sums and lags.
9. **The ladder's story:** ward rate -> +0.10 PR-AUC for logistic on lags and
   lagged context -> nothing more from GBM, LSTM or MiniRocket. On this kind of
   data the signal is in a few coarse summaries. A sequence model has to be
   justified by real data showing structure the summaries miss.

## 2026-11-30 - Real-data path rehearsed on a fake export

`scripts/make_fake_real_data.py` makes a messy export from a HIDDEN world
(base rates x1.4, b_night 0.6, branching 0.55, half-life 20h).

10. **The loader caught every planted problem** (bad date, unmapped ward,
    non-violent row, duplicates) and reported it. It also dropped 2 genuine
    same-minute incidents as duplicates: ask the hospital for an incident id.
11. **Calibration:** rates and the night effect are matched directly. Contagion
    is NOT identifiable from the first 5 profile stats: weak-and-fast contagion
    fit as well as the truth. Adding lag-3 autocorrelation and "share of incidents
    within 24h of the previous one" fixed it: the grid search now picks the grid
    point nearest the hidden values (0.6 / 16h vs 0.55 / 20h).
12. **Base rate and contagion trade off:** only the observed mean is pinned down,
    so a calibrated "base rate" is not a fact about the hospital on its own.
