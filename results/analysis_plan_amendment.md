# Amendment to the analysis plan, 2026-12-20

Written before the test period was opened (RUN_TEST and RUN_FINAL were False).
`analysis_plan.md` is unchanged; this file only adds to it.

## Diagnosis

On validation (2015-2018) the oil features did not help. Full was worse than
base for the Lasso (QLIKE 0.3333 against 0.3287) and the random forest (0.3320
against 0.3169), and for the LSTM full_pca was only slightly better than base
(QLIKE 0.3184 against 0.3213, one-sided Diebold-Mariano p 0.34). One likely
reason: every feature is scaled and clipped on 2004-2014, and the inventory
glut of 2015-2017 pushed 69% of validation weeks of crude_deviation outside its
training range, so the clipping removes most of the signal. Twelve noisy
features may also be too many for about 550 training weeks.

## What we tried, on validation only

Lasso and random forest keep the settings chosen for their full set; nothing is
retuned. Each variant is compared with its own base (QLIKE, % against base,
one-sided Diebold-Mariano p with Newey-West errors, 12 lags). The table is
`tables/improvements_validation.csv`, written by `python main.py --stage 3`.

- a. All twelve oil features, each scored against its own previous 156 EIA
  weeks (past values only, at least 104 of them, no clipping), instead of the
  2004-2014 scaling.
- b. "core": base plus crude_deviation, cushing_change and crude_surprise,
  scored as in (a).
- c. A 4-week horizon: the target is the log of the mean variance over weeks
  t+1 to t+4, and a week is a training row only once its whole target has
  ended. Full and core are each compared with base at that horizon.
- d. An equal-weight average of the HAR, GARCH and best-base variance
  forecasts, compared with HAR.

The rolling scores are computed on the EIA history and aligned to the weekly
panel like the other oil features, so no row uses a week not yet published.
The window, the minimum count and the core list are in `src/config.py`.

## Decision rule, fixed before the table was seen

A variant is adopted only if it has a lower validation QLIKE than its own base
for both the Lasso and the random forest. Only (a) and (b) can be adopted, as a
new feature set: (c) would change the target, which the plan fixes, so a pass
there is reported as a lead only; (d) has one version, so it cannot meet a
two-family rule. An adopted set is tuned on validation with the existing grids,
added to the Diebold-Mariano pairs against base and to the simplicity order
between base and full_pca, and drawn in figure 5. If no variant meets the rule,
nothing is added.

## Verdict

No variant met the rule, so nothing was adopted: the feature sets, the
Diebold-Mariano pairs, the simplicity order and figure 5 are unchanged.

- a. Worse than base for both families: QLIKE +2.9% (Lasso) and +3.0% (random
  forest).
- b. Core was also worse than base: +0.5% (Lasso) and +1.3% (random forest),
  one-sided DM p 0.69 for both. We expected this variant to pass; it did not.
- c. At 4 weeks, full and core were worse than base for both families (Lasso
  +3.6% and +1.7%, random forest +22.2% and +4.8%).
- d. The average beat HAR by 2.8% (one-sided DM p 0.023), the only variant
  better than its benchmark. It has a single version, so under the rule it is
  reported, not adopted.

Two limits of this check: (a) and (b) keep the full set's settings (for the
Lasso a penalty of 0.1, three times base's), and they train from 2006 only,
because the rolling score of cushing_change needs 104 earlier weeks.

Everything above was fixed before the test period was opened.

21 December 2026: LSTM figures updated after TensorFlow moved from 2.21 to 2.22; the verdict is unchanged.
