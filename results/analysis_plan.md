# Analysis plan

Written before any test or final result exists, and not changed afterwards.

## Main question

For each model family -- Lasso (Lecture 4), random forest (Lecture 6) and LSTM
(Lectures 7-8) -- does the `full` feature set beat `base`, and does `full_pca` beat
`base`, measured by **test QLIKE** on the variance scale? `base` is past volatility plus
the futures-expiry flag; `full` adds the twelve oil-market features; `full_pca` adds their
principal components instead. The expiry flag is in all three sets, so the comparison
isolates the EIA data.

One-sided Diebold-Mariano p-values are reported for each comparison, using QLIKE loss
differences with a Newey-West variance.

## Secondary questions

- The best model against the two benchmarks, HAR (Corsi, 2009) and GARCH(1,1)
  (Bollerslev, 1986).
- Results by volatility regime, using the stage 3 regime label at week t.
- Whether the hybrid models, which add the GARCH forecast as a feature, beat both parents.
- The in-sample HAR-X regression as an economic test of the scarcity hypothesis: the
  coefficients on the three deviation features should be negative, because inventories
  below normal mean less of a buffer and so more volatility.

## Model selection

In the **test period only**, the forecasting model with the lowest test QLIKE is selected,
across any family, feature set or hybrid. If two are within 1% of each other, the simpler
one wins. The choice is saved to `results/tables/selected_model.csv`.

The **final hold-out** is then used once, to confirm the selected model and the main
comparisons. Nothing is changed after seeing it.

## Robustness checks

1. Without the negative-price episode: drop the row whose target week is flagged, and
   separately drop all 2020 weeks.
2. EIA data one week later than reality (`extra_lag_weeks=1`).
3. Against the French-Schwert-Stambaugh proxy `rv_fss` instead of `rv_adj`.
4. Brent instead of WTI. The US fundamentals should help WTI more than Brent.
5. A longer sample starting in 2000 without Cushing stocks.

## Rules

- Each period is evaluated **once**, with the choices frozen beforehand. Hyperparameters
  are chosen on validation alone; the test period compares models; the final hold-out
  confirms.
- Negative results are reported as they are. If the EIA features do not help, that is the
  answer.
- Many comparisons are made across families, feature sets, regimes and robustness checks,
  so a single p-value just below 5% is weak evidence on its own. The pattern across
  comparisons matters more than any one of them.
