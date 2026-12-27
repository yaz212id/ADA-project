# Oil-market fundamentals and crude oil volatility

ADA 2026 semester project · HEC Lausanne · **Yazid Abaroudi**

**Question.** Do the weekly EIA data on the US oil market (stocks, flows, production)
forecast next week's WTI volatility better than past volatility alone, and do better
forecasts help a trading strategy? The theory of storage suggests they should: low
inventories leave less buffer against shocks, so prices move more.

**What the code does.** It builds next week's WTI realised variance from daily prices and
forecasts it every week with two benchmarks (HAR and GARCH(1,1)) and three machine-learning
families (Lasso, random forest, LSTM), each with and without twelve oil-market features.
Forecasts are made walk-forward with a yearly refit and scored with QLIKE, Diebold-Mariano
tests and Mincer-Zarnowitz regressions over a validation (2015-2018), a test (2019-2024)
and a final hold-out period (2025-2026). A backtest then trades on the forecasts.

## Layout

```
ADA-project/
├── README.md                this file
├── Video-youtube-link.md    the link to the video presentation
├── requirements.txt         the packages, pinned to the exact versions used
├── main.py                  runs the five steps; --step N runs one, --from N the rest
├── src/
│   ├── __init__.py          marks src/ as a package
│   ├── config.py            every path, date, threshold, grid, seed and setting
│   ├── data_loader.py       download the EIA data, clean the prices, weekly panel and target
│   ├── features.py          oil-market features, release lag, scaling and clipping, PCA, regimes
│   ├── models.py            walk-forward, HAR, GARCH, HAR-X, Lasso, random forest, hybrids, LSTM, tuning
│   └── evaluation.py        losses, DM and MZ tests, regimes, robustness, backtest, figures, tables
├── notebooks/
│   └── report.ipynb         presents the results: reads results/ and fits no model
├── data/
│   ├── raw/                 the EIA files and manifest.csv (prices not committed)
│   └── processed/           panel, features and forecasts (regenerated, not committed)
├── results/
│   ├── analysis_plan.md             the plan, written before any test result
│   ├── analysis_plan_amendment.md   the validation-only additions of 2026-12-20
│   ├── tables/              the 8 result tables (CSV)
│   │   └── supporting/      the 6 tables behind them: sample, tuning, drift, regimes
│   └── figures/             the 6 figures (PNG, 300 dpi)
└── paper/
    ├── paper.pdf            the paper
    ├── main.tex             its LaTeX source, with references.bib
    └── tables/              the 5 LaTeX tables of the paper
```

## How to run the code

Every table and figure in `results/` was produced by this code and is already in the
repository, so they can be checked without running anything. To reproduce them:

**What you need:** Python 3.13, about 2 GB of disk for the packages (TensorFlow is the
largest), an internet connection for the installation and step 1, and a free EIA API key.
A laptop is enough; no GPU is needed.

### 1. Install

Get the code:

```
git clone https://github.com/yaz212id/ADA-project.git
cd ADA-project
```

Create the virtual environment `.venv` with Python 3.13 and activate it. On macOS and Linux:

```
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows:

```
py -3.13 -m venv .venv
.venv\Scripts\activate
```

Install the pinned packages (about 3 minutes):

```
pip install -r requirements.txt
```

Get a free EIA key at <https://www.eia.gov/opendata/register.php> (it arrives by email) and
create a file named `.env` in the repository root with this single line:

```
EIA_API_KEY=your_key_here
```

Setting the environment variable `EIA_API_KEY` works too. Only step 1 uses the key; `.env`
is in `.gitignore`, so the key is never committed, and no output prints it.

### 2. Run the project

With the environment active:

```
python main.py
```

It does the five steps and ends by printing the results: each model's QLIKE against HAR with
its Diebold-Mariano test, the oil data against each family's own base, the HAR-X
coefficients, the improvement checks, and a sentence answering the research question. Each
step prints what it did and how long it took, and stops with an error if one of its checks
fails.

```
python main.py --fast
```

does the same but reuses the settings already chosen on validation
(`results/tables/supporting/tuning_validation.csv`) instead of searching the grids again, so
step 3 is faster (times below); the forecasts and every result are identical.
`python main.py --from 2` skips the download.

### 3. Open the report

The report is a separate step: it only reads `results/` and fits no model. With the
environment active (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows):

```
jupyter notebook notebooks/report.ipynb
```

and run it from top to bottom. Its first cell moves to the repository root, so it finds
`results/` and `src/` from wherever it is opened.

## Commands and running time

| Command | What it does | Time |
|---|---|---|
| `python main.py` | every step in order, then the results | 42.5 min (2552 s) * |
| `python main.py --fast` | every step, reusing the settings chosen on validation | 18.5 min (1108 s) |
| `python main.py --step 1` | download the EIA data and write the manifest | 21 s |
| `python main.py --step 2` | weekly panel, target and features, with their checks | 5 s |
| `python main.py --step 3` | walk-forward forecasts of every model, tuned on validation only | 41.1 min (2468 s); 17.2 min (1033 s) with `--fast` |
| `python main.py --step 4` | losses, tests, regimes and improvement checks from the saved forecasts, the selected model, the robustness checks and the backtest | 46 s |
| `python main.py --step 5` | the figures and the LaTeX tables, and a check that every output file is there | 3 s |
| `python main.py --from 2` | from step 2 to the end, without downloading again | 42.2 min (2532 s); 19.1 min (1143 s) with `--fast` |
| `python -m src.evaluation` | self-test of the losses and tests on simulated data | 4 s |
| `jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb` | run the report | 12 s |

Times measured on 23 December 2026 on an Apple M1 laptop with 8 GB of memory, with all three
periods open. The one marked * is a sum: the full run from step 2, plus the time of step 1.

Step 4 works from the forecasts step 3 saved and refits none of the main models, so the
evaluation can be rerun alone in under a minute. The test and final periods are used only
when `RUN_TEST` and `RUN_FINAL` are `True` in `src/config.py`, as they are now.
`python -m src.evaluation` runs the self-test of the losses and tests.

## If something goes wrong

- **Wrong Python version.** The pinned packages need Python 3.13 (`python --version` inside the
  environment shows it). Install it from <https://www.python.org/downloads/>, delete the
  `.venv` folder and create it again.
- **`python` is not found although `.venv` exists.** A folder synced by iCloud Drive or
  OneDrive can lose the links inside `.venv`. Create it again with the same command, or keep
  the project in a folder that is not synced.
- **No internet.** The installation and step 1 need a connection; without one, step 1 stops
  with a message saying so. Once the data are downloaded, `python main.py --from 2` runs
  everything else offline.
- **A package is missing.** `main.py` names it and stops: activate the environment and run
  `pip install -r requirements.txt`.
- **No EIA key, or the key is refused.** Step 1 stops and says how to create `.env`
  (section 1 above).
- **Step 3 is the long one** (about 41 minutes): it tunes the random forest and the LSTM on
  validation. It prints one line per candidate with its settings, validation QLIKE and the
  time elapsed, so it is not frozen. `--fast` skips the search and gives the same results.

## The test period and the final period

The analysis plan (`results/analysis_plan.md`) uses each period once, in order: validation
to choose the settings, test to compare the models and select one, and the final hold-out
to confirm. Two switches in `src/config.py` kept the later periods closed until the earlier
work was committed:

```
RUN_TEST = True     # forecasts and results for 2019-2024, model selection, robustness checks
RUN_FINAL = True    # the final hold-out 2025-2026 and the trading backtest (figure 6)
```

They were opened one after the other, each in its own commit, so the git history shows that
no model, feature, setting or selection rule changed after a period was seen. Both are open
now, so every command above reproduces all three periods.

**312 test weeks, not 313.** The test period has 313 Fridays, but GARCH has no forecast for
1 January 2021: it is a market holiday and the first Friday of its year, a case the code does
not cover. The gap was found once the test period was open, so the code was left unchanged
and the week is dropped for every model. In the backtest, only the three strategies that use
GARCH miss it.

## Output files

Every file below is written by `main.py`. In the tables that cover several periods, the first
column is `period` (validation, test or final). The CSV files keep every digit and the short
model labels of the code; the figures and LaTeX tables use the names of `DISPLAY_NAMES` in
`src/config.py`.

| File | What it shows |
|---|---|
| **`results/tables/`** | **the results** |
| `losses.csv` | QLIKE, MSE and R-squared of every model in each period, and relative to HAR |
| `dm_tests.csv` | the Diebold-Mariano tests of the pairs named in the analysis plan, by period |
| `losses_by_regime.csv` | QLIKE of every model in calm, normal and turbulent weeks, and the number of weeks in each |
| `harx_insample.csv` | HAR-X regression up to 2018: coefficients of past volatility and the oil data, with Newey-West errors |
| `improvements_validation.csv` | the changes tried on validation before the test period was opened, and whether each was adopted |
| `robustness.csv` | the test results again under each robustness check |
| `selected_model.csv` | the ranking on the test period and the model selected |
| `backtest.csv` | return, volatility, Sharpe ratio, drawdown and turnover of every trading strategy, on the test and final periods |
| **`results/tables/supporting/`** | **how the results were obtained** |
| `sample_splits.csv` | the four periods: number of weeks, first and last week |
| `tuning_validation.csv` | the validation QLIKE of every setting tried and the one chosen; read by `--fast` |
| `mz_regressions.csv` | Mincer-Zarnowitz regressions of every model, by period: is the forecast unbiased? |
| `regime_selection.csv` | BIC and stability of each number of regimes, and the number chosen |
| `feature_drift.csv` | share of weeks in which each feature leaves its training range |
| `qlike_floor.csv` | the QLIKE a perfect forecast would still score, next to HAR and the best model, by period |
| **`results/figures/`** | **the figures (PNG, 300 dpi)** |
| `fig1_wti_volatility.png` | WTI annualised weekly volatility 2004-2026, the four periods shaded, the negative-price week marked |
| `fig2_inventories.png` | crude stocks against their 5-year seasonal norm, and the deviation against its training range, with the start of validation and test marked |
| `fig3_harx.png` | HAR-X coefficients with 95% Newey-West intervals, coloured by group: past volatility, futures expiry, oil data |
| `fig4_qlike_vs_har.png` | QLIKE relative to HAR for every model, one panel per period, coloured by what the model is given; a filled marker is a significant gain over HAR |
| `fig5_full_minus_base.png` | cumulative QLIKE of each family with the oil data minus the same family without them, over the three shaded periods |
| `fig6_backtest.png` | wealth (log scale) of buy and hold and of the volatility-target and mean-variance strategies, and their 26-week volatility against the target. GARCH(1,1) was added to the figure after the results were seen, because it is the selected model |
| **`paper/tables/`** | **the LaTeX tables of the paper (booktabs)** |
| `sample_splits.tex` | the four periods |
| `losses.tex` | forecast losses, the three periods together |
| `dm_tests.tex` | Diebold-Mariano tests, the three periods together |
| `robustness.tex` | QLIKE under each robustness check, one column per check |
| `backtest.tex` | performance of the trading strategies |

## Course rules

- Each step runs alone with `python main.py --step N`, and no file holds the whole
  analysis: the code is split into five modules in `src/`, by what they do.
- The notebook only presents results: `notebooks/report.ipynb` reads `results/` and fits no
  model.

## Data

All data come from the U.S. Energy Information Administration (EIA): the 11 weekly series
from the `.xls` history files of the Weekly Petroleum Status Report, and the daily WTI and
Brent spot prices from the EIA API v2 (the published `.xls` price files skip hundreds of
trading days). An EIA week ending on a Friday is published the next Wednesday (Thursday
after a holiday), so the row of Friday t only uses EIA weeks published by then.

| CSV file | EIA code | Series | Units | From | In repo |
|---|---|---|---|---|---|
| `prices/wti.csv` | RWTC | WTI spot price, Cushing OK | USD/barrel, daily | 1986 | no |
| `prices/brent.csv` | RBRTE | Brent spot price, Europe | USD/barrel, daily | 1987 | no |
| `weekly/crude_stocks.csv` | WCESTUS1 | Commercial crude oil stocks (excl. SPR) | thousand barrels | 1982 | yes |
| `weekly/cushing_stocks.csv` | W_EPC0_SAX_YCUOK_MBBL | Cushing OK crude oil stocks | thousand barrels | 2004 | yes |
| `weekly/spr_stocks.csv` | WCSSTUS1 | Strategic Petroleum Reserve stocks | thousand barrels | 1982 | yes |
| `weekly/gasoline_stocks.csv` | WGTSTUS1 | Total motor gasoline stocks | thousand barrels | 1990 | yes |
| `weekly/distillate_stocks.csv` | WDISTUS1 | Distillate fuel oil stocks | thousand barrels | 1982 | yes |
| `weekly/crude_production.csv` | WCRFPUS2 | Crude oil field production | thousand barrels/day | 1983 | yes |
| `weekly/refinery_input.csv` | WCRRIUS2 | Refiner net input of crude oil | thousand barrels/day | 1982 | yes |
| `weekly/refinery_utilization.csv` | WPULEUS3 | Refinery utilisation | % of capacity | 1990 | yes |
| `weekly/crude_imports.csv` | WCEIMUS2 | Commercial crude oil imports (excl. SPR) | thousand barrels/day | 1982 | yes |
| `weekly/crude_exports.csv` | WCREXUS2 | Crude oil exports | thousand barrels/day | 1991 | yes |
| `weekly/product_supplied.csv` | WRPUPUS2 | Product supplied, all products | thousand barrels/day | 1990 | yes |

**Licence.** The weekly petroleum data are U.S. government data in the public domain
([EIA copyright and reuse policy](https://www.eia.gov/about/copyrights_reuse.php)) and are
included in `data/raw/weekly/`. The spot prices are republished by EIA with permission of a
third-party provider (LSEG), so the price files are not included: step 1 downloads them
free of charge, and `data/raw/manifest.csv` records their coverage and SHA-256 hash so
anyone can check they have the same data. Source: U.S. Energy Information Administration.

## Tested versions

The results were produced with Python 3.13.9 and these versions; `requirements.txt` pins
exactly these, so the LSTM results can be reproduced.

| numpy | pandas | scipy | scikit-learn | statsmodels | arch | tensorflow | keras | matplotlib | requests | xlrd | jupyter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.5.5 | 3.1.2 | 1.18.1 | 1.10.0 | 0.15.0 | 9.0.0 | 2.22.0 | 3.16.0 | 3.11.2 | 2.34.2 | 2.0.2 | 1.1.1 |

## Use of AI tools

I used Claude (Anthropic) for help with the environment, data cleaning, code writing and
debugging. The choices and direction of the project are my responsibility. The full
declaration is in the paper's appendix.

## References

Cited in the paper:

- Bollerslev, T. (1986). "Generalized autoregressive conditional heteroskedasticity." *Journal of Econometrics* 31(3), 307-327.
- Bu, H. (2014). "Effect of inventory announcements on crude oil price volatility." *Energy Economics* 46, 485-494.
- Corsi, F. (2009). "A simple approximate long-memory model of realized volatility." *Journal of Financial Econometrics* 7(2), 174-196.
- Diebold, F. X. & Mariano, R. S. (1995). "Comparing predictive accuracy." *Journal of Business & Economic Statistics* 13(3), 253-263.
- Geman, H. & Ohana, S. (2009). "Forward curves, scarcity and price volatility in oil and natural gas markets." *Energy Economics* 31(4), 576-585.
- Moreira, A. & Muir, T. (2017). "Volatility-managed portfolios." *The Journal of Finance* 72(4), 1611-1644.
- Patton, A. J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics* 160(1), 246-256.
- Working, H. (1949). "The theory of price of storage." *American Economic Review* 39(6), 1254-1262.

Also used in the code, for the variance measures and the tests:

- Andersen, T. G., Bollerslev, T., Diebold, F. X. & Labys, P. (2003). "Modeling and forecasting realized volatility." *Econometrica* 71(2), 579-625.
- French, K. R., Schwert, G. W. & Stambaugh, R. F. (1987). "Expected stock returns and volatility." *Journal of Financial Economics* 19(1), 3-29.
- Mincer, J. & Zarnowitz, V. (1969). "The evaluation of economic forecasts." In: *Economic Forecasts and Expectations*, NBER, 3-46.
- Newey, W. K. & West, K. D. (1987). "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix." *Econometrica* 55(3), 703-708.
- Patton, A. J. & Sheppard, K. (2009). "Evaluating volatility and correlation forecasts." In: *Handbook of Financial Time Series*, 801-838.
