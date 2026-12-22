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
├── requirements.txt         the packages, pinned to the exact versions used
├── main.py                  runs the five steps; --step N runs one, --from N the rest
├── run.sh                   one command: installs the environment and runs main.py
├── src/
│   ├── __init__.py          marks src/ as a package
│   ├── config.py            every path, date, threshold, grid, seed and setting
│   ├── data_loader.py       download the EIA data, clean the prices, weekly panel and target
│   ├── features.py          oil-market features, release lag, scaling and clipping, PCA, regimes
│   ├── models.py            walk-forward, HAR, GARCH, HAR-X, Lasso, random forest, hybrids, LSTM, tuning
│   └── evaluation.py        losses, DM and MZ tests, regimes, robustness, backtest, figures, tables
├── notebooks/
│   └── report.ipynb         presents the results: reads results/ and computes nothing
├── data/
│   ├── raw/                 the EIA files and manifest.csv (prices not committed)
│   └── processed/           panel, features and forecasts (regenerated, not committed)
├── results/
│   ├── analysis_plan.md             the plan, written before any test result
│   ├── analysis_plan_amendment.md   the validation-only additions of 2026-12-20
│   ├── tables/              every table (CSV, and .tex for the paper)
│   └── figures/             every figure (PNG, 300 dpi)
└── paper/                   the paper
```

## How to run the code

Every table and figure in `results/` was produced by this code and is already in the
repository, so they can be checked without running anything. To reproduce them:

**What you need:** Python 3.13, about 2 GB of disk for the packages (TensorFlow is the
largest), an internet connection for the installation and step 1, and a free EIA API key.
A laptop is enough; no GPU is needed.

### 1. Get the code and an EIA API key

```
git clone https://github.com/yaz212id/ADA-project.git
cd ADA-project
```

Get a free key at <https://www.eia.gov/opendata/register.php> (it arrives by email) and
create a file named `.env` in the repository root with this single line:

```
EIA_API_KEY=your_key_here
```

Setting the environment variable `EIA_API_KEY` works too. Only step 1 uses the key; `.env`
is in `.gitignore`, so the key is never committed, and no output prints it.

### 2. Run the project: one command (macOS and Linux)

```
bash run.sh
```

`run.sh` finds Python 3.13, creates the virtual environment `.venv` the first time,
installs the pinned packages from `requirements.txt` and runs `python main.py`, which does
the five steps and ends by printing the results: each model's QLIKE against HAR with its
Diebold-Mariano test, the oil data against each family's own base, the HAR-X coefficients,
the improvement checks, and a sentence answering the research question. Each step prints
what it did and how long it took, and stops with an error if one of its checks fails.

```
bash run.sh --fast
```

does the same but reuses the settings already chosen on validation
(`results/tables/tuning_validation.csv`) instead of searching the grids again, so step 3
takes about 6 minutes instead of about 27; the forecasts and every result are identical. Any other
option of `main.py` is passed on, e.g. `bash run.sh --from 2` to skip the download.

**Manual steps (Windows, or without `run.sh`).**

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On macOS and Linux the first two lines are `python3.13 -m venv .venv` and
`source .venv/bin/activate`. `python main.py --fast` works here too.

### 3. Open the report

The report is a separate step: it only reads `results/` and computes nothing. With the
environment active (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows):

```
jupyter notebook notebooks/report.ipynb
```

and run it from top to bottom. Its first cell moves to the repository root, so it finds
`results/` and `src/` from wherever it is opened.

## Commands and running time

| Command | What it does | Time |
|---|---|---|
| `bash run.sh` | installs the environment the first time, then every step and the results | 27.2 min (1630 s), plus about 3 min the first time to install the packages |
| `bash run.sh --fast` | the same, reusing the settings chosen on validation | 10.0 min (602 s) the first time, installation included |
| `python main.py` | every step in order, then the results | 27.1 min (1628 s) |
| `python main.py --fast` | every step, reusing the settings chosen on validation | 7.3 min (440 s) |
| `python main.py --step 1` | download the EIA data and write the manifest | 21 s |
| `python main.py --step 2` | weekly panel, target and features, with their checks | 5 s |
| `python main.py --step 3` | walk-forward forecasts of every model, tuned on validation only | 26.5 min (1587 s); 5.7 min (339 s) with `--fast` |
| `python main.py --step 4` | losses, tests, regimes and improvement checks from the saved forecasts; the selected model and robustness checks once the test period is open; the backtest once the final period is open | 13 s |
| `python main.py --step 5` | the figures, the LaTeX tables and the methods table | 2 s |
| `python main.py --from 2` | from step 2 to the end, without downloading again | 26.8 min (1607 s) |
| `python -m src.evaluation` | self-test of the losses and tests on simulated data | 4 s |
| `jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb` | run the report | 5 s |

Times measured on 21 December 2026 on an Apple M1 laptop with 8 GB of memory, in a fresh
copy of the repository (the files git includes, plus `.env`), with only the validation
period open. The first installation downloaded every package (pip cache off) in about
3 minutes; a slower connection takes longer.

Step 4 works from the forecasts step 3 saved and refits none of the main models, so the
evaluation can be rerun alone in seconds. The test and final periods are used only once
`RUN_TEST` and `RUN_FINAL` are switched on in `src/config.py`. Every step checks its own work
and stops with an error if a check fails; `python -m src.evaluation` runs the self-test of
the losses and tests.

## If something goes wrong

- **Wrong Python version.** The pinned packages need Python 3.13; `run.sh` stops with
  "Python 3.13 was not found" otherwise. Install it from
  <https://www.python.org/downloads/>. If `.venv` was created with another version, delete
  the `.venv` folder and run again.
- **No internet.** The first installation and step 1 need a connection; without one, `run.sh`
  or step 1 stops with a message saying so. Once the data are downloaded,
  `bash run.sh --from 2` (or `python main.py --from 2`) runs everything else offline.
- **A package is missing.** `main.py` names it and stops: run `bash run.sh`, or
  `pip install -r requirements.txt` inside the environment.
- **No EIA key, or the key is refused.** Step 1 stops and says how to create `.env`
  (section 1 above).
- **Step 3 is the long one** (about 27 minutes): it tunes the random forest and the LSTM on
  validation. It prints one line per candidate with its settings, validation QLIKE and the
  time elapsed, so it is not frozen. `--fast` skips the search and gives the same results.

## Opening the test period and the final period (figure 6)

The analysis plan (`results/analysis_plan.md`) uses each period once, in order: validation
to choose the settings, test to compare the models and select one, and the final hold-out
to confirm. Two switches near the top of `src/config.py` keep the later periods closed until
the earlier work is finished:

```
RUN_TEST = False    # True: forecasts and results for 2019-2024, model selection, robustness checks
RUN_FINAL = False   # True: the final hold-out 2025-2026 and the trading backtest (figure 6)
```

Figure 6 and the backtest tables (`results/tables/backtest.csv`, with the weekly returns in
`data/processed/backtest_returns.csv`) exist only once the final period is open. The
backtest trades on the model selected on the test period
(`results/tables/selected_model.csv`), so both switches must be `True`. If they already
are, `python main.py` draws all six figures. Otherwise set both to `True` and run:

```
python main.py --from 3
```

Step 3 then also forecasts 2019 to 2026, so it takes longer than with validation alone;
step 4 writes the test and final tables, the selected model, the robustness checks and the
backtest; step 5 draws `fig6_backtest`. The periods are opened one after the other (test,
then final), each committed before the next, so the git history shows that nothing was
changed after seeing them.

## Figures

All six are drawn by step 5 (`src/evaluation.py`) from the saved CSV files, in one style, to
`results/figures/` as PNG at 300 dpi.

| File | What it shows |
|---|---|
| `fig1_wti_volatility` | WTI annualised weekly volatility 2004-2026, the four periods shaded, the negative-price week marked |
| `fig2_inventories` | crude stocks against their 5-year seasonal norm, and the deviation against its training range |
| `fig3_harx` | HAR-X coefficients with 95% Newey-West intervals |
| `fig4_qlike_vs_har` | QLIKE relative to HAR for every model, one panel per open period, Diebold-Mariano significance marked |
| `fig5_full_minus_base` | cumulative QLIKE of full minus base per family (Lasso full, random forest full, LSTM full_pca) over the open periods |
| `fig6_backtest` | wealth (log scale) of buy and hold and the vol-target and mean-variance strategies driven by HAR, the best base and the best full model, and their 26-week volatility against the target; drawn once the final period is open |

## Course rules

- Each step runs alone with `python main.py --step N`, and no file holds the whole
  analysis: the code is split into five modules in `src/`, by what they do.
- The notebook only presents results: `notebooks/report.ipynb` reads `results/` and computes
  nothing.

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

## References

- Andersen, T. G., Bollerslev, T., Diebold, F. X. & Labys, P. (2003). "Modeling and forecasting realized volatility." *Econometrica* 71(2), 579-625.
- Bollerslev, T. (1986). "Generalized autoregressive conditional heteroskedasticity." *Journal of Econometrics* 31(3), 307-327.
- Corsi, F. (2009). "A simple approximate long-memory model of realized volatility." *Journal of Financial Econometrics* 7(2), 174-196.
- Diebold, F. X. & Mariano, R. S. (1995). "Comparing predictive accuracy." *Journal of Business & Economic Statistics* 13(3), 253-263.
- French, K. R., Schwert, G. W. & Stambaugh, R. F. (1987). "Expected stock returns and volatility." *Journal of Financial Economics* 19(1), 3-29.
- Mincer, J. & Zarnowitz, V. (1969). "The evaluation of economic forecasts." In: *Economic Forecasts and Expectations*, NBER, 3-46.
- Moreira, A. & Muir, T. (2017). "Volatility-managed portfolios." *Journal of Finance* 72(4), 1611-1644.
- Newey, W. K. & West, K. D. (1987). "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix." *Econometrica* 55(3), 703-708.
- Patton, A. J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics* 160(1), 246-256.
- Patton, A. J. & Sheppard, K. (2009). "Evaluating volatility and correlation forecasts." In: *Handbook of Financial Time Series*, 801-838.
