# Oil-market fundamentals and crude oil volatility

ADA 2026 semester project · HEC Lausanne · **Yazid Abaroudi**

**Research question.** Can weekly data on the US oil market (how much oil is stored, produced and refined) help predict oil price volatility better than past prices alone, and can these forecasts lead to better trading decisions?

**What the project does.** It builds next week's WTI realised variance from daily prices, and forecasts it each week with two benchmarks (HAR and GARCH(1,1)) and three machine-learning families (Lasso, random forest, LSTM), each with and without twelve features from the EIA Weekly Petroleum Status Report. Forecasts are made walk-forward with a yearly refit, so no model ever sees the future, and they are scored with QLIKE (the main loss), MSE and R² on the variance scale, Mincer–Zarnowitz regressions and Diebold–Mariano tests over a validation, a test and a final hold-out period. A backtest then asks whether the better forecasts improve a volatility-targeting strategy.

**Course methods and literature methods.** The machine-learning methods come from the course: OLS and the Lasso, random forests, the LSTM, standardisation, PCA and the Gaussian mixture. Realised variance, HAR, GARCH, QLIKE, Mincer–Zarnowitz regressions, Diebold–Mariano tests, Newey–West standard errors and volatility targeting come from the finance and econometrics literature (cited below). They serve as benchmarks and evaluation tools, not as the machine-learning contribution.

## Repository structure

```
README.md                    this file
requirements.txt             packages needed to run the code
run_all.py                   runs every notebook in order, each in a fresh kernel
src/                         code shared by the notebooks
├── config.py                every date, threshold, grid, seed and path
├── data_utils.py            list of EIA series; download, xls -> csv, reading, manifest
├── cleaning.py              daily returns, weekly realised variance, EIA release dates
├── features.py              target, HAR inputs, oil features, scaling, PCA, regimes
├── models.py                walk-forward scheme, HAR, GARCH, Lasso, random forest, LSTM
└── evaluation.py            QLIKE, MSE, R², Mincer–Zarnowitz, Diebold–Mariano
notebooks/                   one notebook per step, run in order
├── 01_get_data.ipynb        download and convert the EIA data
├── 02_prepare_data.ipynb    clean the data, weekly panel, target and features
├── 03_analysis.ipynb        forecasts, evaluation, backtest
├── 04_figures_tables.ipynb  every figure and table of the paper, from saved files only
└── 05_guide.ipynb           what every table, metric and choice means
data/
├── raw/
│   ├── weekly/              11 weekly EIA series, one CSV each (committed)
│   ├── manifest.csv         source, download time, coverage and SHA-256 of each file (committed)
│   ├── prices/              daily WTI and Brent prices (not committed, third-party data)
│   └── xls/                 original EIA downloads (not committed)
└── processed/               panel, features and forecasts (not committed, regenerated)
results/
├── analysis_plan.md         the analysis plan, committed before any test result existed
├── tables/                  every table of the paper (CSV, and .tex for Overleaf)
└── figures/                 every figure of the paper (PDF and PNG)
paper/                       the paper
```

`05_guide.ipynb` is the place to start for anyone reading the results: it explains every table, column, metric and modelling choice, and reads its numbers from the saved files.

## How to run

Clone the repository **outside** iCloud Drive, OneDrive or Dropbox (for example in `~/Projects/`). Those services can replace files with online-only placeholders that Python and Git cannot read.

1. Install the packages: `pip install -r requirements.txt`
2. **Get a free EIA API key** and put it in a file called `.env` (see below). The daily prices cannot be downloaded without it.
3. Run everything:

   ```
   python run_all.py
   ```

   `run_all.py` executes every notebook in order, each in a **fresh kernel**, stops at the first error and names the notebook and cell that failed, and prints the running time of each. It contains no analysis of its own.

   | command | what it does |
   |---|---|
   | `python run_all.py` | run every notebook in order |
   | `python run_all.py --only 03` | run one notebook |
   | `python run_all.py --list` | list the notebooks without running them |
   | `python run_all.py --timeout 1800` | raise the per-cell time limit (seconds) |

| Notebook | What it makes | Running time |
|---|---|---|
| `01_get_data` | the 13 CSV files in `data/raw/` and `manifest.csv` | 3.3 min (196 s, mostly downloads) |
| `02_prepare_data` | `daily_returns.csv`, `weekly_panel.csv`, `features.csv`; coverage, scaler, drift, clipping, PCA and regime tables | 12 s |
| `03_analysis` | the forecast files; tuning, GARCH, HAR-X, LSTM and per-period evaluation tables | 23.6 min (1419 s) |
| `04_figures_tables` | every figure in `results/figures/` and table in `results/tables/` | 3 s |
| `05_guide` | nothing: it reads the tables and explains them | 2 s |
| **Total** | | **27.2 min (1631 s)** |

Times measured with `python run_all.py` on 16 December 2026, on an Apple M1 laptop with 8 GB of memory (Python 3.13, TensorFlow 2.21), with the test and final periods still closed. They will be measured again once those periods are run. The analysis notebook dominates the running time: it tunes and refits hundreds of random forests and LSTM networks. The test period and the final hold-out are only computed once `RUN_TEST` and `RUN_FINAL` are switched on in `src/config.py`.

**Resources:** a laptop is enough. Only notebook 01 needs internet access (to `www.eia.gov` and `api.eia.gov`); the others run offline on the files it wrote. Peak memory is a few hundred MB.

### The EIA API key

The daily spot prices come from the **EIA API v2**, which needs a free key (no cost, no approval wait):

1. Register at <https://www.eia.gov/opendata/register.php>; the key arrives by email.
2. In the repository root, create a file called `.env` containing exactly one line:

   ```
   EIA_API_KEY=your_key_here
   ```

3. `.env` is listed in `.gitignore`, so the key is **never committed**. It is read into the environment variable `EIA_API_KEY` and used only in requests to `api.eia.gov`. No notebook, CSV, table or log in this repository prints it.

## Data

All data come from the U.S. Energy Information Administration (EIA), from two of its products:

- the **11 weekly series** are read from the `.xls` history files at `https://www.eia.gov/dnav/pet/hist_xls/<code>w.xls` (no key needed);
- the **2 daily price series** come from the **EIA API v2** (`https://api.eia.gov/v2/petroleum/pri/spt`), which needs a free key.

The daily `.xls` price files are **not** used, because they silently omit hundreds of ordinary trading days (757 for WTI, 900 for Brent, worst in 1999, 2003 and 2011). The API returns the complete series, with identical prices on the dates both sources cover; the handful of days the API itself lacks are filled from the `.xls` files. Notebook 01 reports that comparison. Every series is saved as one CSV per metric (columns `date, <metric>`).

| CSV file | EIA code | Series | Units | Frequency | From | In repo |
|---|---|---|---|---|---|---|
| `prices/wti.csv` | RWTC | WTI spot price, Cushing OK (**EIA API v2**) | USD/barrel | daily | 1986 | no |
| `prices/brent.csv` | RBRTE | Brent spot price, Europe (**EIA API v2**) | USD/barrel | daily | 1987 | no |
| `weekly/crude_stocks.csv` | WCESTUS1 | Commercial crude oil stocks (excl. SPR) | thousand barrels | weekly | 1982 | yes |
| `weekly/cushing_stocks.csv` | W_EPC0_SAX_YCUOK_MBBL | Cushing OK crude oil stocks | thousand barrels | weekly | 2004 | yes |
| `weekly/spr_stocks.csv` | WCSSTUS1 | Strategic Petroleum Reserve stocks | thousand barrels | weekly | 1982 | yes |
| `weekly/gasoline_stocks.csv` | WGTSTUS1 | Total motor gasoline stocks | thousand barrels | weekly | 1990 | yes |
| `weekly/distillate_stocks.csv` | WDISTUS1 | Distillate fuel oil stocks | thousand barrels | weekly | 1982 | yes |
| `weekly/crude_production.csv` | WCRFPUS2 | Crude oil field production | thousand barrels/day | weekly | 1983 | yes |
| `weekly/refinery_input.csv` | WCRRIUS2 | Refiner net input of crude oil | thousand barrels/day | weekly | 1982 | yes |
| `weekly/refinery_utilization.csv` | WPULEUS3 | Refinery utilisation | % of operable capacity | weekly | 1990 | yes |
| `weekly/crude_imports.csv` | WCEIMUS2 | Commercial crude oil imports (excl. SPR) | thousand barrels/day | weekly | 1982 | yes |
| `weekly/crude_exports.csv` | WCREXUS2 | Crude oil exports | thousand barrels/day | weekly | 1991 | yes |
| `weekly/product_supplied.csv` | WRPUPUS2 | Product supplied, all products (demand proxy) | thousand barrels/day | weekly | 1990 | yes |

### How the data are prepared

- **Weeks** end on Friday, the same convention as the EIA weeks. Each row of the weekly panel contains only information known at the close of that Friday.
- **Weekly realised variance** is the sum of squared daily log returns in the week (Andersen et al., 2003), built from daily returns as in French, Schwert & Stambaugh (1987), and rescaled to a five-day week (`rv_adj = rv * 5 / n_days`) so holiday weeks stay comparable. Weeks with fewer than three trading days are left empty. Models are fitted on its log, `log_rv`.
- **The negative price.** WTI settled at −36.98 USD on 20 April 2020, where `ln(P)` does not exist. That day is skipped and **one return is bridged** from the last positive price (17 April) to the next one (21 April), recorded as covering two trading days, so the week keeps its full count of days. Prices are never filled or interpolated. That week's variance is therefore a lower bound; Brent, which never went negative, is the robustness check.
- **No look-ahead.** A weekly EIA value refers to the week ending Friday but is published the following Wednesday (Thursday after a US holiday). The panel assumes the Thursday, so week `t` only ever sees the EIA week ending `t − 7` days. The `eia_week` column records which EIA week each row used, and the notebooks assert it.
- **Cushing stocks** start in 2004, so the modelling sample starts in late April 2004. Cushing is WTI's delivery point, so it is kept rather than dropped.
- **The proxy is noisy.** With about five returns a week, realised variance is conditionally unbiased but noisy, which caps every model's R². Forecasts are therefore compared on the **variance** scale with QLIKE (Patton, 2011), never with MSE on `log_rv`.

### Licence

- **Weekly petroleum data** (Weekly Petroleum Status Report) are U.S. government data in the public domain ([EIA copyright and reuse policy](https://www.eia.gov/about/copyrights_reuse.php)). They are included in `data/raw/weekly/`. Source: U.S. Energy Information Administration, Weekly Petroleum Status Report.
- **Spot prices** are republished by EIA with permission from a third-party provider (LSEG/Refinitiv), so the raw price files are **not** included in this repository. Notebook 01 downloads them from EIA free of charge; `data/raw/manifest.csv` records the coverage and a SHA-256 hash of the files used, so anyone can check they have the same data. Source: U.S. Energy Information Administration, Spot Prices.

### If you downloaded the `.xls` files by hand

From the repository root, run:

```
python -m src.data_utils "path/to/folder/with/the/xls/files"
```

Each file is recognised from the EIA code stored inside it, so the file names do not matter. It is saved as the matching CSV above; other files are skipped and listed. The original `.xls` files are not changed.

## References

- Andersen, T. G., Bollerslev, T., Diebold, F. X. & Labys, P. (2003). "Modeling and forecasting realized volatility." *Econometrica* 71(2), 579–625. — realised variance as the sum of squared log returns within a period, and modelling its logarithm.
- Bollerslev, T. (1986). "Generalized autoregressive conditional heteroskedasticity." *Journal of Econometrics* 31(3), 307–327. — the GARCH(1,1) benchmark.
- Corsi, F. (2009). "A simple approximate long-memory model of realized volatility." *Journal of Financial Econometrics* 7(2), 174–196. — the HAR benchmark.
- Diebold, F. X. & Mariano, R. S. (1995). "Comparing predictive accuracy." *Journal of Business & Economic Statistics* 13(3), 253–263. — the test of equal forecast accuracy.
- French, K. R., Schwert, G. W. & Stambaugh, R. F. (1987). "Expected stock returns and volatility." *Journal of Financial Economics* 19(1), 3–29. — the same measure for a lower-frequency period, from daily returns.
- Mincer, J. & Zarnowitz, V. (1969). "The evaluation of economic forecasts." In: *Economic Forecasts and Expectations*, NBER, 3–46. — the regression of the outcome on the forecast that tests for bias.
- Moreira, A. & Muir, T. (2017). "Volatility-managed portfolios." *Journal of Finance* 72(4), 1611–1644. — volatility targeting, used in the backtest.
- Newey, W. K. & West, K. D. (1987). "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix." *Econometrica* 55(3), 703–708. — the standard errors of the HAR-X regression and the Diebold–Mariano test.
- Patton, A. J. (2011). "Volatility forecast comparison using imperfect volatility proxies." *Journal of Econometrics* 160(1), 246–256. — with a noisy proxy only robust losses (QLIKE, MSE on the variance scale) rank forecasts correctly.
- Patton, A. J. & Sheppard, K. (2009). "Evaluating volatility and correlation forecasts." In: *Handbook of Financial Time Series*, 801–838. — QLIKE and the GLS Mincer–Zarnowitz regression.

## Use of AI tools

Claude (Anthropic), used through Claude Code, helped write the code in `src/`, the notebooks and parts of this README. Every module and notebook says so at its top, and the paper's appendix declares the use in full.
