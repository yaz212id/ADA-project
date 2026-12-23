"""Do weekly oil-market data help forecast WTI volatility?

The project runs in five steps, told below in the order they happen, then prints the results:

    python main.py            every step, in order (about 45 minutes)
    python main.py --fast     the same, reusing the settings already chosen on validation
    python main.py --step 3   one step alone
    python main.py --from 2   from step 2 to the end

The test and final periods are used only when RUN_TEST and RUN_FINAL are True in
src/config.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from functools import partial

from src.config import RUN_FINAL, RUN_TEST

# The packages of requirements.txt, by the name they are imported under
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
            "statsmodels": "statsmodels", "arch": "arch", "tensorflow": "tensorflow",
            "matplotlib": "matplotlib", "requests": "requests", "xlrd": "xlrd"}


# 1) The data. The 11 weekly EIA series come as .xls history files, and the daily WTI and
#    Brent prices from the EIA API, which needs the free key in .env. A manifest records
#    each file's source, coverage and hash, so anyone can check they have the same data.
def step_1() -> None:
    """Download the EIA data and write the manifest."""
    from src import data_loader

    print("1) Downloading the EIA data...")
    print(data_loader.check_api_key())
    data_loader.download_eia_data()
    print(data_loader.check_manifest(data_loader.write_manifest()))


# 2) The weekly panel, the target and the features. Each Friday gets that week's realised
#    variance and only the EIA data already published (six days after an EIA week ends);
#    the target is next week's log variance. Scaling, clipping, PCA and regimes are fitted
#    on the training weeks only, so nothing from later years leaks into earlier forecasts.
def step_2() -> None:
    """Build the weekly panel, the target and the features, with their checks."""
    from src import data_loader, features

    print("2) Building the weekly panel, the target and the oil features...")
    _, panel = data_loader.make_weekly_panel()
    built = features.make_features()
    table = built["features"]
    print(f"-> {len(panel)} weeks in the panel; {len(table)} modelling weeks from "
          f"{table.index.min().date()} to {table.index.max().date()}, "
          f"{built['n_components']} principal components, {built['n_regimes']} regimes")


# 3) The forecasts. Every model forecasts next week's variance walk-forward: it is refitted
#    each January on all earlier weeks, so no forecast uses the future. Settings are chosen
#    on the validation years alone, and HAR and GARCH are the benchmarks to beat. With
#    --fast, the settings already chosen are read back instead of searching the grid again.
def step_3(fast: bool = False) -> None:
    """Fit every model walk-forward, tuned on validation, and save the forecasts."""
    from src import models

    print("3) Forecasting next week's variance walk-forward with every model...")
    data = models.load_inputs()
    print(models.describe_inputs(data))
    print(models.check_analysis_plan())
    if fast:
        data["saved_tuning"] = models.read_saved_tuning()
        print("--fast: the settings chosen on validation are read from tuning_validation.csv"
              if data["saved_tuning"] is not None
              else "--fast: no tuning_validation.csv yet, so every model is tuned")
    garch = models.fit_benchmarks(data)
    lasso_tuning, rf_tuning = models.fit_lasso_forest_and_hybrids(data, garch)
    lstm_tuning = models.fit_lstm(data)
    if data.get("saved_tuning") is None:
        print(models.save_tuning(lasso_tuning, rf_tuning, lstm_tuning))
    else:
        print("-> tuning_validation.csv left as it was (--fast only reads it)")
    print(models.forecast_summary())


# 4) The evaluation, from the forecasts saved by step 3. QLIKE scores each model, overall
#    and by volatility regime, and Diebold-Mariano tests compare them; the improvement
#    checks fixed before the test period run on validation. Model selection and the
#    robustness checks wait for the test period, the backtest for the final period.
def step_4() -> None:
    """Score and test the saved forecasts, and run what the open periods allow."""
    from src import evaluation, models

    print("4) Evaluating the forecasts: losses, tests, regimes and improvement checks...")
    data = models.load_inputs()
    forecasts, tables = evaluation.evaluate_forecasts(data)
    improvements = evaluation.check_improvements(data, forecasts, tables)
    evaluation.evaluate_open_periods(data, forecasts, tables)
    print(evaluation.evaluation_summary(tables, improvements))


# 5) The figures and tables of the paper. They are drawn only from the files steps 2 to 4
#    saved, so they can be redrawn in seconds without refitting anything.
def step_5() -> None:
    """Draw the figures and write the tables."""
    from src import evaluation

    print("5) Drawing the figures and writing the tables...")
    evaluation.make_figures()
    evaluation.make_tables()


STEPS = {1: step_1, 2: step_2, 3: step_3, 4: step_4, 5: step_5}


def missing_packages() -> list[str]:
    """The packages of requirements.txt that this Python cannot import."""
    return [name for module, name in PACKAGES.items() if importlib.util.find_spec(module) is None]


def main(argv: list[str] | None = None) -> None:
    """Run the steps asked for, print how long each one took, then the results."""
    parser = argparse.ArgumentParser(description="Run the steps of the project.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--step", type=int, choices=STEPS, help="run one step alone")
    group.add_argument("--from", dest="start", type=int, choices=STEPS, default=1,
                       help="first step to run, then every later one (default 1)")
    parser.add_argument("--fast", action="store_true",
                        help="reuse the settings chosen on validation instead of tuning again")
    args = parser.parse_args(argv)
    numbers = [args.step] if args.step else [n for n in STEPS if n >= args.start]

    # checked before anything is imported, so a missing package costs one line, not a traceback
    missing = missing_packages()
    if missing:
        sys.exit(f"Missing package(s): {', '.join(missing)}. Activate the environment "
                 "(see the README), then run `pip install -r requirements.txt`.")
    # progress lines appear as they are printed, also when the output goes to a file
    sys.stdout.reconfigure(line_buffering=True)
    from src.data_loader import DataSourceError

    print(f"gates: RUN_TEST = {RUN_TEST}, RUN_FINAL = {RUN_FINAL}")
    steps = {**STEPS, 3: partial(step_3, fast=args.fast)}
    timings = {}
    for number in numbers:
        print()
        started = time.perf_counter()
        try:
            steps[number]()
        except DataSourceError as error:
            sys.exit(f"\nStep {number} stopped: {error}")
        timings[number] = time.perf_counter() - started
        print(f"   step {number} took {timings[number]:.1f} s")

    total = sum(timings.values())
    print("\nTime per step:")
    for number, seconds in timings.items():
        print(f"  step {number}  {seconds:7.1f} s")
    print(f"  total   {total:7.1f} s ({total / 60:.1f} min)")

    # the results come from the saved tables, so they are printed once those are current
    if 4 in timings or 5 in timings:
        from src import evaluation

        print("\n" + evaluation.results_summary())


if __name__ == "__main__":
    main()
