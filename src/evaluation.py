"""Score and test the saved forecasts, run the backtest, and draw the figures and tables.

Step 4 reads the forecasts step 3 saved (refitting only the improvement and robustness
variants) and writes the loss, regime, Diebold-Mariano and Mincer-Zarnowitz tables and the
improvement checks; once their periods are open, also the selected model, the robustness
checks and the backtest. Step 5 draws the six figures and writes the LaTeX tables from the
saved files. Forecasts are compared on the variance scale with QLIKE, which ranks them
correctly even against a noisy variance proxy (Patton, 2011). `python -m src.evaluation`
runs a self-test on simulated data.
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
import textwrap
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats

from . import config
from . import features as ft
from . import models as md
from .config import (ADOPTED_FEATURE_SETS, BACKTEST_COSTS_BP, BACKTEST_MAX_LEVERAGE,
                     BACKTEST_MOMENTUM_WEEKS, BACKTEST_PATH, BACKTEST_RETURNS_PATH,
                     BACKTEST_ROLLING_WEEKS, BASIS_POINT, CLIP_PERCENTILES, CORE_FEATURES,
                     DAILY_RETURNS_PATH, DAYS_PER_CALENDAR_WEEK, DAYS_PER_WEEK, DISPLAY_NAMES,
                     DM_TESTS_PATH, FAMILY_NAMES, FEATURES_PATH, FEATURE_GROUPS, FEATURE_NAMES,
                     FIGURES_DIR, FIGURE_BACKTEST_STRATEGIES, FIGURE_COLOURS, FIGURE_DPI,
                     FIGURE_FORMATS, FIGURE_FULL_VS_BASE, FORECASTS_LINEAR_PATH,
                     FORECASTS_LSTM_PATH, FORECASTS_RF_PATH, HARX_INSAMPLE_PATH, IMPROVEMENTS_PATH,
                     IMPROVEMENT_HORIZON_WEEKS, INPUT_GROUPS, LOSSES_PATH, MODEL_SIMPLICITY,
                     MZ_REGRESSIONS_PATH, NEGATIVE_PRICE_WEEK, NEWEY_WEST_LAGS, OIL_FEATURES,
                     OUTPUTS, PAPER_TABLES_DIR, PERCENT, PERIOD_SHADES, QLIKE_FLOOR_PATH,
                     REGIME_LOSSES_PATH, REGIME_NAMES, ROBUSTNESS_MODELS, ROBUSTNESS_PATH, ROOT,
                     SAMPLE_SPLITS_PATH, SEASONAL_YEARS, SELECTED_MODEL_PATH, SELECTION_TOLERANCE,
                     SIGNIFICANCE_LEVEL, SPLIT_NAMES, TABLES_DIR, TABLE_DIGITS, TRAIN_END,
                     TUNING_VALIDATION_PATH, VALID_END, VARIANCE_TO_ANNUAL_PCT2, WEEKLY_PANEL_PATH,
                     WEEKS_PER_YEAR, feature_sets, period_years, split_bounds)
from .data_loader import read_series, require, save_csv


# ---- 1. Losses ----

def _check_variance_inputs(rv, h, names: tuple[str, str] = ("rv", "h")
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Align two variance series, drop missing pairs and refuse log-scale input."""
    rv_name, h_name = names
    if isinstance(rv, pd.Series) and isinstance(h, pd.Series):
        joined = pd.concat([rv.rename("rv"), h.rename("h")], axis=1).dropna()
        rv_values, h_values = joined["rv"].to_numpy(), joined["h"].to_numpy()
    else:
        rv_values = np.asarray(rv, dtype="float64").ravel()
        h_values = np.asarray(h, dtype="float64").ravel()
        if rv_values.shape != h_values.shape:
            raise ValueError(
                f"{rv_name} and {h_name} have different lengths "
                f"({rv_values.size} and {h_values.size})"
            )
        keep = np.isfinite(rv_values) & np.isfinite(h_values)
        rv_values, h_values = rv_values[keep], h_values[keep]

    if rv_values.size == 0:
        raise ValueError("no overlapping non-missing observations to score")

    for values, name in ((rv_values, rv_name), (h_values, h_name)):
        if np.any(values < 0):
            raise ValueError(
                f"{name} contains negative values, so it looks like a LOG variance. "
                "These functions take the variance scale: convert a log forecast "
                "with to_variance() first."
            )
    if np.any(h_values <= 0):
        raise ValueError(
            f"{h_name} contains values <= 0; a variance forecast must be strictly "
            "positive (QLIKE divides by it and takes its log)."
        )
    if np.any(rv_values <= 0):
        raise ValueError(
            f"{rv_name} contains values <= 0; the realised variance proxy must be "
            "strictly positive (step 2 already sets those weeks to NaN)."
        )
    return rv_values, h_values


def qlike_losses(rv, h) -> np.ndarray:
    """QLIKE of each week, rv/h - ln(rv/h) - 1: robust to a noisy variance proxy (Patton, 2011)."""
    rv_values, h_values = _check_variance_inputs(rv, h)
    ratio = rv_values / h_values
    return ratio - np.log(ratio) - 1


def qlike(rv, h) -> float:
    """QLIKE loss, the mean of `rv/h - ln(rv/h) - 1`; the main loss of the project."""
    return float(np.mean(qlike_losses(rv, h)))


def perfect_forecast_qlike(n_returns: int) -> float:
    """Expected QLIKE of the true variance: the noise floor no forecast can go below."""
    from scipy.special import digamma

    return float(np.log(n_returns / 2) - digamma(n_returns / 2))


def mse(rv, h) -> float:
    """Mean squared error on the variance scale (Lecture 4), a second loss next to QLIKE."""
    rv_values, h_values = _check_variance_inputs(rv, h)
    return float(np.mean((rv_values - h_values) ** 2))


def r2_variance(rv, h) -> float:
    """R-squared on the variance scale (Lecture 4): the share of the variance explained."""
    rv_values, h_values = _check_variance_inputs(rv, h)
    denominator = np.mean((rv_values - rv_values.mean()) ** 2)
    return float(1 - np.mean((rv_values - h_values) ** 2) / denominator)


# ---- 2. Tests: Diebold-Mariano and Mincer-Zarnowitz ----

def newey_west_variance(values, lags: int) -> float:
    """Long-run variance of a series, allowing for autocorrelation (Newey & West, 1987)."""
    values = np.asarray(values, dtype="float64")
    # autocovariances with Bartlett weights, which keep the estimate from going negative
    centred = values - values.mean()
    n = len(centred)
    total = float(np.dot(centred, centred) / n)
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        total += 2 * weight * float(np.dot(centred[lag:], centred[:-lag]) / n)
    return max(total, 0.0)


def diebold_mariano(rv, h_model, h_against, lags: int = NEWEY_WEST_LAGS) -> dict:
    """One-sided test on QLIKE losses: is `h_model` better? (Diebold & Mariano, 1995)"""
    from scipy import stats

    # keep only the weeks where all three exist, so both losses pair the same weeks
    if all(isinstance(x, pd.Series) for x in (rv, h_model, h_against)):
        both = pd.concat([rv, h_model, h_against], axis=1, keys=["rv", "a", "b"]).dropna()
        rv, h_model, h_against = both["rv"], both["a"], both["b"]
    else:
        rv, h_model, h_against = (np.asarray(x, dtype="float64").ravel()
                                  for x in (rv, h_model, h_against))
        if not rv.shape == h_model.shape == h_against.shape:
            raise ValueError("rv and the two forecasts have different lengths")
        keep = np.isfinite(rv) & np.isfinite(h_model) & np.isfinite(h_against)
        rv, h_model, h_against = rv[keep], h_model[keep], h_against[keep]
    loss_model = qlike_losses(rv, h_model)
    loss_against = qlike_losses(rv, h_against)

    # weekly losses are autocorrelated, so their mean needs a Newey-West variance (1987)
    difference = loss_model - loss_against
    n = len(difference)
    variance = newey_west_variance(difference, lags)
    if variance == 0:
        return {"n_weeks": n, "mean_loss_difference": float(difference.mean()),
                "dm_statistic": np.nan, "p_value_one_sided": np.nan}

    statistic = float(difference.mean() / np.sqrt(variance / n))
    # the alternative is that `model` has the LOWER loss, so a negative
    # statistic is the evidence for it
    return {"n_weeks": n, "mean_loss_difference": float(difference.mean()),
            "dm_statistic": statistic,
            "p_value_one_sided": float(stats.norm.cdf(statistic))}


def mincer_zarnowitz(rv, h, lags: int = NEWEY_WEST_LAGS) -> pd.DataFrame:
    """Regress rv = a + b*h: an unbiased forecast has a = 0, b = 1 (Mincer & Zarnowitz, 1969)."""
    import statsmodels.api as sm  # imported here so the self-test starts fast

    rv_values, h_values = _check_variance_inputs(rv, h)

    # A forecast that never changes is perfectly collinear with the intercept,
    # so a and b cannot be told apart and the test is not identified. This is a
    # real case — "predict the historical mean variance" is a natural benchmark —
    # so it is refused explicitly rather than returning a meaningless slope.
    spread = h_values.std() / abs(h_values.mean())
    if spread < 1e-8:
        raise ValueError(
            "the forecast is constant, so the Mincer-Zarnowitz regression is not "
            "identified (the intercept and the slope cannot be separated). "
            "Score a constant benchmark with qlike() and mse() instead."
        )

    # Variances are small numbers (about 0.003 for a weekly oil variance), which
    # makes X'X badly conditioned and the joint F-test numerically unreliable.
    # Scaling rv and h by the SAME constant leaves b and the joint test exactly
    # unchanged and only rescales a, which is undone below.
    scale = 1.0 / np.mean(rv_values)
    exog = pd.DataFrame({"const": 1.0, "forecast": h_values * scale})
    endog = rv_values * scale

    rows = {}
    for label, model in (
        ("OLS", sm.OLS(endog, exog)),
        ("GLS", sm.WLS(endog, exog, weights=1.0 / (h_values * scale) ** 2)),
    ):
        # HAC covariance: the joint test must allow for autocorrelated errors
        fit = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        joint = fit.f_test("const = 0, forecast = 1")
        rows[label] = {
            "a": float(fit.params["const"]) / scale,   # back to the original units
            "b": float(fit.params["forecast"]),
            "r2": float(fit.rsquared),
            "p_joint": float(np.squeeze(joint.pvalue)),
            "n": int(fit.nobs),
        }
    return pd.DataFrame(rows).T[["a", "b", "r2", "p_joint", "n"]]


def compare_forecasts(rv, forecasts: dict[str, object]) -> pd.DataFrame:
    """Score several forecasts of the same target; the self-test ranks known cases with it."""
    rows = []
    for name, h in forecasts.items():
        try:
            table = mincer_zarnowitz(rv, h)
            slope, p_value = table.loc["GLS", "b"], table.loc["GLS", "p_joint"]
        except ValueError:
            # a constant benchmark has no identified regression; the losses still rank it
            slope, p_value = np.nan, np.nan
        rows.append({
            "model": name,
            "qlike": qlike(rv, h),
            "mse": mse(rv, h),
            "r2_variance": r2_variance(rv, h),
            "mz_gls_b": slope,
            "mz_gls_p": p_value,
        })
    return pd.DataFrame(rows).sort_values("qlike").reset_index(drop=True)


# ---- 3. The saved forecasts ----

BENCHMARK = "HAR / har"

FAMILIES = ("Lasso", "RandomForest", "LSTM")

HYBRID_PARENTS = (("Lasso-hybrid / hybrid", "Lasso / full"),
                  ("RF-hybrid / hybrid", "RandomForest / full"))


def load_forecasts(features: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Every saved forecast file, with the label, regime and year of each week."""
    paths = [FORECASTS_LINEAR_PATH, FORECASTS_RF_PATH, FORECASTS_LSTM_PATH]
    missing = [p.name for p in paths if not p.exists()]
    if len(missing) == len(paths):
        require(paths[0], 3)
    forecasts = pd.concat([pd.read_csv(p, parse_dates=["week"]) for p in paths if p.exists()],
                          ignore_index=True)
    forecasts["label"] = forecasts["model"] + " / " + forecasts["feature_set"]
    # the regime label at week t was known before the forecast for t+1 was made
    forecasts["regime"] = features["regime"].reindex(forecasts["week"]).to_numpy()
    forecasts["year"] = forecasts["week"].dt.year
    text = f"forecasts: {forecasts.shape}"
    if missing:
        text = ("WARNING: these forecast files are absent, so their models are not compared: "
                f"{missing}\n{text}")
    return forecasts, text


def balanced(frame: pd.DataFrame) -> pd.DataFrame:
    """The weeks every model shares, so no model is scored on easier weeks than another."""
    counts = frame.groupby("week")["label"].nunique()
    weeks = counts.index[counts == frame["label"].nunique()]
    return frame[frame["week"].isin(weeks)]


def _pivot(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Forecasts with one column per model, and the realised variance of each week."""
    pivot = frame.pivot(index="week", columns="label", values="var_pred")
    actual = frame.drop_duplicates("week").set_index("week")["y_var"].loc[pivot.index]
    return pivot, actual


def _period_frames(forecasts: pd.DataFrame, periods: list[str], balance: bool = True):
    """Yield (period, forecasts of that period), skipping empty ones."""
    for period in periods:
        frame = forecasts[forecasts["split"] == period]
        frame = balanced(frame) if balance else frame
        if not frame.empty:
            yield period, frame


def save_by_period(tables: dict, path: Path) -> None:
    """Write one table for all periods, the period first, so they can be compared in one file."""
    save_csv(pd.concat(tables, names=["period"]).reset_index(level="period"), path, index=False)


# ---- 4. Loss tables ----

def main_table(frame: pd.DataFrame) -> pd.DataFrame:
    """QLIKE, MSE, R² and the comparison with HAR, one row per model."""
    pivot, actual = _pivot(balanced(frame))
    rows = []
    for label in pivot.columns:
        forecast = pivot[label]
        loss = qlike_losses(actual, forecast)
        row = {"label": label, "n_weeks": len(forecast), "qlike": float(loss.mean()),
               "mse_annual_pct2": mse(actual * VARIANCE_TO_ANNUAL_PCT2,
                                      forecast * VARIANCE_TO_ANNUAL_PCT2),
               "r2_variance": r2_variance(actual, forecast)}
        if BENCHMARK in pivot.columns:
            benchmark_loss = qlike_losses(actual, pivot[BENCHMARK])
            row["qlike_vs_har"] = row["qlike"] / float(benchmark_loss.mean())
            row["beats_har_pct"] = 100 * float((loss < benchmark_loss).mean())
            # MSE in %^2 has no natural scale, so it is also given relative to HAR's
            row["mse_vs_har"] = row["mse_annual_pct2"] / mse(
                actual * VARIANCE_TO_ANNUAL_PCT2, pivot[BENCHMARK] * VARIANCE_TO_ANNUAL_PCT2)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("qlike").reset_index(drop=True)


def evaluate_main(forecasts: pd.DataFrame, periods: list[str]) -> dict:
    """The main loss table of every allowed period (saved)."""
    tables = {}
    for period, frame in _period_frames(forecasts, periods, balance=False):
        tables[period] = main_table(frame)
    save_by_period(tables, LOSSES_PATH)
    return tables


def check_saved_losses(forecasts: pd.DataFrame, periods: list[str]) -> str:
    """Recompute the main loss table from the forecast files, apart from main_table."""
    columns = ["n_weeks", "qlike", "mse_annual_pct2", "r2_variance", "qlike_vs_har",
               "beats_har_pct", "mse_vs_har"]
    gaps = []
    saved_tables = period_tables(LOSSES_PATH)
    for period in periods:
        saved = saved_tables[period].set_index("label")
        rows = forecasts[forecasts["split"] == period]
        h = rows.pivot_table(index="week", columns="label", values="var_pred").dropna()
        rv = rows.groupby("week")["y_var"].first().loc[h.index]
        har_loss = qlike_losses(rv, h[BENCHMARK])
        again = pd.DataFrame({label: {
            "n_weeks": len(h), "qlike": qlike(rv, h[label]),
            "mse_annual_pct2": mse(rv * VARIANCE_TO_ANNUAL_PCT2,
                                   h[label] * VARIANCE_TO_ANNUAL_PCT2),
            "r2_variance": r2_variance(rv, h[label]),
            "beats_har_pct": PERCENT * np.mean(qlike_losses(rv, h[label]) < har_loss),
        } for label in h.columns}).T
        again["qlike_vs_har"] = again["qlike"] / again.loc[BENCHMARK, "qlike"]
        again["mse_vs_har"] = again["mse_annual_pct2"] / again.loc[BENCHMARK, "mse_annual_pct2"]
        if set(again.index) != set(saved.index):
            raise AssertionError(f"{period}: the saved table has other models")
        relative = ((again[columns].astype(float) - saved.loc[again.index, columns])
                    / saved.loc[again.index, columns].abs().clip(lower=1e-12))
        gaps.append(float(relative.abs().max().max()))
        if gaps[-1] > 1e-9:
            raise AssertionError(f"{period}: saved losses differ by {gaps[-1]:.1e}")
    return (f"check passed: the saved loss tables reproduce from the forecast files "
            f"(largest relative gap {max(gaps):.1e})")


def save_qlike_floor(tables: dict) -> str:
    """The QLIKE a perfect forecast would still score, next to HAR and the best model (saved)."""
    floor = perfect_forecast_qlike(DAYS_PER_WEEK)
    rows = []
    for period, table in tables.items():
        ranked = table.set_index("label")["qlike"]
        rows.append({"period": period, "n_daily_returns": DAYS_PER_WEEK, "floor_qlike": floor,
                     "har_qlike": ranked[BENCHMARK], "best_model": ranked.idxmin(),
                     "best_qlike": ranked.min(),
                     "floor_share_of_har_pct": PERCENT * floor / ranked[BENCHMARK]})
    return (f"{save_csv(pd.DataFrame(rows), QLIKE_FLOOR_PATH, index=False)}: a perfect forecast "
            f"scores {floor:.4f} with {DAYS_PER_WEEK} daily returns a week")


# ---- 5. Results by volatility regime ----

def regime_tables(forecasts: pd.DataFrame, periods: list[str]) -> dict:
    """QLIKE and number of weeks of every model within each volatility regime (saved)."""
    # the regime is the step 2 label of week t, known when the forecast for t+1 is
    # made (0 is the calmest); weeks are balanced across models as in the main table
    tables = {}
    for period, frame in _period_frames(forecasts, periods):
        rows = [{"label": label, "regime": int(regime), "n_weeks": len(group),
                 "qlike": qlike(group["y_var"], group["var_pred"])}
                for (label, regime), group in frame.groupby(["label", "regime"])]
        tables[period] = pd.DataFrame(rows)
    save_by_period({period: regimes_side_by_side(table) for period, table in tables.items()},
                   REGIME_LOSSES_PATH)
    return tables


def regimes_side_by_side(table: pd.DataFrame) -> pd.DataFrame:
    """The regime QLIKEs with one row per model, so the regimes can be read side by side."""
    wide = table.pivot(index="label", columns="regime", values=["qlike", "n_weeks"])
    regimes = list(wide["qlike"].columns)
    if regimes != list(range(len(REGIME_NAMES))):
        raise AssertionError(f"regimes {regimes} do not match {REGIME_NAMES}")
    weeks = wide["n_weeks"].astype(int).set_axis([f"{name}_weeks" for name in REGIME_NAMES], axis=1)
    return wide["qlike"].set_axis(list(REGIME_NAMES), axis=1).join(weeks).reset_index()


def check_regime_tables(regimes: dict, tables: dict) -> str:
    """Raise unless each model's regime weeks and QLIKEs add back up to the main table."""
    for period, table in regimes.items():
        main = tables[period].set_index("label")
        weeks = table.groupby("label")["n_weeks"].sum().reindex(main.index)
        weighted = (table["n_weeks"] * table["qlike"]).groupby(table["label"]).sum()
        if not (weeks == main["n_weeks"]).all():
            raise AssertionError(f"{period}: the regimes do not cover every week of the main table")
        if not np.allclose(weighted.reindex(main.index) / weeks, main["qlike"], rtol=1e-12):
            raise AssertionError(f"{period}: the regime QLIKEs do not average to the main QLIKE")
    return (f"check passed: the regime tables split the weeks and QLIKE of the main table "
            f"({', '.join(regimes)})")


# ---- 6. Diebold-Mariano and Mincer-Zarnowitz tables ----

def mz_tables(forecasts: pd.DataFrame, periods: list[str]) -> dict:
    """Mincer-Zarnowitz regressions, OLS and GLS, of every model (saved)."""
    tables = {}
    for period, frame in _period_frames(forecasts, periods):
        rows = []
        for label, group in frame.groupby("label"):
            try:
                table = mincer_zarnowitz(group["y_var"], group["var_pred"],
                                         lags=NEWEY_WEST_LAGS)
            except ValueError as problem:
                rows.append({"label": label, "note": str(problem)[:60]})
                continue
            for kind in ("OLS", "GLS"):
                rows.append({"label": label, "estimator": kind, **table.loc[kind].to_dict()})
        tables[period] = pd.DataFrame(rows)
    save_by_period(tables, MZ_REGRESSIONS_PATH)
    return tables


def dm_comparisons(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """The pairs named in the analysis plan, for whichever models exist."""
    labels = set(frame["label"])
    pairs = []
    for family in FAMILIES:
        for richer in ("full", "full_pca", *ADOPTED_FEATURE_SETS):
            a, b = f"{family} / {richer}", f"{family} / base"
            if a in labels and b in labels:
                pairs.append((a, b))
    best = (frame.groupby("label")
            .apply(lambda g: qlike(g["y_var"], g["var_pred"]), include_groups=False)
            .idxmin())
    for benchmark in (BENCHMARK, "GARCH / garch"):
        if benchmark in labels and best != benchmark:
            pairs.append((best, benchmark))
    # the plan asks whether each hybrid beats both of its parents
    for hybrid, parent in HYBRID_PARENTS:
        for other in (parent, "GARCH / garch"):
            if hybrid in labels and other in labels:
                pairs.append((hybrid, other))
    return pairs


def dm_tables(forecasts: pd.DataFrame, periods: list[str]) -> dict:
    """One-sided Diebold-Mariano tests of the planned pairs (saved)."""
    tables = {}
    for period, frame in _period_frames(forecasts, periods):
        pivot, actual = _pivot(frame)
        rows = [{"model": better, "against": worse,
                 **diebold_mariano(actual, pivot[better], pivot[worse], lags=NEWEY_WEST_LAGS)}
                for better, worse in dm_comparisons(frame)]
        tables[period] = pd.DataFrame(rows)
    save_by_period(tables, DM_TESTS_PATH)
    return tables


# ---- 7. Improvement checks on validation ----
# Fixed before the test period was opened (results/analysis_plan_amendment.md). The Lasso
# and the forest keep the settings chosen for their full set, and each variant is scored
# against its own base, on validation only.

IMPROVEMENT_FAMILIES = ("Lasso", "RandomForest")

# the variants that would become a feature set if the rule adopts them
ADOPTABLE = {"a": "rolling", "b": "core"}


def read_tuning() -> pd.DataFrame:
    """The Lasso and random-forest settings step 3 chose on validation, read back from disk."""
    tuning = pd.read_csv(require(TUNING_VALIDATION_PATH, 3))
    return tuning[tuning["model"].isin(["Lasso", "RandomForest"])].reset_index(drop=True)


def rolling_columns(names: list[str]) -> list[str]:
    """The rolling-score columns of some oil features."""
    return [f"{name}_rz" for name in names]


def horizon_target(features: pd.DataFrame,
                   weeks: int = IMPROVEMENT_HORIZON_WEEKS) -> pd.DataFrame:
    """The features with y4_var, the mean variance of weeks t+1 to t+4, and y4, its log."""
    rv = pd.read_csv(require(WEEKLY_PANEL_PATH, 2), parse_dates=["date"],
                     index_col="date")["wti_rv_adj"]
    # the mean over the Fridays t+1..t+4; missing unless all four weeks have a variance
    ahead = rv.rolling(weeks, min_periods=weeks).mean().shift(-weeks).reindex(features.index)
    return features.assign(y4_var=ahead, y4=np.log(ahead))


def _variant(frame: pd.DataFrame, columns: list[str], tuning: pd.DataFrame, model: str,
             tuned_set: str, last_week: str, horizon: int = 1) -> pd.Series:
    """Validation variance forecasts of one variant, indexed by week."""
    target, target_var = ("y", "y_var") if horizon == 1 else ("y4", "y4_var")
    raw, _ = md.walk_forward(frame, "validation", columns, md.chosen_fit(tuning, model, tuned_set),
                             target=target, last_week=last_week, horizon_weeks=horizon)
    out = md.assemble_forecasts(raw, frame, model, tuned_set, target=target,
                                target_var=target_var)
    return out.set_index("week")["var_pred"]


def _compare(variant: str, description: str, family: str, against: str,
             realised: pd.Series, forecast: pd.Series, base: pd.Series) -> dict:
    """QLIKE of a variant and of its base on their common weeks, and the one-sided DM p."""
    both = pd.concat([realised, forecast, base], axis=1, keys=["rv", "h", "base"]).dropna()
    variant_qlike, base_qlike = qlike(both["rv"], both["h"]), qlike(both["rv"], both["base"])
    test = diebold_mariano(both["rv"], both["h"], both["base"], lags=NEWEY_WEST_LAGS)
    return {"variant": variant, "description": description, "family": family,
            "against": against, "n_weeks": len(both), "qlike": variant_qlike,
            "base_qlike": base_qlike, "pct_vs_base": PERCENT * (variant_qlike / base_qlike - 1),
            "dm_p_one_sided": test["p_value_one_sided"],
            "beats_base": bool(variant_qlike < base_qlike)}


def improvements(data: dict, forecasts: pd.DataFrame, tables: dict,
                 tuning: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Variants a-d on validation against their own base, and the rule's verdict (saved)."""
    features, sets, last_week = data["features"], data["sets"], data["last_week"]
    valid = forecasts[forecasts["split"] == "validation"]
    var_pred = valid.pivot(index="week", columns="label", values="var_pred")
    realised = valid.groupby("week")["y_var"].first()
    rows = []

    one_week = {"a": ("all 12 oil features, rolling scores", rolling_columns(OIL_FEATURES)),
                "b": ("core: 3 oil features, rolling scores", rolling_columns(CORE_FEATURES))}
    for family in IMPROVEMENT_FAMILIES:
        base = f"{family} / base"
        for variant, (description, extra) in one_week.items():
            forecast = _variant(features, sets["base"] + extra, tuning, family, "full", last_week)
            rows.append(_compare(variant, description, family, base, realised, forecast,
                                 var_pred[base]))

    # the longer horizon: scored only on weeks whose target ends no later than the
    # one-week target of the last validation week, so no later week is used
    weeks = IMPROVEMENT_HORIZON_WEEKS
    frame = horizon_target(features, weeks)
    last_valid = features.index[features["split"] == "validation"].max()
    scored = frame.index[(frame["split"] == "validation") & (
        frame.index <= last_valid - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK * (weeks - 1)))]
    realised_h = frame.loc[scored, "y4_var"]
    longer = {"c-full": ("full", sets["full"]), "c-core": ("core", sets["core"])}
    for family in IMPROVEMENT_FAMILIES:
        base = _variant(frame, sets["base"], tuning, family, "base", last_week, weeks)
        for variant, (name, columns) in longer.items():
            forecast = _variant(frame, columns, tuning, family, "full", last_week, weeks)
            rows.append(_compare(variant, f"{weeks}-week horizon, {name}", family,
                                 f"{family} / base, {weeks}-week horizon", realised_h,
                                 forecast.loc[forecast.index.isin(scored)], base))

    ranked = tables["validation"].set_index("label")["qlike"]
    best_base = ranked[ranked.index.str.endswith("/ base")].idxmin()
    trio = var_pred[[BENCHMARK, "GARCH / garch", best_base]].dropna()
    rows.append(_compare("d", f"equal-weight average of HAR, GARCH and {best_base}", "average",
                         BENCHMARK, realised, trio.mean(axis=1), trio[BENCHMARK]))

    table = pd.DataFrame(rows)
    # the rule, fixed before the table was seen: a variant passes only if it beats its
    # own base for both the Lasso and the random forest
    two = table[table["family"].isin(IMPROVEMENT_FAMILIES)]
    passed = two.groupby("variant")["beats_base"].agg(
        lambda beats: len(beats) == len(IMPROVEMENT_FAMILIES) and bool(beats.all()))
    table["rule_met"] = table["variant"].map(passed).fillna(False).astype(bool)
    table["adopted"] = table["rule_met"] & table["variant"].isin(ADOPTABLE)
    adopted = sorted(ADOPTABLE[v] for v in table.loc[table["adopted"], "variant"].unique())
    return table, (f"{save_csv(table, IMPROVEMENTS_PATH, index=False)}\n"
                   f"rule met by: {sorted(table.loc[table['rule_met'], 'variant'].unique())}; "
                   f"feature sets adopted: {adopted or 'none'}")


def check_adoption(table: pd.DataFrame) -> str:
    """The feature sets used must be exactly those the improvements table adopts."""
    adopted = {ADOPTABLE[v] for v in table.loc[table["adopted"], "variant"]}
    if adopted != set(ADOPTED_FEATURE_SETS):
        raise AssertionError(f"the table adopts {sorted(adopted)} but config.ADOPTED_FEATURE_SETS "
                             f"is {list(ADOPTED_FEATURE_SETS)}")
    return f"check passed: the feature sets used match the rule's verdict ({sorted(adopted)})"


# ---- 8. Model selection and the headline summary ----

def select_model(tables: dict, period: str = "test") -> tuple[pd.DataFrame | None, str]:
    """Lowest QLIKE on `period`, the simplest model within the tolerance (saved)."""
    if period not in tables:
        return None, f"{period}: gate closed, no model is selected"
    ranked = tables[period].set_index("label")[["qlike"]].copy()
    unranked = [label for label in ranked.index if label not in MODEL_SIMPLICITY]
    if unranked:
        raise AssertionError(f"models missing from MODEL_SIMPLICITY: {unranked}")
    best_qlike = ranked["qlike"].min()
    ranked["gap_to_best_pct"] = PERCENT * (ranked["qlike"] / best_qlike - 1)
    ranked["within_tolerance"] = ranked["qlike"] <= best_qlike * (1 + SELECTION_TOLERANCE)
    ranked["simplicity_rank"] = [MODEL_SIMPLICITY.index(label) for label in ranked.index]
    # among the tied models, the one earliest in MODEL_SIMPLICITY is the simplest
    selected_label = ranked[ranked["within_tolerance"]]["simplicity_rank"].idxmin()
    ranked["selected"] = ranked.index == selected_label
    selection = ranked.sort_values("qlike").reset_index()
    selection.to_csv(SELECTED_MODEL_PATH, index=False)
    text = (f"lowest {period} QLIKE: {selection['label'].iloc[0]} ({best_qlike:.5f})\n"
            f"tied within {SELECTION_TOLERANCE:.0%}: "
            f"{', '.join(selection.loc[selection['within_tolerance'], 'label'])}\n"
            f"selected (simplest of the tied): {selected_label}")
    return selection, text


def summary(tables: dict) -> str:
    """Every headline number of the test and final periods, read from the saved tables."""
    periods = [period for period in ("test", "final") if period in tables]
    if not periods:
        return "test and final: gates closed, nothing to summarise"
    dm_tests = period_tables(DM_TESTS_PATH)
    blocks = []
    for period in periods:
        main = tables[period].set_index("label")
        dm = dm_tests[period]

        def dm_p(model, against):
            """One-sided DM p-value of `model` against `against`; NaN if the pair was not tested."""
            hit = dm[(dm["model"] == model) & (dm["against"] == against)]
            return float(hit["p_value_one_sided"].iloc[0]) if len(hit) else np.nan

        lines = [f"{period} period: {int(main['n_weeks'].iloc[0])} weeks; "
                 "QLIKE, lower is better; one-sided DM p-values against base"]
        n_tests, n_better = 0, 0
        for family in FAMILIES:
            base = f"{family} / base"
            if base not in main.index:
                continue
            parts = [f"base {main.loc[base, 'qlike']:.4f}"]
            for richer in ("full", "full_pca", *ADOPTED_FEATURE_SETS):
                label = f"{family} / {richer}"
                if label in main.index:
                    p = dm_p(label, base)
                    n_tests += 1
                    n_better += int(p < SIGNIFICANCE_LEVEL)
                    parts.append(f"{richer} {main.loc[label, 'qlike']:.4f} (p {p:.3f})")
            lines.append(f"  {family:13s}" + ", ".join(parts))
        lines.append(f"The oil features beat past volatility alone in "
                     f"{'none' if n_better == 0 else n_better} of the {n_tests} comparisons "
                     f"at the {SIGNIFICANCE_LEVEL:.0%} level.")

        best = main["qlike"].idxmin()
        for benchmark in (BENCHMARK, "GARCH / garch"):
            if best != benchmark and benchmark in main.index:
                lines.append(f"Lowest QLIKE, {best} ({main.loc[best, 'qlike']:.4f}), against "
                             f"{benchmark} ({main.loc[benchmark, 'qlike']:.4f}): "
                             f"DM p {dm_p(best, benchmark):.3f}")
        for hybrid, parent in HYBRID_PARENTS:
            if hybrid in main.index:
                lines.append(f"{hybrid}: QLIKE {main.loc[hybrid, 'qlike']:.4f}; DM p against "
                             f"{parent} {dm_p(hybrid, parent):.3f}, against GARCH "
                             f"{dm_p(hybrid, 'GARCH / garch'):.3f}")

        if SELECTED_MODEL_PATH.exists():
            picked = pd.read_csv(SELECTED_MODEL_PATH)
            chosen = picked.loc[picked["selected"], "label"].iloc[0]
            if period == "test":
                lines.append(f"Selected for the final hold-out: {chosen}")
            elif chosen in main.index:
                lines.append(f"Selected model {chosen} on the final hold-out: QLIKE "
                             f"{main.loc[chosen, 'qlike']:.4f} "
                             f"(HAR {main.loc[BENCHMARK, 'qlike']:.4f}, "
                             f"rank {int(main.index.get_loc(chosen)) + 1} of {len(main)})")

        if period == "test" and ROBUSTNESS_PATH.exists():
            robust = pd.read_csv(ROBUSTNESS_PATH)
            lines.append("Robustness, full vs base (QLIKE lower for full? one-sided DM p):")
            for (check, variant), group in robust.groupby(["check", "variant"], sort=False):
                group = group.set_index("model")
                verdicts = []
                for family in ("Lasso", "RandomForest"):
                    full, base = f"{family} / full", f"{family} / base"
                    if full in group.index and base in group.index:
                        lower = group.loc[full, "qlike"] < group.loc[base, "qlike"]
                        verdicts.append(f"{family} {'yes' if lower else 'no'} "
                                        f"(p {group.loc[full, 'dm_p_full_vs_base']:.3f})")
                lines.append(f"  {check:4s} {variant}: " + "; ".join(verdicts))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ---- 9. Robustness checks ----

def garch_from_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """The GARCH forecasts step 3 saved, so the robustness checks do not refit them."""
    rows = forecasts[(forecasts["model"] == "GARCH") & (forecasts["variant"] == "main")
                     & (forecasts["market"] == "wti")]
    return pd.DataFrame({"week": rows["week"].to_numpy(),
                         "garch_log": rows["log_pred"].to_numpy(),
                         "var_pred": rows["var_pred"].to_numpy()})


def _refit_scope(data: dict, tuning: pd.DataFrame, frame: pd.DataFrame, column_sets: dict,
                 variant: str, period: str, market: str = "wti", target: str = "y",
                 target_var: str = "y_var") -> pd.DataFrame:
    """Walk-forward forecasts of the robustness models, except GARCH, on one variant."""
    parts = []
    for label in ROBUSTNESS_MODELS:
        model, set_name = label.split(" / ")
        if model == "GARCH":
            continue
        raw, _ = md.walk_forward(frame, period, column_sets[set_name],
                                 md.chosen_fit(tuning, model, set_name), target=target,
                                 last_week=data["last_week"])
        parts.append(md.assemble_forecasts(raw, frame, model, set_name, variant=variant,
                                           market=market, target=target, target_var=target_var))
    return pd.concat(parts, ignore_index=True)


def _garch_long(garch: pd.DataFrame, frame: pd.DataFrame, variant: str, period: str,
                market: str = "wti", target: str = "y", target_var: str = "y_var") -> pd.DataFrame:
    """GARCH forecasts in the long format, for the period's weeks of `frame`."""
    rows = garch.set_index("week").reindex(frame.index).dropna(subset=["var_pred"])
    rows = rows[frame.loc[rows.index, "split"] == period]
    return pd.DataFrame({
        "variant": variant, "market": market, "week": rows.index,
        "split": period, "model": "GARCH", "feature_set": "garch",
        "log_pred": rows["garch_log"].to_numpy(), "var_pred": rows["var_pred"].to_numpy(),
        "s2": 0.0, "y": frame.loc[rows.index, target].to_numpy(),
        "y_var": frame.loc[rows.index, target_var].to_numpy(),
    })[md.FORECAST_COLUMNS]


def _score(frame: pd.DataFrame, check: str, variant: str, market: str = "wti",
           actual: str = "y_var") -> list[dict]:
    """The main-table losses on the weeks every model shares, and full vs base per family."""
    frame = frame.assign(label=frame["model"] + " / " + frame["feature_set"])
    frame = frame[frame[actual].notna() & (frame[actual] > 0)]
    pivot = frame.pivot(index="week", columns="label", values="var_pred").dropna()
    realised = frame.drop_duplicates("week").set_index("week")[actual].loc[pivot.index]
    har_qlike = qlike(realised, pivot[BENCHMARK])
    rows = []
    for label in ROBUSTNESS_MODELS:
        model_qlike = qlike(realised, pivot[label])
        row = {"check": check, "variant": variant, "market": market, "model": label,
               "n_weeks": len(pivot), "qlike": model_qlike, "qlike_vs_har": model_qlike / har_qlike,
               "mse_annual_pct2": mse(realised * VARIANCE_TO_ANNUAL_PCT2,
                                      pivot[label] * VARIANCE_TO_ANNUAL_PCT2),
               "r2_variance": r2_variance(realised, pivot[label]),
               "dm_p_full_vs_base": np.nan}
        family, set_name = label.split(" / ")
        if set_name == "full" and f"{family} / base" in pivot.columns:
            row["dm_p_full_vs_base"] = diebold_mariano(
                realised, pivot[label], pivot[f"{family} / base"],
                lags=NEWEY_WEST_LAGS)["p_value_one_sided"]
        rows.append(row)
    return rows


def robustness_checks(data: dict, forecasts: pd.DataFrame, tuning: pd.DataFrame,
                      garch: pd.DataFrame, period: str = "test",
                      path=ROBUSTNESS_PATH) -> tuple[pd.DataFrame | None, str]:
    """The plan's five robustness checks and a sixth, for ROBUSTNESS_MODELS (saved)."""
    # tuning holds the Lasso and random-forest settings chosen on validation
    if period not in data["periods"]:
        return None, f"{period}: gate closed, no robustness check run"
    features, sets = data["features"], data["sets"]
    rows = []
    main_scope = forecasts[(forecasts["variant"] == "main") & (forecasts["market"] == "wti")
                           & (forecasts["split"] == period)
                           & forecasts["label"].isin(ROBUSTNESS_MODELS)].copy()
    rows += _score(main_scope, "ref", f"main {period} results")

    # 1. the negative-price episode: the target week of row t is the week after t
    panel = pd.read_csv(WEEKLY_PANEL_PATH, parse_dates=["date"], index_col="date")
    target_week = main_scope["week"] + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    flagged = panel["wti_negative_price_week"].astype(bool)
    if flagged[flagged].index.tolist() != [pd.Timestamp(NEGATIVE_PRICE_WEEK)]:
        raise AssertionError("the negative-price flag does not mark NEGATIVE_PRICE_WEEK alone")
    episode_year = pd.Timestamp(NEGATIVE_PRICE_WEEK).year
    rows += _score(main_scope[target_week != pd.Timestamp(NEGATIVE_PRICE_WEEK)],
                   "1a", "without the negative-price target week")
    rows += _score(main_scope[target_week.dt.year != episode_year],
                   "1b", f"without every target week in {episode_year}")

    # 2. EIA data one week later than reality: rebuild, then refit
    late = ft.build_features(extra_lag_weeks=1)
    late_features = late["features"]
    late_frames = [_refit_scope(data, tuning, late_features, feature_sets(late["n_components"]),
                                "eia_one_week_later", period),
                   _garch_long(garch, late_features, "eia_one_week_later", period)]
    rows += _score(pd.concat(late_frames, ignore_index=True), "2",
                   "EIA data one week later than reality")

    # 3. the FSS proxy: the same forecasts, scored against rv_fss of the target week
    fss_next = panel["wti_rv_fss"].shift(-1)
    rows += _score(main_scope.assign(y_fss=fss_next.reindex(main_scope["week"]).to_numpy()),
                   "3", "scored against the FSS proxy rv_fss", actual="y_fss")

    # 4. Brent: its own HAR inputs, standardised and clipped on training rows like WTI's
    brent_har = [f"brent_{name}" for name in ("har_w", "har_m", "har_q")]
    train_rows = features["split"] == "train"
    brent_scaler, _ = ft.fit_standard_scaler(features, train_rows, columns=brent_har)
    brent_scaled = pd.DataFrame(brent_scaler.transform(features[brent_har]),
                                index=features.index, columns=[f"{c}_z" for c in brent_har])
    brent_clipped, _ = ft.apply_clipping(brent_scaled, ft.fit_clip_limits(brent_scaled, train_rows))
    brent_features = pd.concat([features, brent_clipped], axis=1)
    brent_daily = pd.read_csv(DAILY_RETURNS_PATH, parse_dates=["date"],
                              index_col="date")["brent_ret"]
    brent_garch, _ = md.garch_yearly_forecasts(brent_daily, features.index,
                                               period_years(period, data["last_week"]))
    brent_frames = [_refit_scope(data, tuning, brent_features,
                                 feature_sets(data["n_pca"], prefix="brent_"), "brent", period,
                                 market="brent", target="brent_y", target_var="brent_y_var"),
                    _garch_long(brent_garch, brent_features, "brent", period, market="brent",
                                target="brent_y", target_var="brent_y_var")]
    rows += _score(pd.concat(brent_frames, ignore_index=True), "4", "Brent instead of WTI",
                   market="brent")

    # 5. a longer sample: without Cushing stocks the features exist from 2000
    cushing = [name for name in OIL_FEATURES if name.startswith("cushing")]
    long = ft.build_features(exclude_features=cushing)
    long_features = long["features"]
    long_sets = {"har": sets["har"], "base": sets["base"],
                 "full": sets["base"] + [f"{name}_z" for name in long["oil_features"]]}
    long_frames = [_refit_scope(data, tuning, long_features, long_sets,
                                "longer_sample_no_cushing", period),
                   _garch_long(garch, long_features, "longer_sample_no_cushing", period)]
    rows += _score(pd.concat(long_frames, ignore_index=True), "5",
                   f"sample from {long['sample_start'].date()} without {', '.join(cushing)}")

    # 6. added after the validation results, before any test number: past volatility
    # standardised but NOT clipped, so forecasts can follow a crisis beyond 2004-2014
    har_raw = ["har_w", "har_m", "har_q"]
    har_scaler, _ = ft.fit_standard_scaler(features, train_rows, columns=har_raw)
    unclipped = features.copy()
    unclipped[[f"{name}_z" for name in har_raw]] = har_scaler.transform(features[har_raw])
    # a week counts as clipped if any input moved by more than rounding
    moved = ~np.isclose(unclipped[[f"{n}_z" for n in har_raw]],
                        features[[f"{n}_z" for n in har_raw]], rtol=1e-6, atol=1e-9)
    n_clipped = int(moved.any(axis=1)[(features["split"] == period).to_numpy()].sum())
    unclipped_frames = [_refit_scope(data, tuning, unclipped, sets, "har_inputs_not_clipped",
                                     period),
                        _garch_long(garch, unclipped, "har_inputs_not_clipped", period)]
    rows += _score(pd.concat(unclipped_frames, ignore_index=True), "6",
                   f"HAR inputs not clipped ({n_clipped} {period} weeks had a clipped input)")

    robustness = pd.DataFrame(rows)
    robustness.to_csv(path, index=False)
    text = (f"main sample starts {features.index.min().date()}; check 5 starts "
            f"{long['sample_start'].date()} ({(long_features['split'] == 'train').sum()} training "
            f"rows instead of {(features['split'] == 'train').sum()})")
    return robustness, text


# ---- 10. The backtest ----

def next_week_returns(weekly_log_returns: pd.Series, weeks: pd.DatetimeIndex) -> pd.Series:
    """Simple return of week t+1 on row t: a weight set on Friday t earns the week after."""
    shifted = weekly_log_returns.copy()
    # the return of the Friday seven days after t, moved back onto week t
    shifted.index = shifted.index - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    return np.expm1(shifted.reindex(weeks))


def check_alignment(next_returns: pd.Series, weekly_log_returns: pd.Series,
                    week: pd.Timestamp) -> None:
    """Raise unless the return used for week t is the return of the week after t."""
    following = week + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    if not np.isclose(next_returns.loc[week], np.expm1(weekly_log_returns.loc[following])):
        raise AssertionError(f"week {week.date()} does not earn the return of {following.date()}")
    if np.isclose(next_returns.loc[week], np.expm1(weekly_log_returns.loc[week])):
        raise AssertionError(f"week {week.date()} earns its own return, not the next week's")


def target_volatility(train_log_returns: pd.Series) -> float:
    """WTI's volatility on the training rows: the target cannot depend on later years."""
    return float(np.expm1(train_log_returns).std(ddof=1) * np.sqrt(WEEKS_PER_YEAR))


def rolling_volatility(returns: pd.Series, weeks: int) -> pd.Series:
    """Annualised volatility (decimal) of a strategy over the last `weeks` weeks."""
    return returns.rolling(weeks).std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)


def annual_vol_from_variance(var_pred: pd.Series) -> pd.Series:
    """Annualised volatility (decimal) from a weekly variance forecast."""
    return np.sqrt(WEEKS_PER_YEAR * var_pred)


def vol_target_weights(var_pred: pd.Series, target_vol: float,
                       max_leverage: float) -> pd.Series:
    """Hold less when the forecast volatility is high, capped (Moreira & Muir, 2017)."""
    # target_vol is annualised (decimal); max_leverage is in multiples of capital
    return (target_vol / annual_vol_from_variance(var_pred)).clip(upper=max_leverage)


def mean_variance_weights(var_pred: pd.Series, reference_variance: float,
                          max_leverage: float) -> pd.Series:
    """Lecture 13's Markowitz weight u* = E[r] / (2 lambda Var[r]), capped."""
    # reference_variance: the weekly variance at which the weight is 1
    return (reference_variance / var_pred).clip(upper=max_leverage)


def momentum_signs(weekly_log_returns: pd.Series, weeks: pd.DatetimeIndex,
                   window: int) -> pd.Series:
    """Long after a year of gains, short after losses: sign of the last `window` weeks."""
    past = weekly_log_returns.rolling(window, min_periods=window).sum()
    return np.sign(past.reindex(weeks))


def max_drawdown(net_returns: pd.Series) -> float:
    """Largest fall from a previous peak of wealth: the worst loss an investor saw."""
    wealth = (1 + net_returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def performance(weights: pd.Series, next_returns: pd.Series, target_vol: float,
                costs_bp: tuple[float, ...], rolling_weeks: int) -> dict:
    """Annualised performance of one strategy over one period."""
    # target_vol is annualised (decimal); costs_bp are per unit of turnover;
    # rolling_weeks is the window of the volatility compared with the target
    frame = pd.DataFrame({"w": weights, "r": next_returns}).dropna()
    gross = frame["w"] * frame["r"]
    # the first week's turnover is building the position from zero
    turnover = frame["w"].diff().abs().fillna(frame["w"].abs())
    n = len(frame)

    def sharpe(series):
        """Annualised Sharpe ratio of weekly returns, with a zero risk-free rate."""
        sd = series.std(ddof=1)
        return float(series.mean() / sd * np.sqrt(WEEKS_PER_YEAR)) if sd > 0 else np.nan

    rolling = rolling_volatility(gross, rolling_weeks)
    # costs are charged on every unit of weight traded
    net_sharpes = {f"sharpe_net_{cost:g}bp": sharpe(gross - cost * BASIS_POINT * turnover)
                   for cost in costs_bp}
    return {
        "n_weeks": n,
        "annual_return_pct": PERCENT * float((1 + gross).prod() ** (WEEKS_PER_YEAR / n) - 1),
        "annual_vol_pct": PERCENT * float(gross.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)),
        "sharpe": sharpe(gross),
        "max_drawdown_pct": PERCENT * max_drawdown(gross),
        "avg_weight": float(frame["w"].mean()),
        "avg_turnover": float(turnover.mean()),
        **net_sharpes,
        "vol_gap_pct": PERCENT * float((rolling - target_vol).abs().mean()),
    }


def run_backtest(data: dict, forecasts: pd.DataFrame, tables: dict,
                 periods: list[str] | None = None, selection_period: str = "test",
                 paths=(BACKTEST_PATH, BACKTEST_RETURNS_PATH)) -> tuple[pd.DataFrame | None, str]:
    """Every strategy on the test and final periods (saved)."""
    # "best" models are judged on selection_period, so nothing is picked on the final
    # hold-out; the defaults change only when the code is checked on validation
    if periods is None:
        if "final" not in data["periods"]:
            return None, "final: gate closed; the backtest runs once the final period is open"
        periods = [period for period in ("test", "final") if period in data["periods"]]
    features = data["features"]
    weekly_log = pd.read_csv(require(WEEKLY_PANEL_PATH, 2), parse_dates=["date"],
                             index_col="date")["wti_ret_w"]
    train = features["split"] == "train"
    # the vol target and the Markowitz reference come from the training rows only
    target_vol = target_volatility(features.loc[train, "wti_ret_w"])
    reference_variance = float(np.exp(features.loc[train, "har_w"]).mean())
    turbulent = int(features["regime"].max())

    selection_qlike = tables[selection_period].set_index("label")["qlike"]
    best_base = selection_qlike[selection_qlike.index.str.endswith("/ base")].idxmin()
    best_full = selection_qlike[selection_qlike.index.str.endswith("/ full")].idxmin()
    if selection_period == "test":
        selected_label = pd.read_csv(SELECTED_MODEL_PATH).query("selected")["label"].iloc[0]
    else:
        selected_label = selection_qlike.idxmin()
    forecasters = {"naive (last week)": None, "HAR": BENCHMARK, "GARCH": "GARCH / garch",
                   f"best base ({best_base})": best_base, f"best full ({best_full})": best_full}

    rows, weekly = [], []
    for period in periods:
        weeks = features.index[features["split"] == period]
        next_returns = next_week_returns(weekly_log, weeks)
        check_alignment(next_returns, weekly_log, weeks[len(weeks) // 2])
        var_pred = forecasts[forecasts["split"] == period].pivot(
            index="week", columns="label", values="var_pred")
        # the naive forecast of next week's variance is this week's realised variance
        variances = {name: (np.exp(features.loc[weeks, "har_w"]) if label is None
                            else var_pred[label].reindex(weeks))
                     for name, label in forecasters.items()}
        strategies = {"buy and hold": pd.Series(1.0, index=weeks)}
        for name, variance in variances.items():
            strategies[f"mean-variance (L13), {name}"] = mean_variance_weights(
                variance, reference_variance, BACKTEST_MAX_LEVERAGE)
            strategies[f"vol target, {name}"] = vol_target_weights(
                variance, target_vol, BACKTEST_MAX_LEVERAGE)
        strategies[f"vol-scaled momentum ({selected_label})"] = (
            momentum_signs(weekly_log, weeks, BACKTEST_MOMENTUM_WEEKS)
            * vol_target_weights(var_pred[selected_label].reindex(weeks), target_vol,
                                 BACKTEST_MAX_LEVERAGE))
        strategies["regime risk-off"] = pd.Series(
            np.where(features.loc[weeks, "regime"] == turbulent, 0.0, 1.0), index=weeks)
        for name, weights in strategies.items():
            rows.append({"period": period, "strategy": name,
                         **performance(weights, next_returns, target_vol,
                                       BACKTEST_COSTS_BP, BACKTEST_ROLLING_WEEKS)})
            weekly.append(pd.DataFrame({"period": period, "strategy": name, "week": weeks,
                                        "weight": weights.to_numpy(),
                                        "next_return": next_returns.to_numpy()}))

    result = pd.DataFrame(rows)
    result.to_csv(paths[0], index=False)
    pd.concat(weekly, ignore_index=True).to_csv(paths[1], index=False)
    text = (f"target volatility (training rows): {target_vol:.1%} a year | Markowitz weight 1 "
            f"at a weekly variance of {reference_variance:.2e} | max leverage "
            f"{BACKTEST_MAX_LEVERAGE} | risk-off in regime {turbulent}\n"
            "Caveat: WTI spot stands in for a front-month futures position; roll yield and "
            "financing are ignored; risk-free rate = 0.")
    return result, text


# ---- 11. Reading and naming the results, also for the report ----

EVALUATED = SPLIT_NAMES[1:]


def readable(label: str) -> str:
    """A model label in words, so no reader has to decode names such as 'RF-hybrid / hybrid'."""
    return DISPLAY_NAMES.get(label, label)


def readable_feature(term: str) -> str:
    """A feature or regression term in words; the _z suffix only says it is standardised."""
    name = term.removesuffix("_z")
    return FEATURE_NAMES.get(name, name)


def readable_strategy(name: str) -> str:
    """A backtest strategy in words, naming the model behind 'best base' and 'best full'."""
    # the label in brackets says which model drives the strategy
    label = re.search(r"\(([^()]+ / [^()]+)\)", name)
    rule, _, forecaster = name.partition(", ")
    if not forecaster:
        model = f", {readable(label.group(1))}" if label else ""
        rules = {"buy and hold": "Buy and hold",
                 "regime risk-off": "Out of the market in turbulent weeks"}
        return rules.get(name, "Volatility-scaled momentum" + model)
    rule = {"vol target": "Volatility target"}.get(rule, "Mean-variance")
    if label:
        return f"{rule}, {readable(label.group(1))}"
    return f"{rule}, " + {"naive (last week)": "last week's variance",
                          "GARCH": readable("GARCH / garch")}.get(forecaster, forecaster)


def missing_message(name: str) -> str:
    """Which command writes an output file, and the gate it needs."""
    step, gate = OUTPUTS[name]
    if gate:
        # a gated output needs new forecasts, so step 3 must run again with the gate open
        return (f"{name} is not there yet: set {gate} = True in src/config.py, "
                "then python main.py --from 3")
    return f"{name} is not there yet: python main.py --step {step}"


def read_output(name: str) -> pd.DataFrame | None:
    """A table of results/tables for the report, or None and the command that writes it."""
    path = TABLES_DIR / name
    if not path.exists():
        print(missing_message(name))
        return None
    return pd.read_csv(path)


def show_figure(name: str, width: int = 800):
    """A figure of results/figures for the report, or the command that draws it."""
    from IPython.display import Image

    path = FIGURES_DIR / f"{name}.png"
    if not path.exists():
        print(missing_message(name))
        return None
    return Image(filename=str(path), width=width)


def read_result(path: Path) -> pd.DataFrame:
    """A saved table, with a clear error naming the step that writes it if it is missing."""
    return pd.read_csv(require(path, OUTPUTS[path.relative_to(TABLES_DIR).as_posix()][0]))


def period_tables(path: Path) -> dict:
    """The tables of a file that holds every open period, one per period."""
    return {period: table.drop(columns="period").reset_index(drop=True)
            for period, table in read_result(path).groupby("period", sort=False)}


def read_features() -> pd.DataFrame:
    """The feature table written by step 2."""
    return pd.read_csv(require(FEATURES_PATH, 2), parse_dates=["date", "eia_week"],
                       index_col="date")


def read_forecasts() -> pd.DataFrame:
    """Every saved main WTI forecast, with a `label` column."""
    paths = [FORECASTS_LINEAR_PATH, FORECASTS_RF_PATH, FORECASTS_LSTM_PATH]
    if not any(p.exists() for p in paths):
        require(paths[0], 3)
    forecasts = pd.concat([pd.read_csv(p, parse_dates=["week"]) for p in paths if p.exists()],
                          ignore_index=True)
    forecasts = forecasts[(forecasts["variant"] == "main") & (forecasts["market"] == "wti")]
    return forecasts.assign(label=forecasts["model"] + " / " + forecasts["feature_set"])


# ---- 12. Figures ----

def apply_style() -> None:
    """One matplotlib style for every figure of the project."""
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": plt.cycler(color=FIGURE_COLOURS),
                         "font.size": 10, "legend.frameon": False})


def save_figure(fig, name: str, folder: Path = FIGURES_DIR) -> str:
    """Write one figure in every format the paper uses."""
    folder.mkdir(parents=True, exist_ok=True)
    for fmt in FIGURE_FORMATS:
        # no creation date in the PDF, so an unchanged figure gives an unchanged file
        metadata = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(folder / f"{name}.{fmt}", dpi=FIGURE_DPI, bbox_inches="tight",
                    metadata=metadata)
    return f"saved {name} ({', '.join(FIGURE_FORMATS)})"


def shade_periods(ax, first: pd.Timestamp, last: pd.Timestamp, label: bool = True) -> None:
    """Shade the training, validation, test and final periods between two dates."""
    for split in SPLIT_NAMES:
        lower, upper = split_bounds()[split]
        start = max(pd.Timestamp(lower), first) if lower else first
        end = min(pd.Timestamp(upper), last) if upper else last
        if start < end:
            # a thin edge keeps the white training span visible in the legend
            ax.axvspan(start, end, facecolor=PERIOD_SHADES[split], edgecolor="lightgrey",
                       linewidth=0.5, zorder=0, label=split if label else None)


def plain_log_ticks(ax, minor: bool = False) -> None:
    """Label a log-scale y axis with plain numbers (0.8, 10, 100), not powers of ten."""
    # minor: also label the minor ticks, for an axis spanning about a decade or less
    plain = FuncFormatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_major_formatter(plain)
    if minor:
        ax.yaxis.set_minor_formatter(plain)


def _model_order(tables: dict) -> list[str]:
    """Models ordered by QLIKE in the first period that has a main table."""
    first = next(iter(tables.values()))
    return list(first.sort_values("qlike")["label"])


def fig_volatility(panel: pd.DataFrame, features: pd.DataFrame, folder: Path = FIGURES_DIR):
    """Figure 1: WTI volatility over the sample, to show it is persistent and spiky."""
    first, last = features.index.min(), panel.index.max()
    vol = panel.loc[first:last, "wti_rvol_ann"].dropna()
    negative = panel.index[panel["wti_negative_price_week"] == 1]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    shade_periods(ax, first, last)
    ax.plot(vol.index, vol, linewidth=0.7, color=FIGURE_COLOURS[0])
    ax.scatter(negative, panel.loc[negative, "wti_rvol_ann"], color=FIGURE_COLOURS[1],
               zorder=3, label="week of the negative price")
    ax.set_yscale("log")
    plain_log_ticks(ax)
    ax.set_ylabel("annualised volatility (%, log scale)")
    ax.set_xlabel("date (week ending Friday)")
    ax.set_title("WTI weekly realised volatility")
    ax.legend(loc="upper left", fontsize=8, ncol=len(SPLIT_NAMES) + 1)
    fig.tight_layout()
    return fig, save_figure(fig, "fig1_wti_volatility", folder)


def fig_inventories(features: pd.DataFrame, folder: Path = FIGURES_DIR):
    """Figure 2: crude stocks against their norm, and how far validation left the training range."""
    stocks = read_series("crude_stocks")
    # crude_deviation = level / norm - 1, so the norm follows from the saved feature
    rows = features[["eia_week", "crude_deviation"]]
    level = stocks.reindex(rows["eia_week"]).to_numpy()
    norm = level / (1 + rows["crude_deviation"].to_numpy())
    train = features["split"] == "train"
    low, high = np.percentile(features.loc[train, "crude_deviation"], CLIP_PERCENTILES)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    thousand = 1000  # EIA reports stocks in thousand barrels
    axes[0].plot(rows["eia_week"], level / thousand, linewidth=0.9, label="US crude stocks")
    axes[0].plot(rows["eia_week"], norm / thousand, linewidth=0.9,
                 label=f"seasonal norm (same weeks, previous {SEASONAL_YEARS} years)")
    axes[0].set_ylabel("million barrels")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Crude inventories against their seasonal norm")
    axes[1].axhspan(PERCENT * low, PERCENT * high, color=PERIOD_SHADES["validation"],
                    label=f"training range ({CLIP_PERCENTILES[0]:g}st to "
                          f"{CLIP_PERCENTILES[1]:g}th percentile)")
    axes[1].plot(rows["eia_week"], PERCENT * rows["crude_deviation"], linewidth=0.9,
                 color=FIGURE_COLOURS[2], label="deviation from the norm")
    # the dates that matter for the drift: the scaler and clipping limits stop learning at
    # the first line, and the settings are frozen at the second
    for boundary, text in ((TRAIN_END, "validation starts"), (VALID_END, "test starts")):
        axes[1].axvline(pd.Timestamp(boundary), color="grey", linestyle="--", linewidth=0.8)
        axes[1].annotate(text, (pd.Timestamp(boundary), 0.03), xytext=(4, 0),
                         xycoords=("data", "axes fraction"), textcoords="offset points",
                         fontsize=8, color="dimgrey")
    axes[1].set_ylabel("deviation from norm (%)")
    axes[1].set_xlabel("date (EIA week ending Friday)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig, save_figure(fig, "fig2_inventories", folder)


def fig_harx(harx: pd.DataFrame, folder: Path = FIGURES_DIR):
    """Figure 3: HAR-X coefficients with their intervals, coloured by group of features."""
    table = harx[harx["term"] != "const"].iloc[::-1].reset_index(drop=True)
    names = table["term"].str.removesuffix("_z")
    confidence = 1 - SIGNIFICANCE_LEVEL
    half_width = stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2) * table["newey_west_se"]
    fig, ax = plt.subplots(figsize=(8, 6))
    # one colour per group, so past volatility can be compared with the oil data at a glance
    for (group, members), colour in zip(FEATURE_GROUPS.items(), FIGURE_COLOURS):
        rows = table.index[names.isin(members)]
        ax.errorbar(table["coefficient"][rows], rows, xerr=half_width[rows], fmt="o",
                    color=colour, elinewidth=1.5, markersize=6, label=group)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(table)), [readable_feature(name) for name in names])
    ax.set_xlabel("coefficient (log variance per standard deviation; expiry: 0 or 1)")
    ax.set_title(f"HAR-X in sample up to {VALID_END[:4]}, {confidence:.0%} Newey-West intervals")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig, save_figure(fig, "fig3_harx", folder)


def dm_against_har(forecasts: pd.DataFrame, period: str) -> pd.Series:
    """One-sided DM p-value of each model against HAR, which the saved DM tables do not all hold."""
    frame = balanced(forecasts[forecasts["split"] == period])
    pivot = frame.pivot(index="week", columns="label", values="var_pred")
    actual = frame.drop_duplicates("week").set_index("week")["y_var"].loc[pivot.index]
    return pd.Series({label: diebold_mariano(actual, pivot[label],
                                             pivot[BENCHMARK])["p_value_one_sided"]
                      for label in pivot.columns if label != BENCHMARK})


def fig_qlike_vs_har(tables: dict, forecasts: pd.DataFrame, folder: Path = FIGURES_DIR):
    """Figure 4: QLIKE relative to HAR, one panel per period, coloured by what a model is given."""
    # the QLIKE of a perfect forecast is printed, not drawn, so the axis stays on the models
    order = _model_order(tables)[::-1]
    y = pd.Series(np.arange(len(order)), index=order)
    group_colours = dict(zip(INPUT_GROUPS, (FIGURE_COLOURS[7], *FIGURE_COLOURS[:3])))
    fig, axes = plt.subplots(1, len(tables), figsize=(3.6 * len(tables) + 2.5, 5.2),
                             sharey=True, squeeze=False)
    har_qlikes = []
    for ax, (period, table) in zip(axes[0], tables.items()):
        table = table.set_index("label").reindex(order)
        p_values = dm_against_har(forecasts, period).reindex(order)
        for label, ratio in table["qlike_vs_har"].items():
            group = next(name for name, sets in INPUT_GROUPS.items()
                         if label.split(" / ")[1] in sets)
            # filled only when the gain over HAR is significant (Diebold & Mariano, 1995)
            filled = p_values[label] < SIGNIFICANCE_LEVEL
            ax.scatter(ratio, y[label], s=45, zorder=3, edgecolors=group_colours[group],
                       facecolors=group_colours[group] if filled else "white", linewidths=1.6)
        ax.axvline(1.0, color="black", linewidth=0.8)
        ax.set_yticks(y, [readable(label) for label in order])
        ax.set_title(f"{period} ({int(table['n_weeks'].iloc[0])} weeks)")
        har_qlikes.append(f"{table.loc[BENCHMARK, 'qlike']:.4f} in {period}")
    fig.supxlabel("QLIKE divided by HAR's QLIKE (left of 1 beats HAR)", fontsize=10)
    marker = partial(plt.Line2D, [], [], linestyle="", marker="o", markersize=7)
    handles = [marker(markeredgecolor=colour, markerfacecolor="white", markeredgewidth=1.6,
                      label=group) for group, colour in group_colours.items()]
    handles.append(marker(color="grey", label=f"filled: significantly better than HAR "
                                              f"(one-sided DM p < {SIGNIFICANCE_LEVEL:g})"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8)
    floor = perfect_forecast_qlike(DAYS_PER_WEEK)
    return fig, (f"{save_figure(fig, 'fig4_qlike_vs_har', folder)}\n"
                 f"noise floor: a perfect forecast scored against a proxy built from "
                 f"{DAYS_PER_WEEK} daily returns still has a QLIKE of {floor:.4f}; "
                 f"HAR's is {', '.join(har_qlikes)}")


def fig_full_minus_base(forecasts: pd.DataFrame, tables: dict, folder: Path = FIGURES_DIR):
    """Figure 5: when the oil data helped or hurt, as a cumulative QLIKE difference."""
    # weeks are those every model shares, as in the DM tables, so a line ends a
    # period at n_weeks x that table's mean difference
    frame = pd.concat([balanced(forecasts[forecasts["split"] == p]) for p in tables])
    frame = frame.assign(loss=qlike_losses(frame["y_var"], frame["var_pred"]))
    losses = frame.pivot(index="week", columns="label", values="loss").sort_index()
    # a feature set the amendment adopted is drawn against base as well
    pairs = FIGURE_FULL_VS_BASE + [(f"{family} / {name}", f"{family} / base")
                                   for name in ADOPTED_FEATURE_SETS
                                   for family in ("Lasso", "RandomForest")]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    shade_periods(ax, losses.index.min(), losses.index.max())
    for (full, base), colour in zip(pairs, FIGURE_COLOURS):
        if full in losses and base in losses:
            ax.plot(losses.index, (losses[full] - losses[base]).cumsum(), linewidth=1.2,
                    color=colour, label=readable(full))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("cumulative QLIKE difference\n(no unit; below 0 = the oil data help)")
    ax.set_xlabel("date (week ending Friday)")
    ax.set_title("Cumulative QLIKE of each oil-data model minus the same model "
                 "with past volatility only")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    return fig, save_figure(fig, "fig5_full_minus_base", folder)


def _strategy_style(name: str) -> dict:
    """Colour by forecaster, the same in every panel; buy and hold in black."""
    forecasters = ("HAR", "best base", "best full", "GARCH")
    colour = next((FIGURE_COLOURS[i] for i, f in enumerate(forecasters) if f", {f}" in name),
                  "black")
    # the panel title already names the rule, so the legend names only the forecaster
    words = readable_strategy(name)
    return {"color": colour, "label": words.split(", ", 1)[1] if ", " in name else words}


def fig_backtest(weekly: pd.DataFrame, features: pd.DataFrame, folder: Path = FIGURES_DIR):
    """Figure 6: wealth of each rule on a log scale, and rolling volatility vs the target."""
    # one row of panels per rule, so each forecaster can be compared within a rule
    train = features["split"] == "train"
    target_vol = target_volatility(features.loc[train, "wti_ret_w"])
    keep = weekly["strategy"].str.startswith(FIGURE_BACKTEST_STRATEGIES)
    weekly = weekly[keep].assign(week=pd.to_datetime(weekly.loc[keep, "week"]))
    periods = list(dict.fromkeys(weekly["period"]))
    rows = ["wealth, volatility target", "wealth, mean-variance (Lecture 13)",
            f"{BACKTEST_ROLLING_WEEKS}-week volatility, volatility target"]
    fig, axes = plt.subplots(len(rows), len(periods), figsize=(6 * len(periods), 10),
                             squeeze=False, sharex="col")
    for j, period in enumerate(periods):
        for name, group in weekly[weekly["period"] == period].groupby("strategy", sort=False):
            gross = (group["weight"] * group["next_return"]).set_axis(group["week"]).dropna()
            wealth = (1 + gross).cumprod()
            style = _strategy_style(name)
            if not name.startswith("mean-variance"):
                axes[0][j].plot(wealth.index, wealth, linewidth=1, **style)
                rolling = PERCENT * rolling_volatility(gross, BACKTEST_ROLLING_WEEKS)
                axes[2][j].plot(rolling.index, rolling, linewidth=1, **style)
            if not name.startswith("vol target"):
                axes[1][j].plot(wealth.index, wealth, linewidth=1, **style)
        axes[2][j].axhline(PERCENT * target_vol, color="grey", linestyle=":", linewidth=1.5,
                           label="volatility target")
        for i, title in enumerate(rows):
            axes[i][j].set_title(f"{period}: {title}", fontsize=9)
        for i in (0, 1):
            axes[i][j].set_yscale("log")
            plain_log_ticks(axes[i][j], minor=True)
        axes[-1][j].set_xlabel("date (week ending Friday)")
        axes[-1][j].tick_params(axis="x", rotation=30)
    for i in (0, 1):
        axes[i][0].set_ylabel("wealth before costs\n(start = 1, log scale)")
        axes[i][0].legend(fontsize=7, loc="best")
    axes[2][0].set_ylabel("volatility (% a year)")
    axes[2][0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig, save_figure(fig, "fig6_backtest", folder)


def backtest_figure(features: pd.DataFrame):
    """Figure 6 once the backtest has run; otherwise one line saying why not."""
    if not BACKTEST_PATH.exists():
        return None, (f"skipped fig6_backtest: needs {BACKTEST_PATH.relative_to(ROOT)} "
                      "(final period), which does not exist yet")
    return fig_backtest(pd.read_csv(require(BACKTEST_RETURNS_PATH, 4)), features)


# ---- 13. Tables ----

def tex_cell(value, digits: int = TABLE_DIGITS) -> str:
    """One table cell as LaTeX text: numbers rounded, special characters escaped."""
    if isinstance(value, (float, np.floating)):
        # + 0.0 turns a rounded -0.0 into 0.0
        return "" if np.isnan(value) else f"{round(value, digits) + 0.0:.{digits}f}"
    text = str(value)
    for char in "&%$#_{}":
        text = text.replace(char, "\\" + char)
    return text


def to_tex(frame: pd.DataFrame, caption: str, label: str, by_period: bool = False) -> str:
    """A table as LaTeX with booktabs rules: text left, numbers right."""
    align = "".join("r" if pd.api.types.is_numeric_dtype(frame[c]) else "l" for c in frame)
    rows, previous = [], None
    for row in frame.itertuples(index=False):
        cells = [tex_cell(value) for value in row]
        if by_period:
            # name each period once and draw a rule between periods, so they stay easy to tell apart
            if previous is not None and row[0] != previous:
                rows.append("\\midrule")
            cells[0] = "" if row[0] == previous else cells[0]
            previous = row[0]
        rows.append(" & ".join(cells) + " \\\\")
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{tex_cell(caption)}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(tex_cell(c) for c in frame.columns) + " \\\\", "\\midrule", *rows,
             "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def save_table(frame: pd.DataFrame, name: str, caption: str, by_period: bool = False) -> str:
    """Write one table as LaTeX for the paper; its numbers are in a CSV already."""
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    text = to_tex(frame, caption, f"tab:{name}", by_period)
    (PAPER_TABLES_DIR / f"{name}.tex").write_text(text)
    return f"{name}.tex"


def periods_together(tables: dict, in_words) -> pd.DataFrame:
    """The tables of every period in words, stacked, with the period in the first column."""
    return (pd.concat({period: in_words(table) for period, table in tables.items()},
                      names=["Period"]).reset_index(level="Period"))


def losses_for_paper(table: pd.DataFrame) -> pd.DataFrame:
    """The main loss table in words, with MSE relative to HAR because raw MSE has no scale."""
    return pd.DataFrame({"Model": table["label"].map(readable), "QLIKE": table["qlike"],
                         "QLIKE / HAR": table["qlike_vs_har"], "MSE / HAR": table["mse_vs_har"],
                         "R-squared": table["r2_variance"],
                         "Weeks better than HAR (%)": table["beats_har_pct"]})


def dm_for_paper(table: pd.DataFrame) -> pd.DataFrame:
    """The Diebold-Mariano tests in words."""
    return pd.DataFrame({"Model": table["model"].map(readable),
                         "Against": table["against"].map(readable),
                         "Loss difference": table["mean_loss_difference"],
                         "DM statistic": table["dm_statistic"],
                         "p, one-sided": table["p_value_one_sided"]})


def improvements_for_paper(table: pd.DataFrame) -> pd.DataFrame:
    """The improvement checks of the amendment, in words."""
    # the description of variant d ends with a model label, which is put in words too
    described = table["description"].replace(DISPLAY_NAMES, regex=True)
    return pd.DataFrame({"Variant": table["variant"], "Change tried": described,
                         "Family": table["family"].map(FAMILY_NAMES), "QLIKE": table["qlike"],
                         "QLIKE without it": table["base_qlike"],
                         "Change (%)": table["pct_vs_base"],
                         "DM p, one-sided": table["dm_p_one_sided"]})


def robustness_for_paper(table: pd.DataFrame) -> pd.DataFrame:
    """The robustness checks with one row per model and one column per check."""
    # the DM test of each oil-data model is a row of its own under the QLIKEs, so the
    # reader sees the size of the gap and its significance in the same column
    checks = list(dict.fromkeys(table["check"]))
    qlikes = table.pivot(index="model", columns="check", values="qlike")
    p_values = table.pivot(index="model", columns="check", values="dm_p_full_vs_base")
    qlikes, p_values = qlikes.loc[ROBUSTNESS_MODELS, checks], p_values[checks].dropna()
    qlikes.index = [readable(label) for label in qlikes.index]
    p_values.index = [f"DM p: {FAMILY_NAMES[label.split(' / ')[0]]}, oil data vs none"
                      for label in p_values.index]
    return (pd.concat([qlikes, p_values]).rename(columns={"ref": "Main"})
            .rename_axis("Model").reset_index())


def backtest_for_paper(table: pd.DataFrame) -> pd.DataFrame:
    """The performance of every strategy, in words."""
    dearest = max(BACKTEST_COSTS_BP)
    return pd.DataFrame({"Period": table["period"],
                         "Strategy": table["strategy"].map(readable_strategy),
                         "Return (%)": table["annual_return_pct"],
                         "Volatility (%)": table["annual_vol_pct"], "Sharpe": table["sharpe"],
                         f"Sharpe, {dearest} bp costs": table[f"sharpe_net_{dearest}bp"],
                         "Max drawdown (%)": table["max_drawdown_pct"],
                         "Turnover": table["avg_turnover"]})


def paper_tables() -> str:
    """Write the LaTeX tables of the paper from the saved results and the list of methods."""
    splits = read_result(SAMPLE_SPLITS_PATH).set_axis(
        ["Period", "Weeks", "First week", "Last week"], axis=1)
    losses, dm_tests = period_tables(LOSSES_PATH), period_tables(DM_TESTS_PATH)
    weeks = ", ".join(f"{period} {int(table['n_weeks'].iloc[0])}"
                      for period, table in losses.items())
    saved = [save_table(splits, "sample_splits", "The four periods, by the week a forecast "
                        "is made. One test week has no GARCH forecast (a market holiday on the "
                        "first Friday of 2021), so every model is compared without it."),
             save_table(methods_table(), "methods", "Methods, the code of each and its source."),
             save_table(periods_together(losses, losses_for_paper), "losses",
                        f"Forecast losses by period (weeks: {weeks}); lower QLIKE is better.",
                        by_period=True),
             save_table(periods_together(dm_tests, dm_for_paper), "dm_tests",
                        f"Diebold-Mariano tests on QLIKE by period (weeks: {weeks}); a small p "
                        "means the model beats the one it is tested against.", by_period=True)]
    # these two exist only once their period is open
    if ROBUSTNESS_PATH.exists():
        robust = pd.read_csv(ROBUSTNESS_PATH)
        checks = robust[robust["check"] != "ref"].drop_duplicates("check")
        legend = "; ".join(f"{row.check}: {row.variant}" for row in checks.itertuples())
        # the check descriptions name two code variables, which are put in words
        legend = legend.replace(" rv_fss", "").replace("cushing_change", "Cushing stocks")
        saved.append(save_table(robustness_for_paper(robust), "robustness",
                                f"Robustness of the test-period QLIKE. {legend}."))
    if BACKTEST_PATH.exists():
        saved.append(save_table(backtest_for_paper(pd.read_csv(BACKTEST_PATH)), "backtest",
                                "Backtest of the trading strategies, before costs unless stated.",
                                by_period=True))
    return (f"saved {len(saved)} LaTeX tables in {PAPER_TABLES_DIR.relative_to(ROOT)}: "
            f"{', '.join(saved)}")


# The methods used, each with the code that implements it and its source; methods_table
# fails if a name drifts away from the code.
METHODS = [
    ("OLS regression (the HAR benchmark and HAR-X)", "models.fit_predict_ols", "Lecture 4"),
    ("Lasso (L1 penalty)", "models.make_lasso", "Lecture 4"),
    ("time-ordered train / validation / test split, tuning on validation",
     "models.tune", "Lecture 4"),
    ("MSE and R-squared", "evaluation.mse, evaluation.r2_variance", "Lecture 4"),
    ("standardisation fitted on training rows", "features.fit_standard_scaler", "Lecture 6"),
    ("random forest", "models.make_random_forest", "Lecture 6"),
    ("LSTM with dropout, L2 and early stopping (Keras)", "models.make_lstm", "Lectures 7-8"),
    ("principal component analysis", "features.fit_pca", "Lecture 11"),
    ("Gaussian mixture by EM, BIC", "features.fit_regimes", "Lecture 12"),
    ("mean-variance weight in the backtest", "evaluation.mean_variance_weights", "Lecture 13"),
    ("weekly realised variance from daily returns", "data_loader.weekly_price_vars",
     "Andersen, Bollerslev, Diebold and Labys (2003)"),
    ("HAR model (1-, 4- and 12-week volatility)", "features.build_har_inputs", "Corsi (2009)"),
    ("GARCH(1,1) with Student-t errors", "models.garch_yearly_forecasts", "Bollerslev (1986)"),
    ("QLIKE loss", "evaluation.qlike", "Patton (2011)"),
    ("lognormal mean correction", "models.to_variance", "lognormal distribution"),
    ("Mincer-Zarnowitz regression", "evaluation.mincer_zarnowitz",
     "Mincer and Zarnowitz (1969)"),
    ("Diebold-Mariano test", "evaluation.diebold_mariano", "Diebold and Mariano (1995)"),
    ("Newey-West variance", "evaluation.newey_west_variance", "Newey and West (1987)"),
    ("volatility targeting", "evaluation.vol_target_weights", "Moreira and Muir (2017)"),
]


def methods_table() -> pd.DataFrame:
    """The methods with their code and source, after checking that every function exists."""
    for _, where, _ in METHODS:
        for reference in where.split(", "):
            module, name = reference.split(".")
            if not hasattr(importlib.import_module(f"src.{module}"), name):
                raise AssertionError(f"{reference} named in METHODS does not exist")
    return pd.DataFrame(METHODS, columns=["Method", "Code", "Source"])


def check_outputs() -> str:
    """Raise unless every expected output exists and results/ holds no other file."""
    def files(folder: Path) -> set[str]:
        """The files below a folder, by relative path, without system files such as .DS_Store."""
        return {path.relative_to(folder).as_posix() for path in folder.rglob("*")
                if path.is_file() and not path.name.startswith(".")}

    # a file whose period is still closed is not expected yet
    expected = {name for name, (_, gate) in OUTPUTS.items()
                if gate is None or getattr(config, gate)}
    figures = {f"{name}.{fmt}" for name in expected if "." not in name for fmt in FIGURE_FORMATS}
    tables = {name for name in expected if name.endswith(".csv")}
    latex = {name for name in expected if name.endswith(".tex")}
    unknown = sorted((files(TABLES_DIR) - tables) | (files(FIGURES_DIR) - figures))
    if unknown:
        raise AssertionError(f"results/ holds files that no step writes: {unknown}")
    # other files are allowed in paper/tables/, which also belongs to the paper
    missing = sorted((tables - files(TABLES_DIR)) | (figures - files(FIGURES_DIR))
                     | (latex - files(PAPER_TABLES_DIR)))
    if missing:
        raise AssertionError(f"outputs that were not written: {missing}")
    return (f"check passed: {len(tables)} CSV tables and {len(figures)} figures in results/, "
            f"{len(latex)} LaTeX tables in paper/tables/, and no other file in results/")


# ---- 14. Steps 4 and 5 ----

def check_evaluation_code() -> str:
    """Run the self-test of src/evaluation.py; raises if it fails."""
    result = subprocess.run([sys.executable, "-m", "src.evaluation"],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr[-500:])
    return result.stdout.strip().splitlines()[-1]


def evaluate_forecasts(data: dict) -> tuple[pd.DataFrame, dict]:
    """Load the saved forecasts; write the loss, regime, Mincer-Zarnowitz and DM tables."""
    forecasts, text = load_forecasts(data["features"])
    print(text)
    tables = evaluate_main(forecasts, data["periods"])
    print(check_saved_losses(forecasts, data["periods"]))
    print(save_qlike_floor(tables))
    print(check_regime_tables(regime_tables(forecasts, data["periods"]), tables))
    mz_tables(forecasts, data["periods"])
    dm_tables(forecasts, data["periods"])
    return forecasts, tables


def check_improvements(data: dict, forecasts: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Score the amendment's validation-only variants and apply its decision rule."""
    table, text = improvements(data, forecasts, tables, read_tuning())
    print(text)
    print(check_adoption(table))
    return table


def evaluate_open_periods(data: dict, forecasts: pd.DataFrame, tables: dict) -> None:
    """Model selection and robustness once test is open; the backtest once final is open."""
    print(select_model(tables)[1])
    print(robustness_checks(data, forecasts, read_tuning(), garch_from_forecasts(forecasts))[1])
    print(summary(tables))
    print(check_evaluation_code())
    print(run_backtest(data, forecasts, tables)[1])


def evaluation_summary(tables: dict, improvement_table: pd.DataFrame) -> str:
    """The lowest QLIKE of each open period against HAR, and the improvement verdict."""
    lines = []
    for period, table in tables.items():
        best = table.iloc[0]   # main_table sorts by QLIKE
        lines.append(f"-> {period}: lowest QLIKE {best['label']} ({best['qlike']:.4f}, "
                     f"{PERCENT * (1 - best['qlike_vs_har']):.1f}% below HAR)")
    adopted = sorted(improvement_table.loc[improvement_table["adopted"], "variant"].unique())
    lines.append(f"-> improvement variants adopted: {', '.join(adopted) or 'none'}")
    return "\n".join(lines)


def make_figures() -> None:
    """Draw figures 1 to 5 from the saved files, and figure 6 once the backtest exists."""
    apply_style()
    panel, features = ft.read_panel(), read_features()
    forecasts = read_forecasts()
    losses = period_tables(LOSSES_PATH)
    messages = [
        fig_volatility(panel, features)[1],
        fig_inventories(features)[1],
        fig_harx(read_result(HARX_INSAMPLE_PATH))[1],
        fig_qlike_vs_har(losses, forecasts)[1],
        fig_full_minus_base(forecasts, losses)[1],
        backtest_figure(features)[1],
    ]
    plt.close("all")
    for message in messages:
        print(message)


def make_tables() -> None:
    """Write the LaTeX tables of the paper, then check that every output file is in place."""
    print(paper_tables())
    print(check_outputs())


# ---- 15. The results, printed at the end of main.py ----

def _verdict(change_pct: float, p_value: float) -> str:
    """Whether a lower loss is also significant at SIGNIFICANCE_LEVEL."""
    if change_pct >= 0:
        return "no, higher loss"
    return "yes, significantly" if p_value < SIGNIFICANCE_LEVEL else "lower loss, not significant"


def _model_lines(period: str, table: pd.DataFrame, dm_har: pd.Series,
                 splits: pd.DataFrame) -> list[str]:
    """Each model's QLIKE in one period, its change against HAR and the DM p-value."""
    split = splits.loc[period]
    lines = [f"{period.capitalize()} period, {split['first_week'][:4]}-{split['last_week'][:4]} "
             f"({int(table['n_weeks'].iloc[0])} weeks); QLIKE of next week's variance "
             "forecast, lower is better",
             f"  {'model':48s} {'QLIKE':>7s} {'vs HAR':>8s} {'DM p vs HAR':>12s}"]
    for row in table.itertuples():
        change, p_value = "", ""
        if row.label != BENCHMARK:
            change = f"{PERCENT * (row.qlike_vs_har - 1):+.1f}%"
            p_value = f"{dm_har[row.label]:.3f}"
        lines.append(f"  {readable(row.label):48s} {row.qlike:7.4f} {change:>8s} {p_value:>12s}")
    return lines


def _oil_lines(table: pd.DataFrame, dm_tests: pd.DataFrame) -> list[str]:
    """Each oil-data model against its own family's base: change, DM p-value, verdict."""
    qlike = table.set_index("label")["qlike"]
    lines = ["  Oil data against the same model with past volatility only (one-sided DM test):"]
    for row in dm_tests[dm_tests["against"].str.endswith("/ base")].itertuples():
        change = PERCENT * (qlike[row.model] / qlike[row.against] - 1)
        p_value = row.p_value_one_sided
        lines.append(f"    {readable(row.model):48s} {change:+5.1f}%  p {p_value:.3f}"
                     f"  helps: {_verdict(change, p_value)}")
    return lines


def _harx_count(harx: pd.DataFrame) -> tuple[int, int, str]:
    """How many HAR-X oil coefficients are significant, of how many, and the line saying so."""
    oil = harx[harx["term"].str.removesuffix("_z").isin(OIL_FEATURES)]
    significant = int((oil["p_value"] < SIGNIFICANCE_LEVEL).sum())
    smallest = oil.loc[oil["p_value"].idxmin()]
    return significant, len(oil), (
        f"HAR-X regression in sample up to {VALID_END[:4]}: {significant} of {len(oil)} oil "
        f"coefficients significant at {SIGNIFICANCE_LEVEL:.0%}\n  (Newey-West errors; smallest "
        f"p {smallest['p_value']:.3f}, {readable_feature(smallest['term'])})")


def _improvement_lines(table: pd.DataFrame) -> list[str]:
    """The amendment's improvement checks: each variant's change and whether it was adopted."""
    adopted = sorted(table.loc[table["adopted"], "variant"].unique())
    lines = ["Improvement checks fixed before the test period (validation only): "
             + (f"adopted {', '.join(adopted)}" if adopted else "none adopted")]
    for variant, group in table.groupby("variant", sort=False):
        first = group.iloc[0]
        if first["family"] == "average":
            averaged = readable(first["description"].rsplit(" and ", 1)[1])
            lines += [f"  {variant:6s} average of the HAR, GARCH(1,1) and {averaged} forecasts:",
                      f"         {first['pct_vs_base']:+.1f}% against HAR (DM p "
                      f"{first['dm_p_one_sided']:.3f}); not adopted, the rule adopts feature "
                      "sets only"]
            continue
        changes = ", ".join(f"{FAMILY_NAMES[row.family]} {row.pct_vs_base:+.1f}%"
                            for row in group.itertuples())
        status = "adopted" if group["adopted"].any() else "not adopted"
        lines.append(f"  {variant:6s} {first['description']}: {changes} against base; {status}")
    return lines


def _answer(period: str, table: pd.DataFrame, dm_tests: pd.DataFrame,
            harx_significant: int, harx_total: int, only_validation: bool) -> str:
    """One sentence answering the research question, built from the numbers above."""
    qlike = table.set_index("label")["qlike"]
    tests = dm_tests.set_index(["model", "against"])["p_value_one_sided"]
    lower = [oil for oil, base in FIGURE_FULL_VS_BASE if qlike[oil] < qlike[base]]
    significant = [oil for oil in lower
                   if tests[(oil, dict(FIGURE_FULL_VS_BASE)[oil])] < SIGNIFICANCE_LEVEL]
    verdict = ("Yes" if len(significant) == len(FIGURE_FULL_VS_BASE)
               else "Partly" if significant else "No")
    families = ", ".join(FAMILY_NAMES[oil.split(" / ")[0]] for oil in lower)
    best = qlike.idxmin()
    best_change = PERCENT * (1 - table.set_index("label").loc[best, "qlike_vs_har"])
    return (f"Do weekly oil-market data help forecast WTI volatility? {verdict}, on the "
            f"{period} period{' (the only one open so far)' if only_validation else ''}: they "
            f"lower the forecast loss in {len(lower)} of {len(FIGURE_FULL_VS_BASE)} model "
            f"families{f' ({families})' if lower else ''}, significantly in {len(significant)}, "
            f"and {harx_significant} of {harx_total} HAR-X oil coefficients are significant; "
            f"the lowest QLIKE ({best_change:.1f}% below HAR) comes from {readable(best)}.")


def results_summary() -> str:
    """The headline results, read from the saved tables and forecasts, as printed text."""
    losses, dm_tests = period_tables(LOSSES_PATH), period_tables(DM_TESTS_PATH)
    splits = read_result(SAMPLE_SPLITS_PATH).set_index("period")
    forecasts = read_forecasts()
    lines = ["RESULTS", ""]
    for period, table in losses.items():
        lines += _model_lines(period, table, dm_against_har(forecasts, period), splits)
        lines += _oil_lines(table, dm_tests[period]) + [""]
    harx_significant, harx_total, harx_line = _harx_count(read_result(HARX_INSAMPLE_PATH))
    lines += [harx_line, ""]
    lines += _improvement_lines(read_result(IMPROVEMENTS_PATH)) + [""]
    latest = list(losses)[-1]
    lines.append(textwrap.fill(_answer(latest, losses[latest], dm_tests[latest],
                                       harx_significant, harx_total,
                                       only_validation=list(losses) == ["validation"]), 92))
    closed = [period for period in EVALUATED if period not in losses]
    if closed:
        spans = ", ".join(f"{period} ({splits.loc[period, 'first_week'][:4]}-"
                          f"{splits.loc[period, 'last_week'][:4]})" for period in closed)
        lines += ["", textwrap.fill(f"Still closed: {spans}. To open the test period, set "
                                    "RUN_TEST to True in src/config.py and run python main.py "
                                    "--from 3; setting RUN_FINAL to True opens the final "
                                    "period the same way.", 92)]
    return "\n".join(lines)


# ---- 16. Self-test: python -m src.evaluation ----

def self_test() -> None:
    """Check the losses and tests on simulated data, where the right answer is known."""
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 200)

    # A realistic target: weekly variance built from 5 daily returns, so the
    # proxy is conditionally unbiased but noisy, exactly as in the project.
    n = 4000
    true_variance = np.exp(rng.normal(-5.0, 0.8, n))          # latent weekly variance
    rv = true_variance * rng.chisquare(5, n) / 5              # the proxy, E[rv | h] = h

    print("1. A perfect forecast scores 0 under QLIKE")
    print(f"   qlike(rv, rv) = {qlike(rv, rv):.12f}")
    assert abs(qlike(rv, rv)) < 1e-12

    print("\n2. QLIKE punishes under-prediction more than over-prediction")
    too_low = qlike(rv, rv / 2)      # forecast half the truth
    too_high = qlike(rv, rv * 2)     # forecast twice the truth
    print(f"   forecast = rv / 2 (too low) : {too_low:.6f}")
    print(f"   forecast = rv * 2 (too high): {too_high:.6f}")
    print(f"   under-prediction is {too_low / too_high:.2f} times worse")
    assert too_low > too_high
    # MSE on the variance scale does NOT share this asymmetry in the same way
    print(f"   for comparison, mse too low = {mse(rv, rv / 2):.3e}, "
          f"too high = {mse(rv, rv * 2):.3e}")

    print("\n3. Mincer-Zarnowitz recovers b = 1 for an unbiased forecast")
    table = mincer_zarnowitz(rv, true_variance)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    assert abs(table.loc["OLS", "b"] - 1) < 0.1, "OLS slope should be close to 1"
    assert abs(table.loc["GLS", "b"] - 1) < 0.1, "GLS slope should be close to 1"
    assert table.loc["GLS", "p_joint"] > 0.05, "an unbiased forecast must not be rejected"

    print("\n4. A biased forecast IS rejected (forecast = 0.7 * truth)")
    biased = mincer_zarnowitz(rv, 0.7 * true_variance)
    print(biased.to_string(float_format=lambda x: f"{x:.4f}"))
    assert biased.loc["GLS", "p_joint"] < 0.05

    print("\n5. The lognormal correction removes the downward bias")
    s2 = 0.8 ** 2
    log_forecast = np.log(true_variance) - s2 / 2      # a prediction of the log mean
    median_only = md.to_variance(log_forecast, s2=0.0)    # exp(mu): the median
    corrected = md.to_variance(log_forecast, s2=s2)       # exp(mu + s2/2): the mean
    print(f"   mean of rv                     : {rv.mean():.6f}")
    print(f"   mean forecast without correction: {median_only.mean():.6f}")
    print(f"   mean forecast with correction   : {corrected.mean():.6f}")
    print(f"   qlike without correction: {qlike(rv, median_only):.6f}")
    print(f"   qlike with correction   : {qlike(rv, corrected):.6f}")
    assert qlike(rv, corrected) < qlike(rv, median_only)

    print("\n6. Log-scale input is refused")
    try:
        qlike(rv, np.log(true_variance))
    except ValueError as exc:
        print(f"   ValueError: {str(exc)[:90]}...")
    else:
        raise AssertionError("passing log values should have raised")

    print("\n7. A constant forecast is refused by Mincer-Zarnowitz, not fudged")
    try:
        mincer_zarnowitz(rv, np.full(n, rv.mean()))
    except ValueError as exc:
        print(f"   ValueError: {str(exc)[:95]}...")
    else:
        raise AssertionError("a constant forecast should have raised")

    print("\n8. Ranking several forecasts")
    print(compare_forecasts(rv, {
        "perfect": true_variance,
        "too low (x0.5)": true_variance * 0.5,
        "too high (x2)": true_variance * 2,
        "constant (no MZ)": np.full(n, rv.mean()),
    }).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\n9. The QLIKE floor of a perfect forecast matches the simulation")
    floor = perfect_forecast_qlike(5)
    print(f"   formula {floor:.4f}, simulated {qlike(rv, true_variance):.4f}")
    assert abs(qlike(rv, true_variance) - floor) < 0.02

    print("\n10. MSE and R-squared agree with scikit-learn")
    from sklearn.metrics import mean_squared_error, r2_score

    noisy = true_variance * rng.lognormal(0.0, 0.3, n)
    print(f"   mse {mse(rv, noisy):.6e} vs {mean_squared_error(rv, noisy):.6e}; "
          f"r2 {r2_variance(rv, noisy):.6f} vs {r2_score(rv, noisy):.6f}")
    assert np.isclose(mse(rv, noisy), mean_squared_error(rv, noisy), rtol=1e-12)
    assert np.isclose(r2_variance(rv, noisy), r2_score(rv, noisy), rtol=1e-12)

    print("\n11. Diebold-Mariano rejects a forecast that is worse every week")
    # `better` is within 10% of the truth, `worse` 1.6 to 4.5 times too low
    better = rv * np.exp(0.1 * rng.uniform(-1, 1, n))
    worse = rv * np.exp(-1.0 + 0.5 * rng.uniform(-1, 1, n))
    test = diebold_mariano(rv, better, worse)
    print(f"   statistic {test['dm_statistic']:+.2f}, one-sided p {test['p_value_one_sided']:.2g}")
    assert (qlike_losses(rv, better) < qlike_losses(rv, worse)).all()
    assert test["dm_statistic"] < 0 and test["p_value_one_sided"] < 0.05

    print("\nAll self-checks passed.")


if __name__ == "__main__":
    self_test()
