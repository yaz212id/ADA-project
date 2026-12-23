"""Forecast next week's variance walk-forward with every model, tuned on validation only.

Step 3 uses this module. Every model is refitted once per calendar year on an expanding
window: for year Y the origin is the first Friday of Y, and a row trains a model only once
its target week has ended. The models are HAR and GARCH(1,1) (the benchmarks), the Lasso,
the random forest, their hybrids with the GARCH forecast, and an LSTM. Step 4 calls the fit
functions again only for the improvement and robustness variants.
"""
from __future__ import annotations

import os
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd

from . import features as ft
from .config import (ADOPTED_FEATURE_SETS, AMENDMENT_PATH, ANALYSIS_PLAN_PATH,
                     DAILY_RETURNS_PATH, DAYS_PER_CALENDAR_WEEK, DAYS_PER_WEEK,
                     FEATURES_PATH, FORECASTS_LINEAR_PATH, FORECASTS_LSTM_PATH,
                     FORECASTS_RF_PATH, GARCH_DIST, GARCH_MEAN, GARCH_P, GARCH_Q,
                     GARCH_RETURN_SCALE, GARCH_START, HARX_INSAMPLE_PATH, LASSO_ALPHAS,
                     LSTM_BATCH_SIZE, LSTM_DROPOUT, LSTM_HOLDOUT_SHARE, LSTM_L2,
                     LSTM_LEARNING_RATE, LSTM_LOOK_BACK, LSTM_MAX_EPOCHS, LSTM_N_SEEDS,
                     LSTM_PATIENCE, LSTM_UNITS, NEWEY_WEST_LAGS, RANDOM_STATE,
                     RF_MAX_DEPTH, RF_MAX_FEATURES, RF_MIN_SAMPLES_LEAF, RF_N_ESTIMATORS,
                     ROOT, RUN_FINAL, RUN_TEST, SPLIT_NAMES, TRAIN_END,
                     TUNING_VALIDATION_PATH, VALID_END, feature_sets, period_years)
from .data_loader import require, save_csv

# keep TensorFlow's start-up notes out of the output (set before it is first imported)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# scikit-learn raises this once per tree from inside RandomForestRegressor's own parallel
# code; it is about how sklearn calls joblib, not about the fit
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")


# ---- 1. Inputs and the analysis plan ----

def load_inputs() -> dict:
    """The feature table, the daily WTI returns, the allowed periods and the feature sets."""
    features = pd.read_csv(require(FEATURES_PATH, 2), parse_dates=["date", "eia_week"],
                           index_col="date")
    daily_returns = pd.read_csv(require(DAILY_RETURNS_PATH, 2), parse_dates=["date"],
                                index_col="date")["wti_ret"]
    # step 2 decided how many components reach the variance target; count them
    n_pca = len([c for c in features.columns if c.startswith("pc") and c[2:].isdigit()])
    return {"features": features, "daily_returns": daily_returns,
            "periods": allowed_periods(RUN_TEST, RUN_FINAL),
            "last_week": str(features.index.max().date()),
            "n_pca": n_pca, "sets": feature_sets(n_pca)}


def describe_inputs(data: dict) -> str:
    """The periods this run may touch and the size of each feature set."""
    sizes = ", ".join(f"{name} {len(columns)}" for name, columns in data["sets"].items())
    return (f"periods this run may touch: {', '.join(data['periods'])}\n"
            f"weeks {data['features'].index.min().date()} to {data['last_week']}; "
            f"columns per feature set: {sizes}")


def check_analysis_plan() -> str:
    """The plan and its amendment must exist; they are only ever read."""
    for path in (ANALYSIS_PLAN_PATH, AMENDMENT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing")
    return "check passed: the analysis plan and its amendment are in results/"


# ---- 2. The walk-forward scheme ----

# The columns every forecast file carries, in this order.
FORECAST_COLUMNS = ["variant", "market", "week", "split", "model", "feature_set",
                    "log_pred", "var_pred", "s2", "y", "y_var"]


def year_origin(weeks: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    """The first week of a calendar year that the sample contains."""
    in_year = weeks[weeks.year == year]
    if len(in_year) == 0:
        raise ValueError(f"the sample has no week in {year}")
    return in_year.min()


def training_mask(weeks: pd.DatetimeIndex, origin: pd.Timestamp,
                  horizon_weeks: int = 1) -> np.ndarray:
    """Rows whose whole target has already ended by the origin."""
    # +7 days per target week: row t's target weeks t+1..t+h must have ended by the origin
    return (weeks + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK * horizon_weeks)) <= origin


def check_training_rows(weeks: pd.DatetimeIndex, train_mask: np.ndarray,
                        origin: pd.Timestamp, year: int, horizon_weeks: int = 1) -> None:
    """Raise if any training row could have seen the forecast year."""
    train_weeks = weeks[train_mask]
    if len(train_weeks) == 0:
        raise ValueError(f"{year}: no training rows before {origin.date()}")
    # same +7-day rule as training_mask, checked again independently
    latest_target_end = train_weeks.max() + pd.Timedelta(
        days=DAYS_PER_CALENDAR_WEEK * horizon_weeks)
    if latest_target_end > origin:
        raise AssertionError(
            f"{year}: the last training row's target week ends "
            f"{latest_target_end.date()}, after the origin {origin.date()}")
    if (train_weeks.year >= year).any():
        raise AssertionError(f"{year}: a training row lies inside the forecast year")


def walk_forward(features: pd.DataFrame, period: str, columns: list[str],
                 fit_predict, target: str = "y", last_week: str | None = None,
                 horizon_weeks: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every week of a period, refitting once per calendar year."""
    # last_week: the last week with a target; horizon_weeks: the weeks the target spans
    weeks = pd.DatetimeIndex(features.index)
    last_week = str(weeks.max().date()) if last_week is None else last_week

    forecasts, diagnostics = [], []
    for year in period_years(period, last_week):
        if not (weeks.year == year).any():
            continue
        origin = year_origin(weeks, year)
        train_mask = training_mask(weeks, origin, horizon_weeks)
        check_training_rows(weeks, train_mask, origin, year, horizon_weeks)

        # expanding window: every earlier week trains, as a forecaster would do in real time
        train = features.loc[train_mask].dropna(subset=columns + [target])
        predict = features.loc[weeks.year == year].dropna(subset=columns)
        if train.empty or predict.empty:
            continue

        result = fit_predict(train, predict, columns, target)
        log_pred = result["log_pred"]
        forecasts.append(pd.DataFrame({
            "week": predict.index,
            "log_pred": log_pred.to_numpy(),
            "s2": result["s2"],
        }))
        diagnostics.append({
            "year": year, "origin": origin.date(),
            "n_train": len(train), "n_predict": len(predict),
            "train_first": train.index.min().date(),
            "train_last": train.index.max().date(),
            "s2": result["s2"],
            **{k: v for k, v in result.items() if k not in ("log_pred", "s2")},
        })

    if not forecasts:
        return pd.DataFrame(columns=["week", "log_pred", "s2"]), pd.DataFrame()
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(diagnostics)


def to_variance(log_pred, s2: float):
    """The variance forecast exp(log_pred + s2/2) from a forecast of log variance."""
    # exp(log_pred) alone is the median of a lognormal and too low on average;
    # s2 is the variance of the log-scale errors, measured without the forecast period
    if s2 < 0:
        raise ValueError("s2 is a variance and cannot be negative")
    if isinstance(log_pred, pd.Series):
        return np.exp(log_pred + s2 / 2)
    return np.exp(np.asarray(log_pred, dtype="float64") + s2 / 2)


def assemble_forecasts(raw: pd.DataFrame, features: pd.DataFrame, model: str,
                       feature_set: str, variant: str = "main",
                       market: str = "wti", target: str = "y",
                       target_var: str = "y_var") -> pd.DataFrame:
    """Put a walk-forward result into the long format of the forecast files."""
    if raw.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)

    out = raw.copy()
    # lognormal correction exp(log_pred + s2/2); s2 varies by refit year, so it is applied here
    out["var_pred"] = to_variance(out["log_pred"].to_numpy(), 0.0) * np.exp(
        out["s2"].to_numpy() / 2)
    out["variant"] = variant
    out["market"] = market
    out["model"] = model
    out["feature_set"] = feature_set
    out["split"] = features.loc[out["week"], "split"].to_numpy()
    out["y"] = features.loc[out["week"], target].to_numpy()
    out["y_var"] = features.loc[out["week"], target_var].to_numpy()
    return out[FORECAST_COLUMNS]


def har_refits(data: dict) -> pd.DataFrame:
    """HAR over the validation years, one row per refit, to check the training boundaries."""
    _, diagnostics = walk_forward(data["features"], "validation", data["sets"]["har"],
                                  fit_predict_ols, last_week=data["last_week"])
    return diagnostics[["year", "origin", "n_train", "n_predict",
                        "train_first", "train_last", "s2"]]


def check_refit_boundaries(diagnostics: pd.DataFrame) -> str:
    """At every refit the newest training target must end by the origin."""
    for _, row in diagnostics.iterrows():
        target_end = pd.Timestamp(row["train_last"]) + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
        if (target_end > pd.Timestamp(row["origin"])
                or pd.Timestamp(row["train_last"]).year >= row["year"]):
            raise AssertionError(f"refit {row['year']} uses a target from the forecast year")
    return ("check passed: at every refit the newest training target ends by the origin, "
            "and no training row lies inside the forecast year")


# ---- 3. Fit functions: OLS, Lasso and random forest ----

def residual_variance(residuals: np.ndarray, n_params: int = 0) -> float:
    """Variance of the log-scale errors, which the lognormal correction needs."""
    residuals = np.asarray(residuals, dtype="float64")
    residuals = residuals[np.isfinite(residuals)]
    denominator = max(len(residuals) - n_params, 1)
    return float(np.sum(residuals ** 2) / denominator)


def fit_predict_ols(train, predict, columns, target):
    """Ordinary least squares (Lecture 4); with the `har` columns this is HAR."""
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(train[columns], train[target])
    residuals = train[target].to_numpy() - model.predict(train[columns])
    return {
        "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
        "s2": residual_variance(residuals, n_params=len(columns) + 1),
        "n_nonzero": len(columns),
    }


def make_lasso(alpha: float):
    """A fit function for the Lasso (Lecture 4), which can drop useless oil features."""
    def fit_predict(train, predict, columns, target):
        """Fit the Lasso on `train` and forecast `predict`."""
        from sklearn.linear_model import Lasso

        model = Lasso(alpha=alpha, random_state=RANDOM_STATE, max_iter=50000)
        model.fit(train[columns], train[target])
        residuals = train[target].to_numpy() - model.predict(train[columns])
        n_nonzero = int(np.sum(model.coef_ != 0))
        return {
            "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
            "s2": residual_variance(residuals, n_params=n_nonzero + 1),
            "n_nonzero": n_nonzero,
        }
    return fit_predict


def make_random_forest(max_depth, min_samples_leaf: int, max_features: float):
    """A fit function for a random forest (Lecture 6), which can find thresholds a line misses."""
    def fit_predict(train, predict, columns, target):
        """Fit the forest on `train` and forecast `predict`."""
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
            oob_score=True, n_jobs=-1, random_state=RANDOM_STATE)
        model.fit(train[columns], train[target])
        oob_residuals = train[target].to_numpy() - model.oob_prediction_
        # trees predicted in parallel are summed in whatever order the threads finish,
        # which moves the last digits; one thread sums them in a fixed order
        model.set_params(n_jobs=1)
        return {
            "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
            "s2": residual_variance(oob_residuals),
            "oob_r2": float(model.oob_score_),
        }
    return fit_predict


# ---- 4. GARCH and the in-sample HAR-X regression ----

def garch_yearly_forecasts(daily_returns: pd.Series, weeks: pd.DatetimeIndex,
                           years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly variance from a GARCH(1,1) on daily returns, refitted yearly (Bollerslev, 1986)."""
    from arch import arch_model

    # returns in percent: the optimiser is unstable on decimal returns
    returns = daily_returns.dropna().loc[GARCH_START:] * GARCH_RETURN_SCALE
    rows, parameters = [], []
    previous_fit = None

    for year in years:
        cut = pd.Timestamp(f"{year}-01-01")
        model = arch_model(returns, p=GARCH_P, q=GARCH_Q,
                           mean=GARCH_MEAN, dist=GARCH_DIST)
        try:
            # parameters from returns before 1 January only; the filter still runs on later returns
            res = model.fit(last_obs=cut, disp="off", show_warning=False)
            converged = bool(res.convergence_flag == 0)
        except Exception:
            res, converged = None, False

        if res is None or not converged:
            # a fit that did not converge must not become a forecast of its own
            if previous_fit is None:
                raise RuntimeError(f"the first GARCH fit ({year}) did not converge")
            res = previous_fit
        else:
            previous_fit = res

        estimation_sample = res.resid.dropna()
        alpha = float(res.params.get("alpha[1]", np.nan))
        beta = float(res.params.get("beta[1]", np.nan))
        parameters.append({
            "year": year,
            "last_obs_used": estimation_sample.index.max().date(),
            "n_obs": int(len(estimation_sample)),
            "omega": float(res.params.get("omega", np.nan)),
            "alpha": alpha, "beta": beta, "persistence": alpha + beta,
            "nu": float(res.params.get("nu", np.nan)),
            "converged": converged,
            "loglikelihood": float(res.loglikelihood),
        })

        year_weeks = weeks[weeks.year == year]
        if len(year_weeks) == 0:
            continue
        # five daily variances ahead with frozen parameters; their sum is next week's variance
        forecast = res.forecast(horizon=DAYS_PER_WEEK, start=year_weeks.min(),
                                reindex=False)
        daily_variance = forecast.variance

        for week in year_weeks:
            # a Friday that was a market holiday has no row of its own, so the
            # last trading day up to it is used instead
            available = daily_variance.loc[:week]
            if available.empty:
                continue
            last_day = available.index.max()
            # divide by 100^2 to go from percent-squared back to decimal variance
            weekly = float(available.loc[last_day].sum()) / GARCH_RETURN_SCALE ** 2
            rows.append({"week": week, "last_return_used": last_day,
                         "var_pred": weekly})

    forecasts = pd.DataFrame(rows)
    if not forecasts.empty:
        forecasts["garch_log"] = np.log(forecasts["var_pred"])
    return forecasts, pd.DataFrame(parameters)


def fit_garch(data: dict) -> tuple[pd.DataFrame, str]:
    """GARCH(1,1) refitted every year from the start; the hybrids train on it."""
    features, periods = data["features"], data["periods"]
    first_year = features.index.min().year
    last_period_year = max(period_years(periods[-1], data["last_week"]))
    years = list(range(first_year, last_period_year + 1))
    garch, params = garch_yearly_forecasts(data["daily_returns"], features.index, years)
    lines = [f"GARCH refits: {years[0]} to {years[-1]} ({len(years)} fits)"]
    if not params["converged"].all():
        failed = params.loc[~params["converged"], "year"].tolist()
        lines.append("WARNING: these GARCH fits did not converge and reuse the previous "
                     f"year's parameters: {failed}")
    else:
        lines.append("every GARCH fit converged.")
    return garch, "\n".join(lines)


def check_garch_week(data: dict, garch: pd.DataFrame) -> str:
    """For one Friday, the last daily return used must not come after it."""
    example_week = garch.loc[garch["week"] >= pd.Timestamp(TRAIN_END), "week"].iloc[0]
    row = garch.loc[garch["week"] == example_week].iloc[0]
    scale = GARCH_RETURN_SCALE
    used = (data["daily_returns"].dropna() * scale).loc[:row["last_return_used"]]
    if pd.Timestamp(row["last_return_used"]) > pd.Timestamp(row["week"]):
        raise AssertionError("the GARCH forecast used a return from after Friday t")
    return (f"check passed: the GARCH forecast made on {pd.Timestamp(row['week']).date()} "
            f"uses returns up to {used.index.max().date()} only")


def garch_frame(garch: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """GARCH forecasts in the long format of the forecast files."""
    # GARCH already forecasts a variance, so it needs no lognormal correction
    rows = garch.set_index("week").reindex(features.index).dropna(subset=["var_pred"])
    return pd.DataFrame({
        "variant": "main", "market": "wti", "week": rows.index,
        "split": features.loc[rows.index, "split"].to_numpy(),
        "model": "GARCH", "feature_set": "garch",
        "log_pred": rows["garch_log"].to_numpy(),
        "var_pred": rows["var_pred"].to_numpy(), "s2": 0.0,
        "y": features.loc[rows.index, "y"].to_numpy(),
        "y_var": features.loc[rows.index, "y_var"].to_numpy(),
    })


def harx_insample(features: pd.DataFrame, columns: list[str],
                  end: str, target: str = "y",
                  lags: int = NEWEY_WEST_LAGS) -> pd.DataFrame:
    """In-sample OLS with Newey-West errors: are the oil signs those of theory?"""
    import statsmodels.api as sm

    sample = features.loc[:end].dropna(subset=columns + [target])
    exog = sm.add_constant(sample[columns])
    fit = sm.OLS(sample[target], exog).fit(cov_type="HAC",
                                           cov_kwds={"maxlags": lags})
    table = pd.DataFrame({
        "coefficient": fit.params,
        "newey_west_se": fit.bse,
        "t_statistic": fit.tvalues,
        "p_value": fit.pvalues,
    })
    table.index.name = "term"
    table.attrs["n_obs"] = int(fit.nobs)
    table.attrs["r_squared"] = float(fit.rsquared)
    table.attrs["sample_end"] = str(sample.index.max().date())
    return table


def fit_harx(data: dict) -> tuple[pd.DataFrame, str]:
    """HAR-X in sample up to the end of validation, Newey-West errors (saved)."""
    harx = harx_insample(data["features"], data["sets"]["full"], end=VALID_END,
                         lags=NEWEY_WEST_LAGS)
    saved = save_csv(harx, HARX_INSAMPLE_PATH)
    return harx.round(4), (f"sample ends {harx.attrs['sample_end']}, n = {harx.attrs['n_obs']}, "
                           f"R-squared = {harx.attrs['r_squared']:.3f}\n{saved}")


# ---- 5. Tuning on validation ----

def allowed_periods(run_test: bool, run_final: bool) -> list[str]:
    """The periods the gates in config.py allow, so no closed period is ever forecast."""
    periods = ["validation"]
    if run_test:
        periods.append("test")
    if run_final:
        periods.append("final")
    return periods


def validation_qlike(features: pd.DataFrame, columns: list[str], fit_predict,
                     target: str = "y", target_var: str = "y_var") -> float:
    """QLIKE of one candidate on validation: the only number that chooses a setting."""
    from .evaluation import qlike

    raw, _ = walk_forward(features, "validation", columns, fit_predict, target=target)
    if raw.empty:
        return float("inf")
    forecasts = assemble_forecasts(raw, features, "candidate", "candidate",
                                   target=target, target_var=target_var)
    return qlike(forecasts["y_var"], forecasts["var_pred"])


def plain(value) -> str:
    """A setting as plain text (0.0316, 5, 1.0, None), never as np.float64(...)."""
    if value is None or value == "None" or (isinstance(value, float) and np.isnan(value)):
        return "None"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    # a float that is a whole number keeps its ".0": max_features=1.0 means every
    # feature, while max_features=1 would mean a single one
    return f"{float(value):.1f}" if float(value).is_integer() else f"{float(value):.3g}"


def settings_text(candidate: dict) -> str:
    """Hyperparameters as 'max_depth=5, min_samples_leaf=10, max_features=0.5'."""
    return ", ".join(f"{key}={plain(value)}" for key, value in candidate.items())


def elapsed(seconds: float) -> str:
    """A duration as '45 s' or '2 min 10 s'."""
    minutes, seconds = divmod(int(round(seconds)), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


FAMILY_TEXT = {"Lasso": "Lasso", "RandomForest": "random forest", "LSTM": "LSTM"}


def read_saved_tuning() -> pd.DataFrame | None:
    """The tuning table of the last full run, which --fast reuses; None if there is none."""
    return pd.read_csv(TUNING_VALIDATION_PATH) if TUNING_VALIDATION_PATH.exists() else None


def _exact(value):
    """A setting in one comparable form: None, or a float (the CSV turns ints into floats)."""
    if value is None or value == "None" or pd.isna(value):
        return None
    return float(value)


def saved_score(saved: pd.DataFrame, model: str, feature_set: str, candidate: dict) -> float:
    """Validation QLIKE of one candidate in the saved tuning table (--fast)."""
    rows = saved[(saved["model"] == model) & (saved["feature_set"] == feature_set)]
    wanted = {key: _exact(value) for key, value in candidate.items()}
    match = [all(_exact(row[key]) == value for key, value in wanted.items())
             for _, row in rows.iterrows()]
    if sum(match) != 1:
        raise ValueError(f"{TUNING_VALIDATION_PATH.name} has no score for {model} / "
                         f"{feature_set} with {settings_text(candidate)}: the grid has "
                         "changed since it was written, so run without --fast")
    return float(rows.loc[match, "validation_qlike"].iloc[0])


def tune(features: pd.DataFrame, columns: list[str], candidates: list[dict],
         build, feature_set: str, model: str, target: str = "y",
         target_var: str = "y_var", saved: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score every hyperparameter candidate on validation, lowest QLIKE first."""
    # build(**candidate) returns a fit function. With saved (--fast), each candidate's
    # score is read from the last full run instead, so the same candidate is chosen
    rows, started = [], time.perf_counter()
    for number, candidate in enumerate(candidates, start=1):
        if saved is None:
            score = validation_qlike(features, columns, build(**candidate),
                                     target=target, target_var=target_var)
            # one line per candidate: the forest and the LSTM take minutes per set
            print(f"  {FAMILY_TEXT[model]}, {feature_set}: {number}/{len(candidates)}  "
                  f"{settings_text(candidate)}  QLIKE {score:.4f}  "
                  f"({elapsed(time.perf_counter() - started)})", flush=True)
        else:
            score = saved_score(saved, model, feature_set, candidate)
        rows.append({
            "model": model, "feature_set": feature_set,
            **{k: ("None" if v is None else v) for k, v in candidate.items()},
            "validation_qlike": score,
        })
    table = pd.DataFrame(rows).sort_values("validation_qlike").reset_index(drop=True)
    table["chosen"] = False
    table.loc[0, "chosen"] = True
    return table


def best_candidate(table: pd.DataFrame, keys: list[str]) -> dict:
    """The chosen hyperparameters of a tuning table."""
    row = table.loc[table["chosen"]].iloc[0]
    chosen = {}
    for key in keys:
        value = row[key]
        chosen[key] = None if value == "None" else value
    return chosen


LASSO_KEYS = ["alpha"]

RF_KEYS = ["max_depth", "min_samples_leaf", "max_features"]

LSTM_KEYS = ["look_back", "units"]


def lasso_candidates() -> list[dict]:
    """The Lasso grid, from keeping every feature to dropping them all."""
    return [{"alpha": alpha} for alpha in LASSO_ALPHAS]


def rf_candidates() -> list[dict]:
    """The random-forest grid, from shallow trees to fully grown ones."""
    return [{"max_depth": depth, "min_samples_leaf": leaf, "max_features": share}
            for depth in RF_MAX_DEPTH for leaf in RF_MIN_SAMPLES_LEAF for share in RF_MAX_FEATURES]


def ml_sets(sets: dict) -> dict:
    """The feature sets of the Lasso and the random forest, and any the amendment adopted."""
    names = ["base", "full", "full_pca", *ADOPTED_FEATURE_SETS]
    return {name: sets[name] for name in names}


def chosen_fit(tuning: pd.DataFrame, model: str, feature_set: str):
    """The fit function with the settings chosen on validation; nothing is retuned."""
    if model == "HAR":
        return fit_predict_ols
    row = tuning[(tuning["model"] == model) & (tuning["feature_set"] == feature_set)
                 & tuning["chosen"]].iloc[0]
    if model == "Lasso":
        return make_lasso(float(row["alpha"]))
    depth = row["max_depth"]
    depth = None if depth is None or depth == "None" or pd.isna(depth) else int(depth)
    return make_random_forest(depth, int(row["min_samples_leaf"]), float(row["max_features"]))


def _tune_sets(data: dict, candidates: list[dict], build, model: str, keys: list[str],
               sets: dict) -> tuple[pd.DataFrame, str]:
    """Tune one family on each feature set, on validation alone."""
    tables, lines = [], []
    for name, columns in sets.items():
        table = tune(data["features"], columns, candidates, build, name, model,
                     saved=data.get("saved_tuning"))
        tables.append(table)
        lines.append(f"chosen for {FAMILY_TEXT[model]}, {name}: "
                     f"{settings_text(best_candidate(table, keys))}  "
                     f"(validation QLIKE {table['validation_qlike'].iloc[0]:.5f})")
    return pd.concat(tables, ignore_index=True), "\n".join(lines)


def save_tuning(lasso_tuning: pd.DataFrame, rf_tuning: pd.DataFrame,
                lstm_tuning: pd.DataFrame) -> str:
    """One tuning table for every family, all chosen on validation alone."""
    tuning = pd.concat([lasso_tuning, rf_tuning, lstm_tuning], ignore_index=True)
    return save_csv(tuning, TUNING_VALIDATION_PATH, index=False)


# ---- 6. Lasso and random forest ----

def tune_lasso(data: dict) -> tuple[pd.DataFrame, str]:
    """Validation QLIKE of every Lasso penalty, for base, full and full_pca."""
    return _tune_sets(data, lasso_candidates(), make_lasso, "Lasso", LASSO_KEYS,
                      ml_sets(data["sets"]))


def linear_forecasts(data: dict, lasso_tuning: pd.DataFrame,
                     garch: pd.DataFrame) -> pd.DataFrame:
    """HAR, GARCH and the tuned Lasso over every allowed period, with no setting changed."""
    features, periods, last_week = data["features"], data["periods"], data["last_week"]
    frames = []
    for period in periods:
        raw, _ = walk_forward(features, period, data["sets"]["har"], fit_predict_ols,
                              last_week=last_week)
        frames.append(assemble_forecasts(raw, features, "HAR", "har"))
    garch_rows = garch_frame(garch, features)
    frames.append(garch_rows[garch_rows["split"].isin(periods)][FORECAST_COLUMNS])
    for name, columns in ml_sets(data["sets"]).items():
        fit = chosen_fit(lasso_tuning, "Lasso", name)
        for period in periods:
            raw, _ = walk_forward(features, period, columns, fit, last_week=last_week)
            frames.append(assemble_forecasts(raw, features, "Lasso", name))
    return pd.concat(frames, ignore_index=True)


def tune_rf(data: dict) -> tuple[pd.DataFrame, str]:
    """Validation QLIKE of every random-forest setting, for base, full and full_pca."""
    candidates = rf_candidates()
    table, text = _tune_sets(data, candidates, make_random_forest, "RandomForest", RF_KEYS,
                             ml_sets(data["sets"]))
    return table, (f"{len(candidates)} candidates per feature set, {RF_N_ESTIMATORS} trees "
                   f"each, {len(ml_sets(data['sets']))} feature sets\n{text}")


def rf_forecasts(data: dict, rf_tuning: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The tuned random forests over every allowed period, and their refits (for oob_table)."""
    features, last_week = data["features"], data["last_week"]
    frames, rf_refits = [], {}
    for name, columns in ml_sets(data["sets"]).items():
        fit = chosen_fit(rf_tuning, "RandomForest", name)
        for period in data["periods"]:
            raw, refits = walk_forward(features, period, columns, fit, last_week=last_week)
            frames.append(assemble_forecasts(raw, features, "RandomForest", name))
            rf_refits[(name, period)] = refits
    return pd.concat(frames, ignore_index=True), rf_refits


def oob_table(rf_refits: dict) -> pd.DataFrame:
    """Out-of-bag R-squared of each validation refit: a check that uses no forecast week."""
    oob = pd.concat([d.assign(feature_set=name) for (name, period), d in rf_refits.items()
                     if period == "validation"])
    return oob.pivot_table(index="year", columns="feature_set", values="oob_r2").round(3)


# ---- 7. Hybrids: the GARCH forecast as an extra feature ----

def add_garch_feature(data: dict, garch: pd.DataFrame) -> tuple[list[str], str]:
    """Add the scaled, clipped GARCH forecast to the features; return the hybrid set."""
    # changes data["features"] in place
    features = data["features"]
    features["garch_log"] = garch.set_index("week")["garch_log"].reindex(features.index)
    # scaled and clipped on training rows only, like the other features (Lecture 6)
    train_mask = features["split"] == "train"
    scaler_params = ft.fit_scaler(features, train_mask, columns=["garch_log"])
    scaled = ft.apply_scaler(features, scaler_params)
    limits = ft.fit_clip_limits(scaled, train_mask)
    clipped, _ = ft.apply_clipping(scaled, limits)
    features["garch_log_z"] = clipped["garch_log_z"]
    hybrid_columns = data["sets"]["full"] + ["garch_log_z"]
    text = (f"{scaler_params.round(4).to_string(index=False)}\n\n"
            f"garch_log is available for {int(features['garch_log'].notna().sum())} "
            f"of {len(features)} weeks\n"
            f"clipped to [{limits['lower'].iloc[0]:.3f}, {limits['upper'].iloc[0]:.3f}] "
            "on the standardised scale\n"
            f"the hybrid feature set has {len(hybrid_columns)} columns")
    return hybrid_columns, text


def tune_hybrids(data: dict, hybrid_columns: list[str], lasso_tuning: pd.DataFrame,
                 rf_tuning: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Tune both hybrids on their parents' grids; their rows follow each family's others."""
    hybrid = {"hybrid": hybrid_columns}
    lasso_hybrid, lasso_text = _tune_sets(data, lasso_candidates(), make_lasso, "Lasso",
                                          LASSO_KEYS, hybrid)
    rf_hybrid, rf_text = _tune_sets(data, rf_candidates(), make_random_forest,
                                    "RandomForest", RF_KEYS, hybrid)
    return (pd.concat([lasso_tuning, lasso_hybrid], ignore_index=True),
            pd.concat([rf_tuning, rf_hybrid], ignore_index=True),
            f"{lasso_text}\n{rf_text}")


def hybrid_forecasts(data: dict, hybrid_columns: list[str], lasso_tuning: pd.DataFrame,
                     rf_tuning: pd.DataFrame, linear: pd.DataFrame, rf: pd.DataFrame,
                     rf_refits: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both hybrids over every allowed period, added to the linear and forest forecasts."""
    # the forest refits are added to rf_refits, for the out-of-bag table
    features, last_week = data["features"], data["last_week"]
    lasso_fit = chosen_fit(lasso_tuning, "Lasso", "hybrid")
    rf_fit = chosen_fit(rf_tuning, "RandomForest", "hybrid")
    lasso_frames, rf_frames = [], []
    for period in data["periods"]:
        raw, _ = walk_forward(features, period, hybrid_columns, lasso_fit,
                              last_week=last_week)
        lasso_frames.append(assemble_forecasts(raw, features, "Lasso-hybrid", "hybrid"))
        raw, refits = walk_forward(features, period, hybrid_columns, rf_fit,
                                   last_week=last_week)
        rf_frames.append(assemble_forecasts(raw, features, "RF-hybrid", "hybrid"))
        rf_refits[("hybrid", period)] = refits
    # appended after the other sets, so each forecast file keeps the same row order
    return (pd.concat([linear, *lasso_frames], ignore_index=True),
            pd.concat([rf, *rf_frames], ignore_index=True))


# ---- 8. The LSTM ----

def make_sequences(frame: pd.DataFrame, columns: list[str], look_back: int
                   ) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """The last `look_back` weeks as one sequence per row, the input shape an LSTM needs."""
    values = frame[columns].to_numpy(dtype="float32")
    weeks = pd.DatetimeIndex(frame.index)
    if len(frame) < look_back:
        return np.empty((0, look_back, len(columns)), dtype="float32"), weeks[:0]

    windows = [values[i - look_back + 1:i + 1] for i in range(look_back - 1, len(frame))]
    return np.stack(windows), weeks[look_back - 1:]


def build_lstm(look_back: int, n_features: int, units: int):
    """One LSTM layer with dropout and an L2 penalty, then a linear output (Lectures 7-8)."""
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Input((look_back, n_features)),
        tf.keras.layers.LSTM(units, dropout=LSTM_DROPOUT,
                             kernel_regularizer=tf.keras.regularizers.l2(LSTM_L2)),
        tf.keras.layers.Dense(1, activation="linear"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(LSTM_LEARNING_RATE), loss="mse")
    return model


def make_lstm(look_back: int, units: int, history: pd.DataFrame | None = None):
    """A fit function for the LSTM that learns a correction to HAR (Lectures 7-8)."""
    # history is the full feature table: a sequence ending in the first forecast week
    # reaches back into earlier weeks
    def fit_predict(train, predict, columns, target):
        """Fit HAR plus the LSTM correction on `train` and forecast `predict`."""
        import tensorflow as tf
        from sklearn.linear_model import LinearRegression

        frame = train if history is None else history
        har_columns = [c for c in columns if c.startswith(("har_", "brent_har_"))]
        if not har_columns:
            raise ValueError("the LSTM correction needs the HAR columns in `columns`")

        # the hold-out is the LATEST fifth of the training rows, so early
        # stopping is judged on the most recent weeks rather than random ones
        n_fit = int(round(len(train) * (1 - LSTM_HOLDOUT_SHARE)))
        fit_rows, holdout_rows = train.iloc[:n_fit], train.iloc[n_fit:]
        if len(holdout_rows) < look_back or len(fit_rows) < look_back:
            raise ValueError("not enough training rows for this look-back")

        # the network only learns what HAR misses: with so few rows it could not learn both
        har = LinearRegression().fit(fit_rows[har_columns], fit_rows[target])

        def har_prediction(rows):
            """HAR forecast for some rows, from the HAR fitted on the earlier rows."""
            return pd.Series(har.predict(rows[har_columns]), index=rows.index)

        sequences, end_weeks = make_sequences(frame, columns, look_back)
        position = pd.Series(range(len(end_weeks)), index=end_weeks)

        def inputs_for(rows):
            """Sequences for the weeks in `rows` that have a full look-back."""
            wanted = position.reindex(rows.index).dropna().astype(int)
            return sequences[wanted.to_numpy()], rows.loc[wanted.index]

        fit_x, fit_rows = inputs_for(fit_rows)
        hold_x, holdout_rows = inputs_for(holdout_rows)
        predict_x, predict_rows = inputs_for(predict)

        fit_error = (fit_rows[target] - har_prediction(fit_rows)).to_numpy("float32")
        hold_error = (holdout_rows[target]
                      - har_prediction(holdout_rows)).to_numpy("float32")

        predictions, holdout_corrections, epochs = [], [], []
        for seed in range(LSTM_N_SEEDS):
            # seeds Python, NumPy and TensorFlow; with deterministic ops reruns are identical
            tf.keras.utils.set_random_seed(seed)
            tf.config.experimental.enable_op_determinism()
            model = build_lstm(look_back, len(columns), units)
            stopping = tf.keras.callbacks.EarlyStopping(
                patience=LSTM_PATIENCE, restore_best_weights=True)
            run = model.fit(fit_x, fit_error, epochs=LSTM_MAX_EPOCHS,
                            batch_size=LSTM_BATCH_SIZE, shuffle=True, verbose=0,
                            validation_data=(hold_x, hold_error),
                            callbacks=[stopping])
            epochs.append(int(np.argmin(run.history["val_loss"])) + 1)
            predictions.append(model.predict(predict_x, verbose=0).ravel())
            holdout_corrections.append(model.predict(hold_x, verbose=0).ravel())
            n_weights = model.count_params()

        # averaging the seeds keeps one lucky or unlucky start from deciding the forecast
        stacked = np.vstack(predictions)
        log_pred = pd.Series(
            har_prediction(predict_rows).to_numpy() + stacked.mean(axis=0),
            index=predict_rows.index)

        # s2 comes from the hold-out, the only rows the network did not fit
        hold_forecast = (har_prediction(holdout_rows).to_numpy()
                         + np.vstack(holdout_corrections).mean(axis=0))

        return {
            "log_pred": log_pred,
            "s2": residual_variance(holdout_rows[target].to_numpy() - hold_forecast),
            "n_weights": int(n_weights),
            "n_fit_sequences": int(len(fit_x)),
            "n_holdout_sequences": int(len(hold_x)),
            "epochs_mean": float(np.mean(epochs)),
            "epochs": epochs,
            "seed_spread": float(np.mean(stacked.std(axis=0))),
        }
    return fit_predict


def lstm_sets(sets: dict) -> dict:
    """base and full_pca: full would give the network 16 inputs for a few hundred sequences."""
    return {"base": sets["base"], "full_pca": sets["full_pca"]}


def lstm_candidates() -> list[dict]:
    """The LSTM grid, small because there are only a few hundred sequences."""
    return [{"look_back": look, "units": units} for look in LSTM_LOOK_BACK for units in LSTM_UNITS]


def lstm_settings() -> str:
    """The LSTM grid and fixed settings as text, so the run log records them."""
    import tensorflow as tf

    # a fresh network is built for every seed, which TensorFlow reports as retracing
    tf.get_logger().setLevel("ERROR")
    return (f"LSTM (tensorflow {tf.__version__}): grid "
            f"{[(c['look_back'], c['units']) for c in lstm_candidates()]}; dropout "
            f"{LSTM_DROPOUT}, L2 {LSTM_L2}, learning rate {LSTM_LEARNING_RATE}, batch "
            f"{LSTM_BATCH_SIZE}, at most {LSTM_MAX_EPOCHS} epochs (patience {LSTM_PATIENCE}), "
            f"{LSTM_N_SEEDS} seeds")


def tune_lstm(data: dict, set_name: str) -> tuple[pd.DataFrame, str]:
    """Validation QLIKE of every LSTM setting for one feature set."""
    build = partial(make_lstm, history=data["features"])
    table = tune(data["features"], lstm_sets(data["sets"])[set_name], lstm_candidates(),
                 build, set_name, "LSTM", saved=data.get("saved_tuning"))
    chosen = best_candidate(table, LSTM_KEYS)
    return table, (f"chosen for LSTM, {set_name}: look-back {plain(chosen['look_back'])} weeks, "
                   f"{plain(chosen['units'])} units  "
                   f"(validation QLIKE {table['validation_qlike'].iloc[0]:.5f})")


def lstm_period(data: dict, lstm_tuning: pd.DataFrame, period: str) -> tuple[list, str]:
    """LSTM forecasts for one period, with the settings chosen on validation."""
    if period not in data["periods"]:
        return [], f"{period}: gate closed, no forecast made"
    features = data["features"]
    frames = []
    for name, columns in lstm_sets(data["sets"]).items():
        row = lstm_tuning[(lstm_tuning["feature_set"] == name) & lstm_tuning["chosen"]].iloc[0]
        look_back, units = int(row["look_back"]), int(row["units"])
        raw, _ = walk_forward(features, period, columns,
                              make_lstm(look_back, units, history=features),
                              last_week=data["last_week"])
        frames.append(assemble_forecasts(raw, features, "LSTM", name))
    return frames, f"{period}: {sum(len(f) for f in frames)} LSTM forecasts"


# ---- 9. Step 3: fit every model and save the forecasts ----

def check_forecasts(forecasts: pd.DataFrame, periods: list[str]) -> str:
    """Every forecast positive and finite, one per model and week, inside the allowed periods."""
    if not (np.isfinite(forecasts["var_pred"]).all() and (forecasts["var_pred"] > 0).all()):
        raise AssertionError("a forecast is not positive and finite")
    duplicated = forecasts.duplicated(
        subset=["variant", "market", "model", "feature_set", "week"]).sum()
    if duplicated:
        raise AssertionError(f"{duplicated} duplicated forecasts")
    if not set(forecasts["split"]) <= set(periods):
        raise AssertionError(f"a forecast lies outside the allowed periods: "
                             f"{set(forecasts['split'])}")
    return "ASSERTIONS PASS: forecasts positive, finite, unique and inside the allowed periods."


def save_forecasts(forecasts: pd.DataFrame, path, periods: list[str]) -> str:
    """Check one forecast file, then write it."""
    return f"{check_forecasts(forecasts, periods)}\n{save_csv(forecasts, path, index=False)}"


def fit_benchmarks(data: dict) -> pd.DataFrame:
    """Check the refit boundaries, fit GARCH and the in-sample HAR-X; return the GARCH forecasts."""
    print(check_refit_boundaries(har_refits(data)))
    garch, text = fit_garch(data)
    print(text)
    print(check_garch_week(data, garch))
    print(fit_harx(data)[1])
    return garch


def fit_lasso_forest_and_hybrids(data: dict, garch: pd.DataFrame
                                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune and fit the Lasso, the forest and both hybrids; save them with HAR and GARCH."""
    lasso_tuning, text = tune_lasso(data)
    print(text)
    linear = linear_forecasts(data, lasso_tuning, garch)
    rf_tuning, text = tune_rf(data)
    print(text)
    rf, rf_refits = rf_forecasts(data, rf_tuning)
    hybrid_columns, text = add_garch_feature(data, garch)
    print(text)
    lasso_tuning, rf_tuning, text = tune_hybrids(data, hybrid_columns, lasso_tuning, rf_tuning)
    print(text)
    linear, rf = hybrid_forecasts(data, hybrid_columns, lasso_tuning, rf_tuning, linear, rf,
                                  rf_refits)
    print(f"random-forest out-of-bag R-squared by validation year:\n{oob_table(rf_refits)}")
    print(save_forecasts(linear, FORECASTS_LINEAR_PATH, data["periods"]))
    print(save_forecasts(rf, FORECASTS_RF_PATH, data["periods"]))
    return lasso_tuning, rf_tuning


def fit_lstm(data: dict) -> pd.DataFrame:
    """Tune the LSTM on validation, forecast every open period and save the forecasts."""
    print(lstm_settings())
    parts = [tune_lstm(data, name) for name in lstm_sets(data["sets"])]
    print("\n".join(text for _, text in parts))
    lstm_tuning = pd.concat([table for table, _ in parts], ignore_index=True)
    frames = []
    for period in SPLIT_NAMES[1:]:
        period_frames, text = lstm_period(data, lstm_tuning, period)
        frames += period_frames
        print(text)
    print(save_forecasts(pd.concat(frames, ignore_index=True), FORECASTS_LSTM_PATH,
                         data["periods"]))
    return lstm_tuning


def forecast_summary() -> str:
    """One line on the forecast files step 3 saved."""
    paths = [FORECASTS_LINEAR_PATH, FORECASTS_RF_PATH, FORECASTS_LSTM_PATH]
    forecasts = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    models = (forecasts["model"] + " / " + forecasts["feature_set"]).nunique()
    return (f"-> {len(forecasts)} weekly forecasts of {models} models saved, for "
            f"{', '.join(forecasts['split'].unique())}")
