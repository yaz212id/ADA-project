"""Stage 4: walk-forward forecasts of next week's volatility.

Every model is estimated the same way, so that the comparison between them is
about the model and not about how it was fitted:

* an **expanding window**, re-estimated once per calendar year;
* for year Y the origin is the first Friday of Y, and a row t may be used for
  training only if `t + 7 days <= origin`, so its target week has already
  ended. The seven-day gap matters: the last row of year Y-1 has a target week
  that finishes inside year Y, and using it would leak the future;
* every week of year Y is then predicted with that year's model.

So the 2019 model sees 2004-2018, and the 2025 model sees 2004-2024. Nothing
fitted in stage 3 is refitted here: the scaler, the clipping limits, the PCA and
the regimes stay as they were estimated on the 2004-2014 training rows.

Models are fitted on `log_rv` and their forecasts are converted back to
variances with `evaluation.to_variance`, because stage 4 scores forecasts on the
variance scale.

Written with the help of Claude (Anthropic), which was asked to produce the
walk-forward, benchmark and machine-learning forecasting code for this project
(declared in the paper appendix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (DAYS_PER_CALENDAR_WEEK, DAYS_PER_WEEK, GARCH_DIST,
                     GARCH_MEAN, GARCH_P, GARCH_Q, GARCH_RETURN_SCALE,
                     GARCH_START, NEWEY_WEST_LAGS, RANDOM_STATE,
                     RF_N_ESTIMATORS, period_years)
from .evaluation import to_variance

# The columns every forecast file carries, in this order.
FORECAST_COLUMNS = ["variant", "market", "week", "split", "model", "feature_set",
                    "log_pred", "var_pred", "s2", "y", "y_var"]


# ---------------------------------------------------------------------------
# The walk-forward scheme
# ---------------------------------------------------------------------------

def year_origin(weeks: pd.DatetimeIndex, year: int) -> pd.Timestamp:
    """The first week of a calendar year that the sample contains."""
    in_year = weeks[weeks.year == year]
    if len(in_year) == 0:
        raise ValueError(f"the sample has no week in {year}")
    return in_year.min()


def training_mask(weeks: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    """Rows whose target week has already ended by the origin.

    Row t predicts week t+1, which ends at `t + 7 days`. Requiring that date to
    be on or before the origin is what stops a model from being trained on a
    target it could not yet have observed.
    """
    return (weeks + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)) <= origin


def check_training_rows(weeks: pd.DatetimeIndex, train_mask: np.ndarray,
                        origin: pd.Timestamp, year: int) -> None:
    """Raise if any training row could have seen the forecast year."""
    train_weeks = weeks[train_mask]
    if len(train_weeks) == 0:
        raise ValueError(f"{year}: no training rows before {origin.date()}")
    latest_target_end = train_weeks.max() + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    if latest_target_end > origin:
        raise AssertionError(
            f"{year}: the last training row's target week ends "
            f"{latest_target_end.date()}, after the origin {origin.date()}")
    if (train_weeks.year >= year).any():
        raise AssertionError(f"{year}: a training row lies inside the forecast year")


def walk_forward(features: pd.DataFrame, period: str, columns: list[str],
                 fit_predict, target: str = "y", last_week: str | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every week of `period`, refitting once per calendar year.

    `fit_predict(train, predict, columns, target)` fits on `train` and returns a
    dict with `log_pred` (a Series indexed like `predict`) and `s2`, the variance
    of the model's errors on the log scale. Anything else it returns is collected
    in the second frame, which is how the per-refit diagnostics (Lasso
    coefficients, chosen epochs, out-of-bag scores) come back.

    Returns the forecasts and one diagnostic row per refit.
    """
    weeks = pd.DatetimeIndex(features.index)
    last_week = str(weeks.max().date()) if last_week is None else last_week

    forecasts, diagnostics = [], []
    for year in period_years(period, last_week):
        if not (weeks.year == year).any():
            continue
        origin = year_origin(weeks, year)
        train_mask = training_mask(weeks, origin)
        check_training_rows(weeks, train_mask, origin, year)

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


def assemble_forecasts(raw: pd.DataFrame, features: pd.DataFrame, model: str,
                       feature_set: str, variant: str = "main",
                       market: str = "wti", target: str = "y",
                       target_var: str = "y_var") -> pd.DataFrame:
    """Put a walk-forward result into the long format the forecast files use.

    The log forecast is converted to a variance with the lognormal correction,
    because a model fitted on `log_rv` predicts the median of the variance and
    would otherwise be biased low.
    """
    if raw.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)

    out = raw.copy()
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


# ---------------------------------------------------------------------------
# Residual variance on the log scale, which becomes s2
# ---------------------------------------------------------------------------

def residual_variance(residuals: np.ndarray, n_params: int = 0) -> float:
    """Variance of the residuals, corrected for the parameters fitted.

    Dividing by `n - k` rather than `n` keeps the estimate unbiased; for a Lasso
    only the non-zero coefficients cost a degree of freedom, since the others
    were set to zero rather than estimated.
    """
    residuals = np.asarray(residuals, dtype="float64")
    residuals = residuals[np.isfinite(residuals)]
    denominator = max(len(residuals) - n_params, 1)
    return float(np.sum(residuals ** 2) / denominator)


# ---------------------------------------------------------------------------
# OLS and Lasso (Lecture 4)
# ---------------------------------------------------------------------------

def fit_predict_ols(train, predict, columns, target):
    """Ordinary least squares. With the `har` columns this is the HAR benchmark."""
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(train[columns], train[target])
    residuals = train[target].to_numpy() - model.predict(train[columns])
    return {
        "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
        "s2": residual_variance(residuals, n_params=len(columns) + 1),
        "n_nonzero": len(columns),
    }


def make_lasso(alpha: float):
    """A fit_predict function for Lasso with this penalty.

    The features are already standardised by stage 3, which Lasso needs: the
    penalty treats every coefficient alike, so the inputs must share a scale.
    """
    def fit_predict(train, predict, columns, target):
        from sklearn.linear_model import Lasso

        model = Lasso(alpha=alpha, random_state=RANDOM_STATE, max_iter=50000)
        model.fit(train[columns], train[target])
        residuals = train[target].to_numpy() - model.predict(train[columns])
        n_nonzero = int(np.sum(model.coef_ != 0))
        return {
            "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
            "s2": residual_variance(residuals, n_params=n_nonzero + 1),
            "n_nonzero": n_nonzero,
            "coefficients": dict(zip(columns, model.coef_)),
            "intercept": float(model.intercept_),
        }
    return fit_predict


# ---------------------------------------------------------------------------
# Random forest: bagged trees (Lecture 6)
# ---------------------------------------------------------------------------

def make_random_forest(max_depth, min_samples_leaf: int, max_features: float):
    """A fit_predict function for a random forest with these settings.

    `s2` comes from the out-of-bag residuals rather than the fitted ones: a
    forest fits its training data almost perfectly, so in-sample residuals would
    make the lognormal correction far too small. Each tree leaves out about a
    third of the rows, and those predictions are honest.
    """
    def fit_predict(train, predict, columns, target):
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
            oob_score=True, n_jobs=-1, random_state=RANDOM_STATE)
        model.fit(train[columns], train[target])
        oob_residuals = train[target].to_numpy() - model.oob_prediction_
        return {
            "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
            "s2": residual_variance(oob_residuals),
            "oob_r2": float(model.oob_score_),
        }
    return fit_predict


# ---------------------------------------------------------------------------
# GARCH(1,1) (Bollerslev, 1986) - not a course method
# ---------------------------------------------------------------------------

def garch_yearly_forecasts(daily_returns: pd.Series, weeks: pd.DatetimeIndex,
                           years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly variance forecasts from a GARCH(1,1) refitted once a year.

    Fitted on daily returns in percent, with a zero mean because a daily mean
    return is indistinguishable from zero, and Student-t errors because oil
    returns have much fatter tails than a normal.

    For year Y the model is fitted with `last_obs` set to 1 January of Y, so the
    **parameters** come only from earlier returns. The conditional variance
    recursion still runs over the whole series, which is what makes the forecast
    real time: frozen parameters, updated with the returns actually observed up
    to Friday t. That boundary is the easy thing to get wrong here, so the last
    date in each estimation sample is reported.

    For each Friday the next `DAYS_PER_WEEK` daily variances are summed, giving
    the variance of the following week's return, then divided by the squared
    scale to undo the percent units.
    """
    from arch import arch_model

    returns = daily_returns.dropna().loc[GARCH_START:] * GARCH_RETURN_SCALE
    rows, parameters = [], []
    previous_fit = None

    for year in years:
        cut = pd.Timestamp(f"{year}-01-01")
        model = arch_model(returns, p=GARCH_P, q=GARCH_Q,
                           mean=GARCH_MEAN, dist=GARCH_DIST)
        try:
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
            weekly = float(available.loc[last_day].sum()) / GARCH_RETURN_SCALE ** 2
            rows.append({"week": week, "last_return_used": last_day,
                         "var_pred": weekly})

    forecasts = pd.DataFrame(rows)
    if not forecasts.empty:
        forecasts["garch_log"] = np.log(forecasts["var_pred"])
    return forecasts, pd.DataFrame(parameters)


# ---------------------------------------------------------------------------
# The in-sample HAR-X regression (an economic test, not a forecast)
# ---------------------------------------------------------------------------

def harx_insample(features: pd.DataFrame, columns: list[str],
                  end: str, target: str = "y",
                  lags: int = NEWEY_WEST_LAGS) -> pd.DataFrame:
    """OLS of the target on the full feature set, with Newey-West errors.

    This is not a forecast: it asks whether the oil-market features carry a
    signal at all, over every week up to `end`. Newey-West standard errors allow
    for the overlap and the volatility clustering that ordinary errors ignore,
    which would otherwise make the t-statistics look larger than they are.
    """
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


# ---------------------------------------------------------------------------
# LSTM (Lectures 7-8), learning what HAR misses
# ---------------------------------------------------------------------------

def make_sequences(frame: pd.DataFrame, columns: list[str], look_back: int
                   ) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Turn the feature table into sequences of the last `look_back` weeks.

    The sequence for week t covers weeks t-look_back+1 .. t, so it ends at t and
    never reaches past it. Returns the array and the end week of each sequence,
    which is how a sequence is matched to its target.
    """
    values = frame[columns].to_numpy(dtype="float32")
    weeks = pd.DatetimeIndex(frame.index)
    if len(frame) < look_back:
        return np.empty((0, look_back, len(columns)), dtype="float32"), weeks[:0]

    windows = [values[i - look_back + 1:i + 1] for i in range(look_back - 1, len(frame))]
    return np.stack(windows), weeks[look_back - 1:]


def build_lstm(look_back: int, n_features: int, units: int):
    """One LSTM layer with dropout and an L2 penalty, then a linear output.

    Small on purpose: with a few hundred training sequences a larger network
    would memorise them rather than learn anything that transfers.
    """
    import tensorflow as tf

    from .config import LSTM_DROPOUT, LSTM_L2, LSTM_LEARNING_RATE

    model = tf.keras.Sequential([
        tf.keras.layers.Input((look_back, n_features)),
        tf.keras.layers.LSTM(units, dropout=LSTM_DROPOUT,
                             kernel_regularizer=tf.keras.regularizers.l2(LSTM_L2)),
        tf.keras.layers.Dense(1, activation="linear"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(LSTM_LEARNING_RATE), loss="mse")
    return model


def make_lstm(look_back: int, units: int, history: pd.DataFrame | None = None):
    """A fit_predict function for the LSTM correction to HAR.

    The network does not predict volatility directly. At each refit HAR is
    fitted on the earlier part of the training rows, and the LSTM is given the
    HAR error `e = y - HAR` as its target; the forecast is
    `HAR + LSTM(e)`. Three reasons:

    * the network only has to learn what the linear model misses, which is a far
      easier problem with a few hundred weeks of data;
    * an LSTM's output is bounded by its activations, so on its own it could not
      follow the extreme volatility of a week like April 2020 — the linear HAR
      part can;
    * if there is no signal left to learn, the network predicts about zero and
      the forecast falls back to HAR rather than to noise.

    `history` is the full feature table, needed because a sequence ending in the
    first forecast week reaches back into earlier weeks.
    """
    def fit_predict(train, predict, columns, target):
        import tensorflow as tf
        from sklearn.linear_model import LinearRegression

        from .config import (LSTM_BATCH_SIZE, LSTM_HOLDOUT_SHARE,
                             LSTM_MAX_EPOCHS, LSTM_N_SEEDS, LSTM_PATIENCE)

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

        har = LinearRegression().fit(fit_rows[har_columns], fit_rows[target])

        def har_prediction(rows):
            return pd.Series(har.predict(rows[har_columns]), index=rows.index)

        sequences, end_weeks = make_sequences(frame, columns, look_back)
        position = pd.Series(range(len(end_weeks)), index=end_weeks)

        def inputs_for(rows):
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


# ---------------------------------------------------------------------------
# Tuning on the validation period, and the period gates
# ---------------------------------------------------------------------------

def allowed_periods(run_test: bool, run_final: bool) -> list[str]:
    """The periods the gates in config.py currently allow.

    Validation is always open. The test period and the final hold-out stay shut
    until their gate is switched on, so neither can be looked at by accident
    while the hyperparameters are still being chosen.
    """
    periods = ["validation"]
    if run_test:
        periods.append("test")
    if run_final:
        periods.append("final")
    return periods


def validation_qlike(features: pd.DataFrame, columns: list[str], fit_predict,
                     target: str = "y", target_var: str = "y_var") -> float:
    """QLIKE of a candidate model over the validation period.

    QLIKE is computed on the variance scale, which is the loss stage 4 ranks
    models by; see src/evaluation.py for why the log scale must not be used.
    """
    from .evaluation import qlike

    raw, _ = walk_forward(features, "validation", columns, fit_predict, target=target)
    if raw.empty:
        return float("inf")
    forecasts = assemble_forecasts(raw, features, "candidate", "candidate",
                                   target=target, target_var=target_var)
    return qlike(forecasts["y_var"], forecasts["var_pred"])


def tune(features: pd.DataFrame, columns: list[str], candidates: list[dict],
         build, feature_set: str, model: str, target: str = "y",
         target_var: str = "y_var") -> pd.DataFrame:
    """Score every hyperparameter candidate on validation, lowest QLIKE first.

    `build(**candidate)` returns the fit_predict function for that candidate.
    Only validation is touched: the chosen settings are then frozen for the test
    period and the final hold-out.
    """
    rows = []
    for candidate in candidates:
        fit_predict = build(**candidate)
        rows.append({
            "model": model, "feature_set": feature_set,
            **{k: ("None" if v is None else v) for k, v in candidate.items()},
            "validation_qlike": validation_qlike(features, columns, fit_predict,
                                                 target=target, target_var=target_var),
        })
    table = pd.DataFrame(rows).sort_values("validation_qlike").reset_index(drop=True)
    table["chosen"] = False
    table.loc[0, "chosen"] = True
    return table


def best_candidate(table: pd.DataFrame, keys: list[str]) -> dict:
    """The winning hyperparameters from a tuning table, as a dict."""
    row = table.loc[table["chosen"]].iloc[0]
    chosen = {}
    for key in keys:
        value = row[key]
        chosen[key] = None if value == "None" else value
    return chosen
