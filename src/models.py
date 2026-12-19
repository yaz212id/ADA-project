"""Walk-forward forecasts of next week's volatility.

Used by `notebooks/03_analysis.ipynb`.

Every model is estimated the same way, so a comparison is about the model and
not about how it was fitted:

* an **expanding window**, re-estimated once per calendar year;
* for year Y the origin is the first Friday of Y, and row t may be used for
  training only if `t + 7 days <= origin`, so its target week has ended. The
  7-day gap matters: the last row of year Y-1 has a target week that ends
  inside year Y;
* every week of year Y is predicted with that year's model.

Nothing fitted in `02_prepare_data` (scaler, clipping, PCA, regimes) is
refitted here.

Order in which the pipeline uses the functions:

1. `walk_forward` with `year_origin`, `training_mask`, `check_training_rows`;
2. the fit functions: `fit_predict_ols` (OLS, Lecture 4; with the HAR inputs
   it is the HAR benchmark), `make_lasso` (Lecture 4), `make_random_forest` (bagged trees, Lecture 6), `make_lstm`
   (Lectures 7-8, with `make_sequences` and `build_lstm`);
3. `residual_variance` for each model's `s2`, then `assemble_forecasts`;
4. `garch_yearly_forecasts` (GARCH benchmark) and `harx_insample` (in-sample
   economic test);
5. `allowed_periods`, `validation_qlike`, `tune` and `best_candidate` for the
   period gates and the validation tuning.

HAR and GARCH are benchmarks from the volatility literature, not course
methods, and Newey-West standard errors come from econometrics; the machine-
learning contribution is the Lasso, the random forest and the LSTM.

References
----------
Bollerslev (1986), Journal of Econometrics 31(3), 307-327 (GARCH).
Corsi (2009), Journal of Financial Econometrics 7(2), 174-196 (HAR).
Newey & West (1987), Econometrica 55(3), 703-708.

Written with the help of Claude (Anthropic), which was asked to produce the
walk-forward scheme, the benchmark models (HAR, GARCH), the Lasso, random
forest and LSTM forecasts and the tuning code for this project (declared in
the paper appendix).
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
    """The first week of a calendar year that the sample contains.

    Parameters
    ----------
    weeks : pandas.DatetimeIndex
        Week-ending Fridays of the sample.
    year : int
        Calendar year.

    Returns
    -------
    pandas.Timestamp
        The origin of that year's refit.

    Raises
    ------
    ValueError
        If the sample has no week in that year.
    """
    in_year = weeks[weeks.year == year]
    if len(in_year) == 0:
        raise ValueError(f"the sample has no week in {year}")
    return in_year.min()


def training_mask(weeks: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    """Rows whose target week has already ended by the origin.

    Row t predicts week t+1, which ends at `t + 7 days`; requiring that date to be
    on or before the origin stops a model being trained on an unseen target.

    Parameters
    ----------
    weeks : pandas.DatetimeIndex
        Week-ending Fridays.
    origin : pandas.Timestamp
        First Friday of the forecast year.

    Returns
    -------
    numpy.ndarray of bool
        True for rows that may be used for training.
    """
    # +7 days: row t's target week t+1 must have ended by the origin
    return (weeks + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)) <= origin


def check_training_rows(weeks: pd.DatetimeIndex, train_mask: np.ndarray,
                        origin: pd.Timestamp, year: int) -> None:
    """Raise if any training row could have seen the forecast year.

    Parameters
    ----------
    weeks : pandas.DatetimeIndex
        Week-ending Fridays.
    train_mask : numpy.ndarray of bool
        Output of `training_mask`.
    origin : pandas.Timestamp
        First Friday of the forecast year.
    year : int
        Forecast year.

    Raises
    ------
    ValueError
        If there are no training rows.
    AssertionError
        If the newest training target ends after the origin, or a training row
        lies inside the forecast year.
    """
    train_weeks = weeks[train_mask]
    if len(train_weeks) == 0:
        raise ValueError(f"{year}: no training rows before {origin.date()}")
    # same +7-day rule as training_mask, checked again independently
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
    """Forecast every week of a period, refitting once per calendar year.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table indexed by week-ending Friday, with a `split` column.
    period : str
        "validation", "test" or "final".
    columns : list of str
        Model inputs (standardised features, PCA scores, flags).
    fit_predict : callable
        `fit_predict(train, predict, columns, target)` returning a dict with
        `log_pred` (Series, log scale, indexed like `predict`) and `s2` (float,
        log-scale error variance); other keys are kept as diagnostics.
    target : str
        Target column, log scale.
    last_week : str, optional
        Last week with a target; closes the open-ended final period.

    Returns
    -------
    forecasts : pandas.DataFrame
        Columns `week`, `log_pred` (log scale), `s2`.
    diagnostics : pandas.DataFrame
        One row per refit: year, origin, training rows and dates, `s2`, and any
        extra keys from `fit_predict`.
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
    """Put a walk-forward result into the long format of the forecast files.

    The log forecast becomes a variance with the lognormal correction
    `exp(log_pred + s2/2)`; without it the forecast is the median and too low.

    Parameters
    ----------
    raw : pandas.DataFrame
        Output of `walk_forward`.
    features : pandas.DataFrame
        Feature table, for `split` and the realised target.
    model, feature_set : str
        Labels stored in the file.
    variant, market : str
        Robustness variant and market (default "main", "wti").
    target, target_var : str
        Realised target columns, log scale and variance scale.

    Returns
    -------
    pandas.DataFrame
        Columns `FORECAST_COLUMNS`: variant, market, week, split, model,
        feature_set, log_pred (log scale), var_pred (weekly variance), s2, y (log
        scale), y_var (weekly variance).
    """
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


# ---------------------------------------------------------------------------
# Residual variance on the log scale, which becomes s2
# ---------------------------------------------------------------------------

def residual_variance(residuals: np.ndarray, n_params: int = 0) -> float:
    """Variance of the residuals, corrected for the parameters fitted.

    Dividing by `n - k` keeps the estimate unbiased; for a Lasso only the
    non-zero coefficients and the intercept count, since the others were set to
    zero rather than estimated.

    Parameters
    ----------
    residuals : array-like
        Residuals on the log scale; non-finite values are ignored.
    n_params : int
        Number of parameters estimated.

    Returns
    -------
    float
        The log-scale error variance `s2`.
    """
    residuals = np.asarray(residuals, dtype="float64")
    residuals = residuals[np.isfinite(residuals)]
    denominator = max(len(residuals) - n_params, 1)
    return float(np.sum(residuals ** 2) / denominator)


# ---------------------------------------------------------------------------
# OLS and Lasso (Lecture 4)
# ---------------------------------------------------------------------------

def fit_predict_ols(train, predict, columns, target):
    """Ordinary least squares (Lecture 4); with the `har` columns this is HAR.

    HAR itself (Corsi, 2009) is a benchmark from the volatility literature, not a
    course method: it is OLS on past 1-, 4- and 12-week volatility.

    Parameters
    ----------
    train, predict : pandas.DataFrame
        Training rows and rows to forecast.
    columns : list of str
        Inputs.
    target : str
        Target column, log scale.

    Returns
    -------
    dict
        `log_pred` (Series, log scale), `s2` (training residual variance with a
        degrees-of-freedom correction), `n_nonzero`.
    """
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(train[columns], train[target])
    residuals = train[target].to_numpy() - model.predict(train[columns])
    return {
        "log_pred": pd.Series(model.predict(predict[columns]), index=predict.index),
        "s2": residual_variance(residuals, n_params=len(columns) + 1),
        "n_nonzero": len(columns),
    }


def make_lasso(alpha: float):
    """A fit function for Lasso (Lecture 4) with a given penalty.

    The features are standardised in `02_prepare_data`, which Lasso needs: the
    penalty treats every coefficient alike.

    Parameters
    ----------
    alpha : float
        Penalty strength.

    Returns
    -------
    callable
        A `fit_predict(train, predict, columns, target)` for `walk_forward`.
    """
    def fit_predict(train, predict, columns, target):
        """Fit the Lasso on `train` and forecast `predict`.

        Parameters
        ----------
        train, predict : pandas.DataFrame
            Training rows and rows to forecast.
        columns : list of str
            Inputs (standardised).
        target : str
            Target column, log scale.

        Returns
        -------
        dict
            `log_pred` (log scale), `s2` (training residual variance, counting the
            non-zero coefficients and the intercept), `n_nonzero`, `coefficients`,
            `intercept`.
        """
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
    """A fit function for a random forest (bagged trees, Lecture 6).

    `s2` comes from the out-of-bag residuals: a forest fits its training rows
    almost perfectly, so in-sample residuals would make the lognormal correction
    far too small.

    Parameters
    ----------
    max_depth : int or None
        Tree depth; None grows until the leaves are pure.
    min_samples_leaf : int
        Smallest leaf.
    max_features : float
        Share of features offered at each split.

    Returns
    -------
    callable
        A `fit_predict(train, predict, columns, target)` for `walk_forward`.
    """
    def fit_predict(train, predict, columns, target):
        """Fit the forest on `train` and forecast `predict`.

        Parameters
        ----------
        train, predict : pandas.DataFrame
            Training rows and rows to forecast.
        columns : list of str
            Inputs.
        target : str
            Target column, log scale.

        Returns
        -------
        dict
            `log_pred` (log scale), `s2` (out-of-bag residual variance), `oob_r2`.
        """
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

    Not a course method (Bollerslev, 1986). Fitted on daily returns in percent
    with a zero mean and Student-t errors. For year Y, `last_obs` is 1 January of
    Y, so the parameters come from earlier returns only, while the variance
    recursion still runs on the returns observed up to Friday t: frozen
    parameters, real-time updates. The last date of each estimation sample is
    reported because that boundary is easy to get wrong.

    Parameters
    ----------
    daily_returns : pandas.Series
        Daily WTI log returns, indexed by date.
    weeks : pandas.DatetimeIndex
        Week-ending Fridays to forecast from.
    years : list of int
        Years to refit for.

    Returns
    -------
    forecasts : pandas.DataFrame
        Columns `week`, `last_return_used`, `var_pred` (weekly variance of week
        t+1, decimal units) and `garch_log` (its log).
    parameters : pandas.DataFrame
        One row per year: last date used, number of returns, omega, alpha, beta,
        persistence, nu, convergence, log-likelihood.

    Raises
    ------
    RuntimeError
        If the first year's fit does not converge (later failures reuse the
        previous year's parameters).
    """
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


# ---------------------------------------------------------------------------
# The in-sample HAR-X regression (an economic test, not a forecast)
# ---------------------------------------------------------------------------

def harx_insample(features: pd.DataFrame, columns: list[str],
                  end: str, target: str = "y",
                  lags: int = NEWEY_WEST_LAGS) -> pd.DataFrame:
    """In-sample OLS of the target on a feature set, with Newey-West errors.

    An economic test, not a forecast: do the oil features carry a signal at all
    over the pre-test data? Newey-West errors (not a course method) allow for
    autocorrelation and volatility clustering.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    columns : list of str
        Regressors (standardised).
    end : str
        Last date included.
    target : str
        Target column, log scale.
    lags : int
        Newey-West lags.

    Returns
    -------
    pandas.DataFrame
        Index `term`; columns `coefficient` (log units per standard deviation),
        `newey_west_se`, `t_statistic`, `p_value`. `attrs` hold n, R-squared and
        the sample end.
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

    The sequence for week t covers weeks t-look_back+1 .. t, so it never reaches
    past t.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature table in time order.
    columns : list of str
        Inputs per week.
    look_back : int
        Weeks per sequence.

    Returns
    -------
    sequences : numpy.ndarray
        Shape (n, look_back, len(columns)), float32.
    end_weeks : pandas.DatetimeIndex
        The last week of each sequence, used to match it to its target.
    """
    values = frame[columns].to_numpy(dtype="float32")
    weeks = pd.DatetimeIndex(frame.index)
    if len(frame) < look_back:
        return np.empty((0, look_back, len(columns)), dtype="float32"), weeks[:0]

    windows = [values[i - look_back + 1:i + 1] for i in range(look_back - 1, len(frame))]
    return np.stack(windows), weeks[look_back - 1:]


def build_lstm(look_back: int, n_features: int, units: int):
    """One LSTM layer with dropout and an L2 penalty, then a linear output (Lectures 7-8).

    Small on purpose: with a few hundred sequences a larger network would
    memorise them.

    Parameters
    ----------
    look_back : int
        Weeks per input sequence.
    n_features : int
        Inputs per week.
    units : int
        LSTM units.

    Returns
    -------
    tensorflow.keras.Sequential
        Compiled with mean squared error and Adam.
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
    """A fit function for the LSTM that learns a correction to HAR (Lectures 7-8).

    At each refit HAR is fitted on the earlier 80% of the training rows, the
    network learns `e = y - HAR`, and the forecast is `HAR + LSTM(e)`. The
    network only learns what HAR misses; the linear part can still follow very
    high volatility (April 2020), which a bounded LSTM output cannot; and with
    no signal left
    the forecast falls back to HAR.

    Parameters
    ----------
    look_back : int
        Weeks per input sequence.
    units : int
        LSTM units.
    history : pandas.DataFrame, optional
        Full feature table: a sequence ending in the first forecast week reaches
        back into earlier weeks.

    Returns
    -------
    callable
        A `fit_predict(train, predict, columns, target)` for `walk_forward`.
    """
    def fit_predict(train, predict, columns, target):
        """Fit HAR plus the LSTM correction on `train` and forecast `predict`.

        The latest `LSTM_HOLDOUT_SHARE` of the training rows is held out for early
        stopping; each seed is set before its network is built.

        Parameters
        ----------
        train, predict : pandas.DataFrame
            Training rows and rows to forecast.
        columns : list of str
            Inputs; must include the three HAR inputs.
        target : str
            Target column, log scale.

        Returns
        -------
        dict
            `log_pred` (log scale, mean over seeds), `s2` (hold-out error variance),
            `n_weights`, `n_fit_sequences`, `n_holdout_sequences`, `epochs`,
            `epochs_mean`, `seed_spread` (log units).

        Raises
        ------
        ValueError
            If `columns` has no HAR input, or the training rows are too few for the
            look-back.
        """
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
            """HAR forecast for some rows, from the HAR fitted on the earlier rows.

            Parameters
            ----------
            rows : pandas.DataFrame
                Rows with the HAR inputs.

            Returns
            -------
            pandas.Series
                Forecast of the target, log scale.
            """
            return pd.Series(har.predict(rows[har_columns]), index=rows.index)

        sequences, end_weeks = make_sequences(frame, columns, look_back)
        position = pd.Series(range(len(end_weeks)), index=end_weeks)

        def inputs_for(rows):
            """Sequences for the weeks in `rows` that have a full look-back.

            Parameters
            ----------
            rows : pandas.DataFrame
                Rows to build sequences for; earlier weeks come from `history`.

            Returns
            -------
            sequences : numpy.ndarray
                Shape (n, look_back, n_features).
            kept : pandas.DataFrame
                The rows of `rows` that have a sequence, in the same order.
            """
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
    """The periods the gates in `config.py` allow.

    Parameters
    ----------
    run_test, run_final : bool
        `config.RUN_TEST` and `config.RUN_FINAL`.

    Returns
    -------
    list of str
        Always "validation"; "test" and "final" only when their gate is open.
    """
    periods = ["validation"]
    if run_test:
        periods.append("test")
    if run_final:
        periods.append("final")
    return periods


def validation_qlike(features: pd.DataFrame, columns: list[str], fit_predict,
                     target: str = "y", target_var: str = "y_var") -> float:
    """QLIKE of one candidate model over the validation period.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    columns : list of str
        Inputs.
    fit_predict : callable
        Fit function from one of the `make_*` builders.
    target, target_var : str
        Target columns, log and variance scale.

    Returns
    -------
    float
        Validation QLIKE on the variance scale; infinity if nothing was forecast.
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

    Only validation is touched; the chosen settings are then frozen.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    columns : list of str
        Inputs.
    candidates : list of dict
        Hyperparameter settings.
    build : callable
        `build(**candidate)` returns a fit function.
    feature_set, model : str
        Labels for the table.
    target, target_var : str
        Target columns.

    Returns
    -------
    pandas.DataFrame
        One row per candidate with its settings, `validation_qlike` and `chosen`
        (True for the lowest).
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
    """The chosen hyperparameters from a tuning table.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of `tune`.
    keys : list of str
        Hyperparameter names.

    Returns
    -------
    dict
        Name -> chosen value ("None" turned back into None).
    """
    row = table.loc[table["chosen"]].iloc[0]
    chosen = {}
    for key in keys:
        value = row[key]
        chosen[key] = None if value == "None" else value
    return chosen
