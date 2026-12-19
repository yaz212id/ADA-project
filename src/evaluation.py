"""Losses and tests for comparing volatility forecasts.

Used by `notebooks/03_analysis.ipynb` (evaluation section) and, for its demos,
`notebooks/05_guide.ipynb`.

The models are fitted on `log_rv = ln(rv_adj)`, because the log of realised
variance is close to normal. Forecasts are *not* compared on that scale.
Realised variance is a noisy proxy for the volatility we care about, and
Patton (2011) shows that with a noisy proxy only a few loss functions rank
forecasts in the same order the true volatility would: QLIKE and MSE on the
**variance scale**. MSE on log variance and mean absolute error are not robust.

Order in which the pipeline uses the functions:

1. `to_variance`        log forecast -> variance forecast, lognormal correction;
2. `qlike` / `qlike_losses`  the main loss, mean or week by week;
3. `mse`, `r2_variance`  secondary losses on the variance scale;
4. `mincer_zarnowitz`   OLS and GLS bias regressions;
5. `diebold_mariano`    one-sided test of equal accuracy, with
   `newey_west_variance` for its standard error;
6. `compare_forecasts`  several models side by side (used by the self-check).

All inputs are on the **variance scale**. Passing log values by mistake is
silent and costly, so `_check_variance_inputs` refuses negative numbers.

MSE and R-squared are the course's measures (Lecture 4). QLIKE, the
Mincer-Zarnowitz regression, the Diebold-Mariano test and the Newey-West
variance come from the forecasting and econometrics literature, not from the
course: they are evaluation tools, not part of the machine-learning work.

References
----------
Andersen, Bollerslev, Diebold & Labys (2003), Econometrica 71(2), 579-625.
Diebold & Mariano (1995), Journal of Business & Economic Statistics 13(3), 253-263.
Mincer & Zarnowitz (1969), in Economic Forecasts and Expectations, NBER, 3-46.
Newey & West (1987), Econometrica 55(3), 703-708.
Patton (2011), Journal of Econometrics 160(1), 246-256.
Patton & Sheppard (2009), Handbook of Financial Time Series, 801-838.

Written with the help of Claude (Anthropic), which was asked to produce the
forecast losses, the Mincer-Zarnowitz and Diebold-Mariano tests and the
self-check for this project (declared in the paper appendix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _check_variance_inputs(rv, h, names: tuple[str, str] = ("rv", "h")
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Align two variance series, drop missing pairs and refuse log-scale input.

    A realised variance and a variance forecast are always strictly positive, so
    a negative value means log values were passed by mistake.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised variance and forecast variance, weekly variance scale. Two
        Series are aligned on their index; arrays must have the same length.
    names : tuple of str
        Names used in error messages.

    Returns
    -------
    tuple of numpy.ndarray
        The aligned, non-missing values of `rv` and `h`.

    Raises
    ------
    ValueError
        If the lengths differ, nothing is left after dropping missing pairs, a
        value is negative (looks like a log), or a value is zero or below.
    """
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
            "strictly positive (stage 2 already sets those weeks to NaN)."
        )
    return rv_values, h_values


def to_variance(log_pred, s2: float):
    """Turn a forecast of log variance into a forecast of variance.

    If `ln(rv)` is forecast as `mu` with normal errors of variance `s2`, the mean
    of `rv` is `exp(mu + s2/2)`. `exp(mu)` alone is the median and is too low on
    average.

    Parameters
    ----------
    log_pred : pandas.Series or array-like
        Forecast of `log_rv`, log scale.
    s2 : float
        Variance of the model's errors on the log scale, measured without the
        forecast period. `s2 = 0` returns the median on purpose.

    Returns
    -------
    pandas.Series or numpy.ndarray
        Forecast weekly variance, same shape and index as `log_pred`.

    Raises
    ------
    ValueError
        If `s2` is negative.
    """
    if s2 < 0:
        raise ValueError("s2 is a variance and cannot be negative")
    if isinstance(log_pred, pd.Series):
        return np.exp(log_pred + s2 / 2)
    return np.exp(np.asarray(log_pred, dtype="float64") + s2 / 2)


def qlike_losses(rv, h) -> np.ndarray:
    """QLIKE loss of each week, `rv/h - ln(rv/h) - 1`.

    Kept week by week for the Diebold-Mariano test and for counting how often one
    model beats another.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised and forecast weekly variance, variance scale.

    Returns
    -------
    numpy.ndarray
        One loss per week, unitless, 0 for a perfect forecast.
    """
    rv_values, h_values = _check_variance_inputs(rv, h)
    ratio = rv_values / h_values
    return ratio - np.log(ratio) - 1


def newey_west_variance(values, lags: int) -> float:
    """Long-run variance of a series, allowing for autocorrelation (Newey & West, 1987).

    Weekly loss differences are correlated from one week to the next, so the plain
    variance would make a test too confident. Bartlett weights `1 - j/(lags+1)`
    keep the estimate positive.

    Parameters
    ----------
    values : array-like
        The series, for example weekly QLIKE loss differences.
    lags : int
        Number of autocovariances included.

    Returns
    -------
    float
        Long-run variance of one observation, floored at 0. Divide by the number
        of observations for the variance of the mean.
    """
    values = np.asarray(values, dtype="float64")
    centred = values - values.mean()
    n = len(centred)
    total = float(np.dot(centred, centred) / n)
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        total += 2 * weight * float(np.dot(centred[lag:], centred[:-lag]) / n)
    return max(total, 0.0)


def diebold_mariano(rv, h_model, h_against, lags: int = 12) -> dict:
    """One-sided Diebold-Mariano test on QLIKE losses: is `h_model` better?

    Not a course method (Diebold & Mariano, 1995). Tests whether the mean of
    `QLIKE(model) - QLIKE(against)` is below zero, with a Newey-West variance.

    Parameters
    ----------
    rv : pandas.Series or array-like
        Realised weekly variance, variance scale.
    h_model, h_against : pandas.Series or array-like
        The two forecasts, variance scale, for the same weeks as `rv`.
    lags : int
        Newey-West lags.

    Returns
    -------
    dict
        `n_weeks`; `mean_loss_difference` (negative = `h_model` better);
        `dm_statistic`; `p_value_one_sided` (small = `h_model` significantly
        better). The statistic and p-value are NaN if the differences never vary.

    Raises
    ------
    ValueError
        If the two forecasts cover a different number of weeks.
    """
    from scipy import stats

    loss_model = qlike_losses(rv, h_model)
    loss_against = qlike_losses(rv, h_against)
    if len(loss_model) != len(loss_against):
        raise ValueError("the two forecasts cover different weeks")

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


def qlike(rv, h) -> float:
    """QLIKE loss, the mean of `rv/h - ln(rv/h) - 1`; the main loss of the project.

    Patton's (2011) QLIKE, a loss from the volatility literature rather than a
    course method, shifted by a constant so a perfect forecast scores 0;
    the shift does not change any ranking. Robust to proxy noise, and it punishes
    under-prediction more than over-prediction, as a risk measure should.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised and forecast weekly variance, variance scale.

    Returns
    -------
    float
        Mean loss, unitless; lower is better, 0 is perfect.
    """
    return float(np.mean(qlike_losses(rv, h)))


def mse(rv, h) -> float:
    """Mean squared error on the variance scale, `mean((rv - h)^2)`.

    The course's MSE (Lecture 4). Robust to proxy noise (Patton, 2011) but dominated by the few most volatile
    weeks, so reported next to QLIKE. Multiply both inputs by
    `config.VARIANCE_TO_ANNUAL_PCT2` to get it in annualised percent squared.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised and forecast variance, on the same (variance) scale.

    Returns
    -------
    float
        MSE in the squared units of the inputs; lower is better.
    """
    rv_values, h_values = _check_variance_inputs(rv, h)
    return float(np.mean((rv_values - h_values) ** 2))


def r2_variance(rv, h) -> float:
    """R-squared on the variance scale, `1 - MSE / var(rv)`.

    The course's R-squared applied to variances so it matches the losses. It can
    be negative: the forecast then does worse than the sample mean.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised and forecast weekly variance, variance scale.

    Returns
    -------
    float
        Share of the variance of `rv` explained; 1 is perfect.
    """
    rv_values, h_values = _check_variance_inputs(rv, h)
    denominator = np.mean((rv_values - rv_values.mean()) ** 2)
    return float(1 - np.mean((rv_values - h_values) ** 2) / denominator)


def mincer_zarnowitz(rv, h, lags: int = 12) -> pd.DataFrame:
    """Regress `rv = a + b*h + e` to test whether a forecast is unbiased.

    Not a course method (Mincer & Zarnowitz, 1969). An unbiased forecast has
    `a = 0` and `b = 1`. Both OLS and GLS (weighted
    least squares with weights `1/h^2`, Patton & Sheppard, 2009) are reported:
    variance-forecast errors grow with the forecast, so OLS is dominated by the
    most volatile weeks. `rv` and `h` are scaled by the same constant before
    fitting, for numerical stability; that leaves `b` and the test unchanged and
    `a` is scaled back. The joint test uses a Newey-West (HAC) covariance, like
    the Diebold-Mariano test: weekly forecast errors are autocorrelated and
    heteroskedastic, so plain OLS standard errors would be too small.

    Parameters
    ----------
    rv, h : pandas.Series or array-like
        Realised and forecast weekly variance, variance scale.
    lags : int
        Newey-West lag truncation (`config.NEWEY_WEST_LAGS` in the notebooks).

    Returns
    -------
    pandas.DataFrame
        Index `OLS`, `GLS`; columns `a` (weekly variance units), `b`, `r2`
        (weighted for GLS), `p_joint` (p-value of `a = 0, b = 1`), `n`.

    Raises
    ------
    ValueError
        If the forecast is constant: the intercept and slope cannot be separated.
    """
    import statsmodels.api as sm  # imported here so stage 2 does not need it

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
    """Score several forecasts of the same target, best QLIKE first.

    Parameters
    ----------
    rv : pandas.Series or array-like
        Realised weekly variance, variance scale.
    forecasts : dict
        Model name -> forecast variance, variance scale.

    Returns
    -------
    pandas.DataFrame
        One row per model: `qlike`, `mse`, `r2_variance`, and the GLS
        Mincer-Zarnowitz `mz_gls_b`, `mz_gls_p` (NaN for a constant forecast).
    """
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


# ---------------------------------------------------------------------------
# Self-check: run with `python -m src.evaluation`
# ---------------------------------------------------------------------------

if __name__ == "__main__":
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
    median_only = to_variance(log_forecast, s2=0.0)    # exp(mu): the median
    corrected = to_variance(log_forecast, s2=s2)       # exp(mu + s2/2): the mean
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

    print("\nAll self-checks passed.")
