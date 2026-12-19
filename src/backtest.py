"""Stage 6: does a better volatility forecast give a better trading decision?

Each forecaster's variance forecast for week t+1, made at the end of week t, sets
the position held in WTI during week t+1. Strategies:

* buy-and-hold WTI, the benchmark;
* the mean-variance weight of Lecture 13 (Markowitz): with a constant expected
  return, the optimal risky weight u* = E[r] / (2 lambda Var[r]) is proportional
  to 1 / forecast variance; `mean_variance_weights`;
* volatility targeting (Moreira & Muir, 2017; from the literature, not the
  course), which scales by 1 / forecast volatility instead; `vol_target_weights`;
* volatility-scaled time-series momentum (Moskowitz, Ooi & Pedersen, 2012): the
  sign of the past year's return times the vol-target weight; `momentum_signs`;
* regime risk-off: out of the market when the Gaussian mixture of Lecture 12 puts
  week t in its most turbulent regime.

`next_week_returns` lines each week t up with the return of week t+1, and
`check_alignment` asserts it, because using week t+1's return to choose week
t+1's position would be look-ahead. `performance` turns weights and returns into
the reported metrics. WTI spot is a proxy for a front-month futures position;
roll yield and financing are ignored, and the risk-free rate is taken as 0.

Written with the help of Claude (Anthropic), which was asked to produce the
backtest code for this project (declared in the paper appendix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASIS_POINT, DAYS_PER_CALENDAR_WEEK, WEEKS_PER_YEAR


def next_week_returns(weekly_log_returns: pd.Series, weeks: pd.DatetimeIndex) -> pd.Series:
    """Simple return of week t+1, indexed by week t.

    Parameters
    ----------
    weekly_log_returns : pandas.Series
        Weekly log returns indexed by week-ending Friday, on the full Friday
        calendar of the weekly panel (so t+1 is always the next Friday).
    weeks : pandas.DatetimeIndex
        The weeks t at which a position is chosen.

    Returns
    -------
    pandas.Series
        `exp(log return of week t+1) - 1`, indexed by `weeks`; NaN where week
        t+1 has no return.
    """
    shifted = weekly_log_returns.copy()
    # the return of the Friday seven days after t, moved back onto week t
    shifted.index = shifted.index - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    return np.expm1(shifted.reindex(weeks))


def check_alignment(next_returns: pd.Series, weekly_log_returns: pd.Series,
                    week: pd.Timestamp) -> None:
    """Assert that the return used for week t is the return of the week after t.

    Parameters
    ----------
    next_returns : pandas.Series
        Output of `next_week_returns`.
    weekly_log_returns : pandas.Series
        The weekly log returns it was built from.
    week : pandas.Timestamp
        Any week t present in both.

    Raises
    ------
    AssertionError
        If the return lined up with week t is not the one of t + 7 days, or if
        it equals week t's own return (same-week information).
    """
    following = week + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    assert np.isclose(next_returns.loc[week], np.expm1(weekly_log_returns.loc[following]))
    assert not np.isclose(next_returns.loc[week], np.expm1(weekly_log_returns.loc[week]))


def annual_vol_from_variance(var_pred: pd.Series) -> pd.Series:
    """Annualised volatility (decimal) from a weekly variance forecast."""
    return np.sqrt(WEEKS_PER_YEAR * var_pred)


def vol_target_weights(var_pred: pd.Series, target_vol: float,
                       max_leverage: float) -> pd.Series:
    """Volatility targeting: target volatility / forecast volatility, capped.

    Parameters
    ----------
    var_pred : pandas.Series
        Weekly variance forecast for week t+1, indexed by week t.
    target_vol : float
        Annualised target volatility, decimal.
    max_leverage : float
        Largest position allowed, in multiples of capital.

    Returns
    -------
    pandas.Series
        Position in WTI for week t+1, between 0 and `max_leverage`.
    """
    return (target_vol / annual_vol_from_variance(var_pred)).clip(upper=max_leverage)


def mean_variance_weights(var_pred: pd.Series, reference_variance: float,
                          max_leverage: float) -> pd.Series:
    """Lecture 13's Markowitz weight u* = E[r] / (2 lambda Var[r]), capped.

    With a constant expected return the weight is proportional to 1 / forecast
    variance. The risk aversion lambda is pinned so that a forecast equal to
    `reference_variance` (the average weekly variance of the training rows)
    gives a weight of exactly 1: lambda = E[r] / (2 reference_variance).

    Parameters
    ----------
    var_pred : pandas.Series
        Weekly variance forecast for week t+1, indexed by week t.
    reference_variance : float
        Weekly variance at which the weight is 1.
    max_leverage : float
        Largest position allowed.

    Returns
    -------
    pandas.Series
        Position in WTI for week t+1, between 0 and `max_leverage`.
    """
    return (reference_variance / var_pred).clip(upper=max_leverage)


def momentum_signs(weekly_log_returns: pd.Series, weeks: pd.DatetimeIndex,
                   window: int) -> pd.Series:
    """Sign of the cumulative log return over the `window` weeks up to week t.

    Parameters
    ----------
    weekly_log_returns : pandas.Series
        Weekly log returns on the full Friday calendar.
    weeks : pandas.DatetimeIndex
        Weeks t.
    window : int
        Look-back in weeks, ending with week t itself (known at t).

    Returns
    -------
    pandas.Series
        +1, -1 or 0, indexed by `weeks`.
    """
    past = weekly_log_returns.rolling(window, min_periods=window).sum()
    return np.sign(past.reindex(weeks))


def max_drawdown(net_returns: pd.Series) -> float:
    """Largest fall from a previous peak of wealth, as a negative fraction."""
    wealth = (1 + net_returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def performance(weights: pd.Series, next_returns: pd.Series, target_vol: float,
                costs_bp: tuple[float, ...], rolling_weeks: int) -> dict:
    """Annualised performance of one strategy over one period.

    Parameters
    ----------
    weights : pandas.Series
        Position held during week t+1, indexed by week t.
    next_returns : pandas.Series
        Simple return of week t+1, indexed by week t.
    target_vol : float
        Annualised target volatility, decimal, for the tracking gap.
    costs_bp : tuple of float
        Trading costs to report, in basis points per unit of turnover.
    rolling_weeks : int
        Window of the rolling volatility compared with the target.

    Returns
    -------
    dict
        `n_weeks`, `annual_return_pct` (geometric), `annual_vol_pct`, `sharpe`
        (risk-free rate 0), `max_drawdown_pct`, `avg_weight`, `avg_turnover`
        (mean |change in weight| per week), `sharpe_net_<c>bp` for each cost,
        `vol_gap_pct` (mean |rolling vol - target|, annualised %).
    """
    frame = pd.DataFrame({"w": weights, "r": next_returns}).dropna()
    gross = frame["w"] * frame["r"]
    # the first week's turnover is building the position from zero
    turnover = frame["w"].diff().abs().fillna(frame["w"].abs())
    n = len(frame)
    percent = 100.0

    def sharpe(series):
        sd = series.std(ddof=1)
        return float(series.mean() / sd * np.sqrt(WEEKS_PER_YEAR)) if sd > 0 else np.nan

    rolling = gross.rolling(rolling_weeks).std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)
    # costs are charged on every unit of weight traded
    net_sharpes = {f"sharpe_net_{cost:g}bp": sharpe(gross - cost * BASIS_POINT * turnover)
                   for cost in costs_bp}
    return {
        "n_weeks": n,
        "annual_return_pct": percent * float((1 + gross).prod() ** (WEEKS_PER_YEAR / n) - 1),
        "annual_vol_pct": percent * float(gross.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)),
        "sharpe": sharpe(gross),
        "max_drawdown_pct": percent * max_drawdown(gross),
        "avg_weight": float(frame["w"].mean()),
        "avg_turnover": float(turnover.mean()),
        **net_sharpes,
        "vol_gap_pct": percent * float((rolling - target_vol).abs().mean()),
    }
