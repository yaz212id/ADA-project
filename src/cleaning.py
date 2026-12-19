"""Daily returns, weekly realised variance and EIA release-date alignment.

Used by `notebooks/02_prepare_data.ipynb` (cleaning part); `features.py`
reuses `align_eia_to_weeks`.

Each row of the weekly panel holds only what was known at the close of that
Friday: price variables from that week's daily prices, EIA variables from the
latest report *published* by that Friday. An EIA week ending Friday is
released the following Wednesday (Thursday after a US holiday); assuming the
Thursday means week t sees the EIA week ending t-7 at the latest.

Two details are handled explicitly:

* WTI settled at -36.98 USD on 2020-04-20, where ln(P) does not exist. That
  day is skipped and **one** return is bridged from the last positive price
  to the next, counted as covering two trading days.
* A sum of squared returns over fewer days is mechanically smaller, so
  `rv_adj = rv * 5 / n_days` puts every week on a five-day scale.

Order in which the pipeline uses the functions:

1. `daily_log_returns`, `build_daily_returns`, `bridged_returns`;
2. `weekly_price_vars`, `build_weekly_price_panel`;
3. `build_eia_table`, `add_release_dates`, `align_eia_to_weeks`;
4. `build_weekly_panel`, then the checks `check_panel`, `lookahead_violations`,
   `coverage_table`, `return_diagnostics`, `fss_comparison` and the reports
   on missing EIA weeks and extreme weeks.

Realised variance is a measure from the volatility literature (Andersen et
al., 2003), not a course method.

References
----------
Andersen, Bollerslev, Diebold & Labys (2003), Econometrica 71(2), 579-625.
French, Schwert & Stambaugh (1987), Journal of Financial Economics 19(1), 3-29.

Written with the help of Claude (Anthropic), which was asked to produce the
cleaning, the weekly aggregation, the bridged negative-price return and the
EIA release-date alignment for this project (declared in the paper appendix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (DAYS_PER_WEEK, EIA_RELEASE_LAG_DAYS, MIN_DAYS_PER_WEEK,
                     MIN_EIA_LAG_DAYS, NEGATIVE_PRICE_WEEK,
                     NEGLIGIBLE_MEAN_RATIO, SAMPLE_END, SAMPLE_START,
                     TRAIN_END, VALID_END, WEEK_FREQ, WEEKS_PER_YEAR)
from .data_utils import PRICE_NAMES, WEEKLY_NAMES, read_series

# Every modelling constant lives in config.py. They are re-exported here so the
# notebooks can read them off this module (cl.WEEK_FREQ, cl.MIN_DAYS_PER_WEEK)
# without importing config as well.
__all_constants__ = ("WEEK_FREQ", "WEEKS_PER_YEAR", "DAYS_PER_WEEK",
                     "MIN_DAYS_PER_WEEK", "EIA_RELEASE_LAG_DAYS",
                     "MIN_EIA_LAG_DAYS")

# The metric names come from data_utils, where SERIES is defined, so they are
# never retyped. EIA_NAMES keeps its own name because the panel uses it.
EIA_NAMES = WEEKLY_NAMES

# The price variables computed for each price series, in panel order.
PRICE_VARS = ["rv", "rv_adj", "n_days", "log_rv", "rvol_ann", "ret_w", "rv_fss"]


# ---------------------------------------------------------------------------
# A. Daily returns
# ---------------------------------------------------------------------------

def daily_log_returns(prices: pd.Series) -> pd.DataFrame:
    """Daily log returns, bridging over any price that is not positive.

    The non-positive observation is skipped and a single return runs from the
    last positive price to the next one, dated on the later day and marked as
    covering two trading days. Nothing is filled or interpolated: it is the true
    price change over those days.

    Parameters
    ----------
    prices : pandas.Series
        Daily prices, USD per barrel.

    Returns
    -------
    pandas.DataFrame
        `ret` (daily log return) and `days_covered` (trading days spanned,
        normally 1), indexed by date.
    """
    prices = prices.sort_index()
    positive = prices[prices > 0]

    # Position of each positive price in the full trading calendar of the
    # series, so a skipped day is counted rather than ignored.
    position = pd.Series(np.arange(len(prices)), index=prices.index)
    days_covered = position.loc[positive.index].diff()

    returns = np.log(positive).diff()
    return pd.DataFrame({"ret": returns, "days_covered": days_covered}).rename_axis("date")


def bridged_returns(name: str = "wti") -> pd.DataFrame:
    """The returns that span more than one trading day, with the prices used.

    Parameters
    ----------
    name : str
        Price series.

    Returns
    -------
    pandas.DataFrame
        One row per bridged return: `ret`, `days_covered`, `from_date`,
        `from_price`, `price`, `skipped_dates`, `skipped_prices`. Empty for Brent.
    """
    prices = read_series(name).sort_index()
    frame = daily_log_returns(prices)
    bridged = frame[frame["days_covered"] > 1].copy()
    if bridged.empty:
        return bridged.assign(from_date=pd.NaT, from_price=np.nan, price=np.nan,
                              skipped_dates="", skipped_prices="")

    positive_dates = prices[prices > 0].index
    rows = []
    for date in bridged.index:
        previous = positive_dates[positive_dates < date][-1]
        skipped = prices.loc[previous:date].iloc[1:-1]
        rows.append({
            "from_date": previous,
            "from_price": prices.loc[previous],
            "price": prices.loc[date],
            "skipped_dates": ", ".join(d.strftime("%Y-%m-%d") for d in skipped.index),
            "skipped_prices": ", ".join(f"{v:g}" for v in skipped.to_numpy()),
        })
    return bridged.join(pd.DataFrame(rows, index=bridged.index))


def build_daily_returns(names: list[str] = PRICE_NAMES) -> pd.DataFrame:
    """Daily returns of every price series, side by side.

    Each series is differenced on its own trading days before joining, so a day
    missing from one series does not affect the other.

    Parameters
    ----------
    names : list of str
        Price series; default WTI and Brent.

    Returns
    -------
    pandas.DataFrame
        `<name>_ret` (daily log return) and `<name>_days` (trading days covered),
        indexed by date.
    """
    columns = {}
    for name in names:
        frame = daily_log_returns(read_series(name))
        columns[f"{name}_ret"] = frame["ret"]
        columns[f"{name}_days"] = frame["days_covered"]
    return pd.DataFrame(columns).sort_index().rename_axis("date")


def non_positive_prices(name: str) -> pd.Series:
    """The prices that are zero or negative.

    Parameters
    ----------
    name : str
        Price series.

    Returns
    -------
    pandas.Series
        Those prices, USD per barrel, indexed by date.
    """
    prices = read_series(name)
    return prices[prices <= 0]


# ---------------------------------------------------------------------------
# B. Weekly price variables
# ---------------------------------------------------------------------------

def _fss_sum(week_returns: pd.Series) -> float:
    """French-Schwert-Stambaugh variance of one week, before rescaling.

    `sum(r^2) + 2 * sum(r_t * r_{t-1})`: the second term corrects for
    autocorrelation (French, Schwert & Stambaugh, 1987). Only pairs inside the
    week are used; the result can be zero or negative.

    Parameters
    ----------
    week_returns : pandas.Series
        The week's daily log returns.

    Returns
    -------
    float
        The corrected weekly variance, or NaN if there is no return.
    """
    values = week_returns.dropna().to_numpy()
    if values.size == 0:
        return np.nan
    squares = float((values ** 2).sum())
    cross = float((values[1:] * values[:-1]).sum()) if values.size > 1 else 0.0
    return squares + 2 * cross


def weekly_price_vars(prices: pd.Series, returns: pd.DataFrame,
                      min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """Weekly realised variance and weekly return for one price series.

    Weeks end on Friday. `rv` is the sum of squared daily log returns (Andersen
    et al., 2003); `n_days` the trading days covered (a bridged return counts for
    the days it spans); `rv_adj = rv * 5 / n_days`; `log_rv = ln(rv_adj)`, the
    quantity models predict; `rvol_ann = 100 * sqrt(52 * rv_adj)`; `ret_w` the
    weekly log return; `rv_fss` the FSS robustness proxy.

    Parameters
    ----------
    prices : pandas.Series
        Daily prices.
    returns : pandas.DataFrame
        `ret` and `days_covered` from `daily_log_returns`.
    min_days : int
        Fewest trading days for a usable week.

    Returns
    -------
    pandas.DataFrame
        Indexed by week-ending Friday: `rv`, `rv_adj`, `rv_fss` (weekly variance),
        `n_days`, `log_rv` (log scale), `rvol_ann` (annualised %), `ret_w`. The
        variance columns are NaN when `n_days < min_days` or `rv` is zero.
    """
    weekly = returns.resample(WEEK_FREQ)
    # min_count=1 keeps a week with no valid return as NaN instead of 0.0
    rv = weekly["ret"].apply(lambda r: (r ** 2).sum(min_count=1))
    n_days = weekly["days_covered"].sum(min_count=1).fillna(0)

    # too few days is too noisy, and rv = 0 has no log: both become missing
    usable = (n_days >= min_days) & (rv > 0)
    rv = rv.where(usable)
    # five-day scale; the bridged April 2020 return counts as the two days it covers
    rv_adj = rv * DAYS_PER_WEEK / n_days.where(n_days > 0)
    log_rv = np.log(rv_adj)
    rvol_ann = 100 * np.sqrt(WEEKS_PER_YEAR * rv_adj)

    # Weekly return from the last price of each week. The log needs a positive
    # price, which is why the week ending 2020-04-24 is checked, not assumed.
    week_close = prices.resample(WEEK_FREQ).last()
    positive = week_close > 0
    ret_w = np.log(week_close.where(positive)).diff()
    ret_w = ret_w.where(positive & positive.shift(1))

    # Robustness proxy: the same variance with the FSS autocovariance correction,
    # on the same five-day scale. Dropped when the correction makes it non-positive.
    rv_fss = weekly["ret"].apply(_fss_sum) * DAYS_PER_WEEK / n_days.where(n_days > 0)
    rv_fss = rv_fss.where((n_days >= min_days) & (rv_fss > 0))

    return pd.DataFrame(
        {"rv": rv, "rv_adj": rv_adj, "n_days": n_days,
         "log_rv": log_rv, "rvol_ann": rvol_ann, "ret_w": ret_w, "rv_fss": rv_fss}
    ).rename_axis("date")


def thin_weeks(weekly: pd.DataFrame, min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """The weeks whose variance was dropped for covering too few days.

    Parameters
    ----------
    weekly : pandas.DataFrame
        Output of `weekly_price_vars`.
    min_days : int
        Fewest trading days for a usable week.

    Returns
    -------
    pandas.DataFrame
        `n_days` and `ret_w` of those weeks.
    """
    thin = weekly["n_days"] < min_days
    return weekly.loc[thin, ["n_days", "ret_w"]]


def build_weekly_price_panel(returns: pd.DataFrame,
                             names: list[str] = PRICE_NAMES,
                             min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """The weekly price variables of every price series, as `<name>_<variable>`.

    Parameters
    ----------
    returns : pandas.DataFrame
        Output of `build_daily_returns`, so the panel uses exactly the saved returns.
    names : list of str
        Price series.
    min_days : int
        Fewest trading days for a usable week.

    Returns
    -------
    pandas.DataFrame
        Weekly price variables for every series, indexed by week-ending Friday.
    """
    frames = []
    for name in names:
        daily = returns[[f"{name}_ret", f"{name}_days"]].rename(
            columns={f"{name}_ret": "ret", f"{name}_days": "days_covered"})
        weekly = weekly_price_vars(read_series(name), daily, min_days=min_days)
        frames.append(weekly.add_prefix(f"{name}_"))
    return pd.concat(frames, axis=1)


# ---------------------------------------------------------------------------
# C. EIA data aligned to its release dates
# ---------------------------------------------------------------------------

def build_eia_table(names: list[str] = EIA_NAMES) -> pd.DataFrame:
    """The EIA weekly series side by side, one row per EIA week.

    Parameters
    ----------
    names : list of str
        Weekly series; default all 11.

    Returns
    -------
    pandas.DataFrame
        Index `eia_week` (week-ending Friday); original EIA units; NaN where a
        series does not cover a week (Cushing before 2004).
    """
    table = pd.concat({name: read_series(name) for name in names}, axis=1)
    return table[names].sort_index().rename_axis("eia_week")


def non_friday_dates(table: pd.DataFrame) -> pd.DatetimeIndex:
    """EIA week-ending dates that are not a Friday (expected: none).

    Parameters
    ----------
    table : pandas.DataFrame
        EIA table indexed by `eia_week`.

    Returns
    -------
    pandas.DatetimeIndex
        The offending dates.
    """
    index = pd.DatetimeIndex(table.index)
    return index[index.dayofweek != 4]  # Monday = 0, so Friday = 4


def add_release_dates(table: pd.DataFrame,
                      lag_days: int = EIA_RELEASE_LAG_DAYS) -> pd.DataFrame:
    """Add the date each EIA week became public.

    EIA publishes on the Wednesday after the week, or the Thursday after a
    holiday. Always assuming the Thursday is one day late at worst and never too
    early, so no week can use a number before it existed.

    Parameters
    ----------
    table : pandas.DataFrame
        EIA table indexed by `eia_week`.
    lag_days : int
        Days from week end to release.

    Returns
    -------
    pandas.DataFrame
        The table with `eia_week` as a column and a `release_date` column.
    """
    out = table.reset_index()
    # Thursday after the week: never earlier than EIA's real release (Wed, or Thu after a holiday)
    out["release_date"] = out["eia_week"] + pd.Timedelta(days=lag_days)
    return out


def align_eia_to_weeks(week_index: pd.DatetimeIndex,
                       table: pd.DataFrame,
                       lag_days: int = EIA_RELEASE_LAG_DAYS) -> pd.DataFrame:
    """Attach to each panel week the latest EIA data published by that Friday.

    `pandas.merge_asof(direction="backward")` takes the last EIA row whose
    release date is on or before Friday t: normally the EIA week ending t-7.

    Parameters
    ----------
    week_index : pandas.DatetimeIndex
        Panel weeks.
    table : pandas.DataFrame
        EIA values indexed by `eia_week`.
    lag_days : int
        Release lag in days.

    Returns
    -------
    pandas.DataFrame
        Indexed by panel week: `eia_week` (the EIA week used) and the EIA columns.
    """
    panel_weeks = pd.DataFrame({"date": pd.DatetimeIndex(week_index)})
    releases = add_release_dates(table, lag_days=lag_days).sort_values("release_date")

    merged = pd.merge_asof(
        panel_weeks, releases,
        left_on="date", right_on="release_date",
        # backward: the last release on or before Friday t, never a later one
        direction="backward",
    )
    return merged.set_index("date").drop(columns="release_date").rename_axis("date")


def lookahead_violations(panel: pd.DataFrame,
                         min_lag_days: int = MIN_EIA_LAG_DAYS) -> pd.DataFrame:
    """Rows whose EIA week is too recent (expected: none).

    Parameters
    ----------
    panel : pandas.DataFrame
        Panel with an `eia_week` column.
    min_lag_days : int
        Shortest allowed gap between week t and its EIA week.

    Returns
    -------
    pandas.DataFrame
        `eia_week` and `gap_days` of every violating row.
    """
    used = panel["eia_week"]
    gap = pd.Series(panel.index, index=panel.index) - used
    bad = used.notna() & (gap < pd.Timedelta(days=min_lag_days))
    return pd.DataFrame({"eia_week": used, "gap_days": gap.dt.days}).loc[bad]


# ---------------------------------------------------------------------------
# D. The weekly panel
# ---------------------------------------------------------------------------

def week_index(start: str = SAMPLE_START, end: str = SAMPLE_END) -> pd.DatetimeIndex:
    """Every week-ending Friday of the sample period.

    Parameters
    ----------
    start, end : str
        First and last date; default `SAMPLE_START` and `SAMPLE_END`.

    Returns
    -------
    pandas.DatetimeIndex
        The Fridays between them.
    """
    return pd.date_range(start=start, end=end, freq=WEEK_FREQ)


def negative_price_weeks(week_index: pd.DatetimeIndex, name: str = "wti") -> pd.Series:
    """1 for a week whose daily prices include a non-positive value, else 0.

    For robustness checks only: it is known only after the week it describes,
    so it is never a model input.

    Parameters
    ----------
    week_index : pandas.DatetimeIndex
        Week-ending Fridays.
    name : str
        Price series.

    Returns
    -------
    pandas.Series
        0/1 flag named `<name>_negative_price_week`.
    """
    prices = read_series(name)
    weeks = prices[prices <= 0].index.to_series().resample(WEEK_FREQ).count()
    flag = weeks.reindex(week_index, fill_value=0)
    return (flag > 0).astype("int64").rename(f"{name}_negative_price_week")


def build_weekly_panel(start: str = SAMPLE_START, end: str = SAMPLE_END,
                       min_days: int = MIN_DAYS_PER_WEEK,
                       lag_days: int = EIA_RELEASE_LAG_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The whole cleaning output: daily returns and the weekly panel.

    Parameters
    ----------
    start, end : str
        Sample period.
    min_days : int
        Fewest trading days for a usable week.
    lag_days : int
        Days from the end of an EIA week to its release.

    Returns
    -------
    returns : pandas.DataFrame
        Daily returns and days covered.
    panel : pandas.DataFrame
        One row per week ending Friday: price variables for WTI and Brent, the
        negative-price flag, `eia_week` and the 11 EIA series in original units.
        No row or column is dropped.
    """
    returns = build_daily_returns()
    weeks = week_index(start, end)

    prices_panel = build_weekly_price_panel(returns, min_days=min_days).reindex(weeks)
    eia_panel = align_eia_to_weeks(weeks, build_eia_table(), lag_days=lag_days)
    flag = negative_price_weeks(weeks)

    panel = pd.concat([prices_panel, flag, eia_panel], axis=1)
    ordered = ([f"{name}_{var}" for name in PRICE_NAMES for var in PRICE_VARS]
               + [flag.name, "eia_week"] + EIA_NAMES)
    return returns, panel[ordered].rename_axis("date")


# ---------------------------------------------------------------------------
# E. Checks
# ---------------------------------------------------------------------------

def coverage_table(panel: pd.DataFrame) -> pd.DataFrame:
    """First and last non-missing week, and the counts, for every column.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.

    Returns
    -------
    pandas.DataFrame
        `column`, `first_week`, `last_week`, `n_obs`, `n_missing`, `pct_missing`
        (percent).
    """
    rows = []
    for column in panel.columns:
        values = panel[column]
        present = values.dropna()
        rows.append({
            "column": column,
            "first_week": present.index.min().date() if len(present) else None,
            "last_week": present.index.max().date() if len(present) else None,
            "n_obs": int(len(present)),
            "n_missing": int(values.isna().sum()),
            "pct_missing": round(100 * values.isna().mean(), 2),
        })
    return pd.DataFrame(rows)


def price_completeness(panel: pd.DataFrame, names: list[str] = PRICE_NAMES,
                       min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """How many trading days each week covers, year by year.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    names : list of str
        Price series.
    min_days : int
        Fewest trading days for a usable week.

    Returns
    -------
    pandas.DataFrame
        Per year and series: `mean_n_days`, `weeks_below_5`, `rv_dropped`.
    """
    rows = []
    years = panel.index.year
    for name in names:
        n_days = panel[f"{name}_n_days"]
        rows.append(pd.DataFrame({
            (name, "mean_n_days"): n_days.groupby(years).mean().round(2),
            (name, "weeks_below_5"): n_days.lt(5).groupby(years).sum(),
            (name, "rv_dropped"): panel[f"{name}_rv_adj"].isna().groupby(years).sum(),
        }))
    out = pd.concat(rows, axis=1)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out.rename_axis("year")


def check_panel(panel: pd.DataFrame, min_lag_days: int = MIN_EIA_LAG_DAYS) -> None:
    """Raise if the panel breaks a rule later stages rely on.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    min_lag_days : int
        Shortest allowed gap between week t and the EIA week it uses.

    Raises
    ------
    AssertionError
        If the weekly index is not unique, not sorted or not all Fridays, or a
        row uses EIA data published after its own Friday.
    """
    index = pd.DatetimeIndex(panel.index)
    if not index.is_unique:
        raise AssertionError("the weekly index has duplicates")
    if not index.is_monotonic_increasing:
        raise AssertionError("the weekly index is not sorted")
    not_friday = index[index.dayofweek != 4]
    if len(not_friday):
        raise AssertionError(f"these panel weeks do not end on a Friday: {list(not_friday)}")

    violations = lookahead_violations(panel, min_lag_days=min_lag_days)
    if not violations.empty:
        raise AssertionError(
            f"{len(violations)} rows use EIA data published after their own week:\n"
            f"{violations.head().to_string()}"
        )


# ---------------------------------------------------------------------------
# E2. Checks on the assumptions behind the proxy
# ---------------------------------------------------------------------------

# The chronological sub-periods of the project, from config.py.
def _period_label(name: str, first_year_from: str, end: str,
                  starts_after_boundary: bool = False) -> str:
    """A label like "train 2000-2014" built from the dates in `config.py`.

    Parameters
    ----------
    name : str
        Period name.
    first_year_from : str
        Date the period starts from.
    end : str
        Last date of the period.
    starts_after_boundary : bool
        True when `first_year_from` is the previous period's last day, so the
        label starts with the next year (the tune period reads 2015-2018).

    Returns
    -------
    str
        The label.
    """
    first = pd.Timestamp(first_year_from)
    if starts_after_boundary:
        first = first + pd.Timedelta(days=1)
    return f"{name} {first.year}-{pd.Timestamp(end).year}"


# The slicing bounds are unchanged; only the labels are derived from config.
SUB_PERIODS: dict[str, tuple[str, str]] = {
    _period_label("train", SAMPLE_START, TRAIN_END): (SAMPLE_START, TRAIN_END),
    _period_label("tune", TRAIN_END, VALID_END, True): (TRAIN_END, VALID_END),
    _period_label("test", VALID_END, SAMPLE_END, True): (VALID_END, SAMPLE_END),
    "whole sample": (SAMPLE_START, SAMPLE_END),
}


def return_diagnostics(returns: pd.DataFrame, names: list[str] = PRICE_NAMES,
                       periods: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Check the two assumptions behind realised variance as a proxy.

    (i) The mean daily return is negligible next to its standard deviation;
    (ii) daily returns are close to serially uncorrelated (else the FSS
    correction is needed).

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily returns.
    names : list of str
        Price series.
    periods : dict, optional
        Label -> (start, end); default `SUB_PERIODS`.

    Returns
    -------
    pandas.DataFrame
        Per series and period: `n`, `mean`, `std`, `mean_over_std`, `acf1`,
        `band_95` (1.96/sqrt(n)), `acf1_outside_band`.
    """
    periods = SUB_PERIODS if periods is None else periods
    rows = []
    for name in names:
        series = returns[f"{name}_ret"].dropna()
        for label, (start, end) in periods.items():
            window = series.loc[start:end]
            n = len(window)
            mean, std = window.mean(), window.std()
            acf1 = window.autocorr(lag=1)
            band = 1.96 / np.sqrt(n) if n else np.nan
            rows.append({
                "series": name, "period": label, "n": n,
                "mean": mean, "std": std,
                "mean_over_std": mean / std if std else np.nan,
                "acf1": acf1, "band_95": band,
                "acf1_outside_band": bool(abs(acf1) > band) if n else False,
            })
    return pd.DataFrame(rows)


def proxy_assumption_summary(diagnostics: pd.DataFrame,
                             negligible_ratio: float = NEGLIGIBLE_MEAN_RATIO) -> str:
    """A short written verdict on the return diagnostics.

    Parameters
    ----------
    diagnostics : pandas.DataFrame
        Output of `return_diagnostics`.
    negligible_ratio : float
        Mean/sd below which the mean counts as negligible.

    Returns
    -------
    str
        One line per series.
    """
    lines = []
    for name, group in diagnostics.groupby("series", sort=False):
        whole = group[group["period"] == "whole sample"].iloc[0]
        flagged = group[(group["period"] != "whole sample") & group["acf1_outside_band"]]
        mean_ok = abs(whole["mean_over_std"]) < negligible_ratio
        lines.append(
            f"{name}: mean is {whole['mean']:+.6f} against a standard deviation of "
            f"{whole['std']:.4f} ({abs(whole['mean_over_std']):.1%} of it), so the mean is "
            f"{'negligible' if mean_ok else 'NOT negligible'}. "
            f"Lag-1 autocorrelation over the whole sample is {whole['acf1']:+.3f} "
            f"against a 95% band of +/-{whole['band_95']:.3f}, so it is "
            f"{'outside' if whole['acf1_outside_band'] else 'inside'} the band. "
            + (f"Sub-periods outside the band: {', '.join(flagged['period'])}."
               if not flagged.empty else "No sub-period is outside the band.")
        )
    return "\n".join(lines)


def fss_comparison(panel: pd.DataFrame, names: list[str] = PRICE_NAMES) -> pd.DataFrame:
    """Compare the FSS robustness proxy with the plain realised variance.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    names : list of str
        Price series.

    Returns
    -------
    pandas.DataFrame
        Per series: weeks usable, weeks available for each proxy, weeks where the
        FSS correction is non-positive, and correlations (log and level).
    """
    rows = []
    for name in names:
        adj, fss = panel[f"{name}_rv_adj"], panel[f"{name}_rv_fss"]
        usable = panel[f"{name}_n_days"] >= MIN_DAYS_PER_WEEK
        both = adj.notna() & fss.notna()
        rows.append({
            "series": name,
            "weeks_usable_n_days": int(usable.sum()),
            "rv_adj_available": int(adj.notna().sum()),
            "rv_fss_available": int(fss.notna().sum()),
            "rv_fss_non_positive": int((usable & fss.isna() & adj.notna()).sum()),
            "corr_log_rv_adj_log_rv_fss": float(
                np.corrcoef(np.log(adj[both]), np.log(fss[both]))[0, 1]),
            "corr_levels": float(np.corrcoef(adj[both], fss[both])[0, 1]),
        })
    return pd.DataFrame(rows)


def raw_eia_missing_weeks(names: list[str] = EIA_NAMES) -> pd.DataFrame:
    """Weeks missing from each raw EIA CSV after the series starts.

    Each series is laid on a complete Friday grid from its own first to last
    observation, so nothing before a series begins counts as missing.

    Parameters
    ----------
    names : list of str
        Weekly series.

    Returns
    -------
    pandas.DataFrame
        Per series: dates covered, expected weeks, `n_missing`,
        `n_dates_off_friday_grid`, `missing_dates`.
    """
    rows = []
    for name in names:
        values = read_series(name).sort_index()
        present = values.dropna()
        if present.empty:
            rows.append({"metric": name, "first_date": None, "last_date": None,
                         "expected_weeks": 0, "n_missing": 0, "missing_dates": ""})
            continue
        grid = pd.date_range(present.index.min(), present.index.max(), freq=WEEK_FREQ)
        on_grid = values.reindex(grid)
        missing = on_grid.index[on_grid.isna()]
        # weeks EIA dated off the Friday grid would show up here as well
        off_grid = values.index.difference(grid)
        rows.append({
            "metric": name,
            "first_date": present.index.min().date(),
            "last_date": present.index.max().date(),
            "expected_weeks": len(grid),
            "n_missing": len(missing),
            "n_dates_off_friday_grid": len(off_grid),
            "missing_dates": ", ".join(d.strftime("%Y-%m-%d") for d in missing),
        })
    return pd.DataFrame(rows)


def panel_eia_missing_weeks(panel: pd.DataFrame,
                            names: list[str] = EIA_NAMES) -> pd.DataFrame:
    """Weeks with a missing EIA value in the panel, after each column starts.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    names : list of str
        Weekly series.

    Returns
    -------
    pandas.DataFrame
        Per series: `first_week`, `n_weeks_after_start`, `n_missing_after_start`,
        `missing_weeks`.
    """
    rows = []
    for name in names:
        values = panel[name]
        present = values.dropna()
        if present.empty:
            rows.append({"metric": name, "first_week": None, "n_weeks_after_start": 0,
                         "n_missing_after_start": 0, "missing_weeks": ""})
            continue
        after_start = values.loc[present.index.min():]
        missing = after_start.index[after_start.isna()]
        rows.append({
            "metric": name,
            "first_week": present.index.min().date(),
            "n_weeks_after_start": len(after_start),
            "n_missing_after_start": len(missing),
            "missing_weeks": ", ".join(d.strftime("%Y-%m-%d") for d in missing),
        })
    return pd.DataFrame(rows)


def log_rv_gap_to_next(panel: pd.DataFrame, name: str = "wti",
                       week: str = NEGATIVE_PRICE_WEEK) -> dict:
    """How far the highest week's log_rv stands above the next-highest.

    A gap of g log points is a variance exp(g) times larger.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    name : str
        Price series.
    week : str
        The week expected to be highest (the negative-price week).

    Returns
    -------
    dict
        Highest and next week with their `log_rv`, `gap_log_points`,
        `times_larger`, and whether the highest is `week`.
    """
    column = f"{name}_log_rv"
    ranked = panel[column].dropna().sort_values(ascending=False)
    target = pd.Timestamp(week)
    top_week, top_value = ranked.index[0], ranked.iloc[0]
    runner_week, runner_value = ranked.index[1], ranked.iloc[1]
    return {
        "series": name,
        "highest_week": top_week.date(),
        "highest_log_rv": round(float(top_value), 3),
        "next_week": runner_week.date(),
        "next_log_rv": round(float(runner_value), 3),
        "gap_log_points": round(float(top_value - runner_value), 3),
        "times_larger": round(float(np.exp(top_value - runner_value)), 2),
        "asked_week_is_highest": bool(top_week == target),
    }


def most_volatile_weeks(panel: pd.DataFrame, name: str = "wti", n: int = 10) -> pd.DataFrame:
    """The `n` weeks with the highest log realised variance.

    Parameters
    ----------
    panel : pandas.DataFrame
        The weekly panel.
    name : str
        Price series.
    n : int
        Number of weeks.

    Returns
    -------
    pandas.DataFrame
        `log_rv`, `rvol_ann` (annualised %), `n_days` and `ret_w` of those weeks.
    """
    columns = [f"{name}_log_rv", f"{name}_rvol_ann", f"{name}_n_days", f"{name}_ret_w"]
    return panel.nlargest(n, f"{name}_log_rv")[columns]
