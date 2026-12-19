"""Forecast target and features, one row per week ending Friday.

Used by `notebooks/02_prepare_data.ipynb` (features part) and, for its
robustness variants, `notebooks/03_analysis.ipynb`.

Each row holds only information known at the close of Friday t; the target is
next week's volatility.

* target `y = log_rv` of week t+1 (log scale) and `y_var = rv_adj` of week t+1
  (variance scale, for QLIKE); the same for Brent;
* HAR inputs: past volatility over 1, 4 and 12 weeks, in logs (Corsi, 2009);
* 12 oil-market features from the EIA weekly series, aligned so week t sees
  only an EIA week published by Friday t;
* `expiry_next_week`, from the WTI futures calendar, known years in advance.

Order in which `build_features` uses the functions:

1. `eia_history`, `seasonal_average`, `build_oil_features`;
2. `cleaning.align_eia_to_weeks` (reused, not copied), `last_trading_days`,
   `expiry_next_week`, `build_targets`, `build_har_inputs`;
3. `assign_splits`, then on training rows only: `fit_standard_scaler`
   (Lecture 6), `fit_clip_limits`, `drift_report`, `apply_clipping`;
4. `fit_pca`, `pca_scores`, `pca_loadings` (Lecture 11);
5. `regime_inputs`, `regime_bic_table`, `regime_stability_table`,
   `choose_regime_count`, `fit_regimes`, `regime_labels` (Lecture 12).

Rules: no look-ahead (EIA release lag, seasonal averages from earlier years
only); everything is fitted on training rows; the feature list is frozen in
`config.py`.

References
----------
Corsi (2009), Journal of Financial Econometrics 7(2), 174-196.
Geman & Ohana (2009), Energy Economics 31(4), 576-585.
Kass & Raftery (1995), Journal of the American Statistical Association 90, 773-795.
Pindyck (2001), The Energy Journal 22(3), 1-29.

Written with the help of Claude (Anthropic), which was asked to produce the
feature construction, the expiry calendar, the training-only scaling and
clipping, the PCA and the regime code for this project (declared in the paper
appendix).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cleaning as cl
from .config import (CHANGE_HORIZON_WEEKS, CLIP_PERCENTILES,
                     CONTINUOUS_FEATURES, DAYS_PER_CALENDAR_WEEK,
                     DRIFT_FLAG_PCT, EIA_RELEASE_LAG_DAYS,
                     EXPIRY_BUSINESS_DAYS_BEFORE,
                     EXPIRY_BUSINESS_DAYS_BEFORE_IF_HOLIDAY,
                     EXPIRY_REFERENCE_DAY, HAR_WINDOWS,
                     MAX_FORWARD_FILL_WEEKS, NEXT_WEEK_FIRST_DAY_OFFSET,
                     NEXT_WEEK_LAST_DAY_OFFSET, OIL_FEATURES,
                     PCA_VARIANCE_TARGET, RANDOM_STATE, REGIME_BIC_MARGIN,
                     REGIME_COVARIANCE_TYPE, REGIME_INPUTS, REGIME_K_VALUES,
                     REGIME_N_INIT, REGIME_STABILITY_MIN, REGIME_STABILITY_SEEDS,
                     SEASONAL_MIN_VALUES,
                     SEASONAL_WEEK_WINDOW, SEASONAL_YEARS, SPLIT_NAMES,
                     TEST_END, TRAIN_END, VALID_END, YEAR_HORIZON_WEEKS)
from .data_utils import read_series

# Every modelling constant lives in config.py; nothing is set here.
# The seeds used for the regime stability check are derived from how many are
# wanted, so the count is the only choice to make.
STABILITY_SEEDS = tuple(range(REGIME_STABILITY_SEEDS))


# ---------------------------------------------------------------------------
# 1. The seasonal average: "normal for this time of year", from the past only
# ---------------------------------------------------------------------------

def _week_positions(index: pd.DatetimeIndex) -> tuple[dict, list]:
    """Map each (ISO year, ISO week) to its position on the weekly grid.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Weekly dates in order.

    Returns
    -------
    by_key : dict
        (iso_year, iso_week) -> integer position.
    keys : list of tuple
        The (iso_year, iso_week) of each position.
    """
    calendar = index.isocalendar()
    keys = list(zip(calendar["year"].astype(int), calendar["week"].astype(int)))
    return {key: position for position, key in enumerate(keys)}, keys


def _seasonal_positions(by_key: dict, iso_year: int, iso_week: int,
                        own_position: int, years: int, week_window: int) -> list[int]:
    """Positions of the comparable weeks in the previous years.

    The same ISO week is found in each earlier year and its neighbours are taken
    by position, so "the same week plus or minus one" wraps correctly across New
    Year (week 1 reaches back into week 52 or 53). Only positions strictly before
    the target are returned, so a seasonal average never contains the present or
    the future.

    Parameters
    ----------
    by_key : dict
        From `_week_positions`.
    iso_year, iso_week : int
        The week being described.
    own_position : int
        Its position on the grid.
    years : int
        How many earlier years.
    week_window : int
        Weeks either side.

    Returns
    -------
    list of int
        Grid positions to average.
    """
    positions = []
    for back in range(1, years + 1):
        anchor = by_key.get((iso_year - back, iso_week))
        if anchor is None and iso_week >= 53:
            anchor = by_key.get((iso_year - back, 52))
        if anchor is None:
            continue
        for offset in range(-week_window, week_window + 1):
            candidate = anchor + offset
            # strictly before the week described: no seasonal norm uses the present
            if 0 <= candidate < own_position:
                positions.append(candidate)
    return positions


def seasonal_average(values: pd.Series,
                     years: int = SEASONAL_YEARS,
                     week_window: int = SEASONAL_WEEK_WINDOW,
                     min_values: int = SEASONAL_MIN_VALUES) -> pd.Series:
    """What this week of the year usually looks like, from earlier years only.

    Averages the same ISO week, plus or minus `week_window` weeks, over the
    previous `years` years: at most 15 values. Fewer than `min_values` gives NaN.

    Parameters
    ----------
    values : pandas.Series
        Weekly EIA series (or its change), indexed by week-ending Friday.
    years, week_window, min_values : int
        From `config.SEASONAL_*`.

    Returns
    -------
    pandas.Series
        The seasonal norm, same index and units as `values`.
    """
    by_key, keys = _week_positions(values.index)
    data = values.to_numpy(dtype="float64")

    averages = []
    for own_position, (iso_year, iso_week) in enumerate(keys):
        positions = _seasonal_positions(by_key, iso_year, iso_week,
                                        own_position, years, week_window)
        collected = data[positions]
        collected = collected[~np.isnan(collected)]
        averages.append(collected.mean() if collected.size >= min_values else np.nan)

    return pd.Series(averages, index=values.index, name=f"{values.name}_seasonal")


def seasonal_average_sources(values: pd.Series, week: pd.Timestamp,
                             years: int = SEASONAL_YEARS,
                             week_window: int = SEASONAL_WEEK_WINDOW) -> pd.DataFrame:
    """The individual values behind one seasonal average, for the hand-check.

    Parameters
    ----------
    values : pandas.Series
        Weekly EIA series.
    week : pandas.Timestamp
        The EIA week being described.
    years, week_window : int
        As in `seasonal_average`.

    Returns
    -------
    pandas.DataFrame
        Indexed by date, with `iso_year`, `iso_week` and `value` of every value
        used, so a reader can confirm they all come from earlier years.
    """
    by_key, keys = _week_positions(values.index)
    calendar = values.index.isocalendar()
    own_position = values.index.get_loc(week)
    iso_year = int(calendar.loc[week, "year"])
    iso_week = int(calendar.loc[week, "week"])

    positions = _seasonal_positions(by_key, iso_year, iso_week,
                                    own_position, years, week_window)
    return pd.DataFrame({
        "date": values.index[positions],
        "iso_year": [keys[i][0] for i in positions],
        "iso_week": [keys[i][1] for i in positions],
        "value": values.to_numpy()[positions],
    }).set_index("date")


# ---------------------------------------------------------------------------
# 2. The EIA series, on a complete weekly grid
# ---------------------------------------------------------------------------

def eia_history(names: list[str] | None = None,
                max_ffill: int = MAX_FORWARD_FILL_WEEKS) -> pd.DataFrame:
    """The full EIA weekly history on a complete Friday grid, lightly filled.

    The features need the whole history (seasonal averages reach five years
    back). A week EIA skipped becomes a visible gap; a gap of
    `MAX_FORWARD_FILL_WEEKS` week is carried forward from the week before, never
    from later; longer gaps stay missing.

    Parameters
    ----------
    names : list of str, optional
        Weekly series; default all 11.
    max_ffill : int
        Longest gap carried forward, in weeks.

    Returns
    -------
    pandas.DataFrame
        Index `eia_week` (week-ending Friday); one column per series in its
        original EIA units.
    """
    names = cl.EIA_NAMES if names is None else names
    series = {name: read_series(name) for name in names}
    first = min(s.dropna().index.min() for s in series.values())
    last = max(s.dropna().index.max() for s in series.values())
    grid = pd.date_range(first, last, freq=cl.WEEK_FREQ)

    filled = {}
    for name, values in series.items():
        on_grid = values.reindex(grid)
        # ffill uses the previous week only: never a future value
        filled[name] = on_grid.ffill(limit=max_ffill)
    return pd.DataFrame(filled).rename_axis("eia_week")


# ---------------------------------------------------------------------------
# 3. The 12 oil-market features, on the EIA week index
# ---------------------------------------------------------------------------

def build_oil_features(history: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 12 oil-market features, indexed by EIA week.

    Levels are avoided: production doubled, exports opened in 2015 and the SPR was
    drawn down in 2022, so a model on levels would learn trends. Three shapes:
    **surprise** (change minus the usual change for the week of the year: the
    news), **deviation** (level over the usual level, minus 1: scarcity, the
    quantity the theory of storage links to volatility, Pindyck 2001; Geman &
    Ohana 2009), and plain **changes** where no seasonal norm fits.

    Parameters
    ----------
    history : pandas.DataFrame, optional
        Output of `eia_history`.

    Returns
    -------
    pandas.DataFrame
        Index `eia_week`; columns `config.OIL_FEATURES`. Surprises and changes in
        thousand barrels (or thousand barrels a day), deviations as fractions,
        utilisation in percentage points, demand change as a fraction.
    """
    history = eia_history() if history is None else history
    features = {}

    # (a) surprises: the change in stocks against the usual change
    for name, column in (("crude", "crude_stocks"),
                         ("gasoline", "gasoline_stocks"),
                         ("distillate", "distillate_stocks")):
        change = history[column].diff().rename(f"{column}_change")
        features[f"{name}_surprise"] = change - seasonal_average(change)

        # (b) scarcity: the level against the usual level, as a fraction
        level = history[column]
        usual = seasonal_average(level)
        features[f"{name}_deviation"] = level / usual - 1

    # (c) flows and the other stocks
    features["cushing_change"] = history["cushing_stocks"].diff()
    features["spr_change"] = history["spr_stocks"].diff()
    # weekly production is a rounded estimate, so a 4-week difference is steadier
    features["production_change"] = history["crude_production"].diff(CHANGE_HORIZON_WEEKS)

    utilization = history["refinery_utilization"]
    features["utilization_surprise"] = utilization - seasonal_average(utilization)

    net_imports = (history["crude_imports"] - history["crude_exports"]).rename("net_imports")
    net_imports_average = net_imports.rolling(CHANGE_HORIZON_WEEKS).mean()
    features["net_imports_change"] = (net_imports_average
                                      - net_imports_average.shift(CHANGE_HORIZON_WEEKS))

    demand_average = history["product_supplied"].rolling(CHANGE_HORIZON_WEEKS).mean()
    features["demand_change"] = (demand_average
                                 / demand_average.shift(YEAR_HORIZON_WEEKS) - 1)

    frame = pd.DataFrame(features)[OIL_FEATURES]
    return frame.rename_axis("eia_week")


# ---------------------------------------------------------------------------
# 4. The WTI futures expiry calendar
# ---------------------------------------------------------------------------

def business_days(name: str = "wti") -> pd.DatetimeIndex:
    """The days the market traded, taken as the days with a WTI spot price.

    Parameters
    ----------
    name : str
        Price series.

    Returns
    -------
    pandas.DatetimeIndex
        Trading days.
    """
    return pd.DatetimeIndex(read_series(name).dropna().index)


def last_trading_days(days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """The last trading day of every WTI front-month contract.

    Contract rule: trading stops `EXPIRY_BUSINESS_DAYS_BEFORE` business days
    before the 25th of the month before delivery, or one more when the 25th is
    not a business day. Example: the May 2020 contract is governed by
    25 April 2020, a Saturday, so trading stopped four business days earlier,
    on 21 April 2020, the day after the spot price settled at -36.98.

    Parameters
    ----------
    days : pandas.DatetimeIndex, optional
        Business days; default the WTI trading days.

    Returns
    -------
    pandas.DataFrame
        One row per delivery month: `delivery_month`, `reference_25th`,
        `25th_is_business_day`, `business_days_back`, `last_trading_day`.
    """
    days = business_days() if days is None else days
    trading = pd.DatetimeIndex(sorted(days))

    rows = []
    # a reference 25th in month M governs the contract delivered in month M+1
    months = pd.date_range(trading.min(), trading.max(), freq="MS")
    for month_start in months:
        reference = month_start + pd.Timedelta(days=EXPIRY_REFERENCE_DAY - 1)
        is_business = reference in trading
        before = trading[trading < reference]
        steps = (EXPIRY_BUSINESS_DAYS_BEFORE if is_business
                 else EXPIRY_BUSINESS_DAYS_BEFORE_IF_HOLIDAY)
        if len(before) < steps:
            continue
        last_day = before[-steps]
        delivery = (month_start + pd.offsets.MonthBegin(1))
        rows.append({
            "delivery_month": delivery.strftime("%Y-%m"),
            "reference_25th": reference,
            "25th_is_business_day": is_business,
            "business_days_back": steps,
            "last_trading_day": last_day,
        })
    return pd.DataFrame(rows)


def expiry_next_week(week_index: pd.DatetimeIndex,
                     expiries: pd.DataFrame | None = None) -> pd.Series:
    """1 when a contract's last trading day falls in week t+1, else 0.

    Week t+1 runs from the Monday after Friday t to the next Friday. The calendar
    is published years ahead, so this is not look-ahead.

    Parameters
    ----------
    week_index : pandas.DatetimeIndex
        Week-ending Fridays.
    expiries : pandas.DataFrame, optional
        Output of `last_trading_days`.

    Returns
    -------
    pandas.Series
        0/1 flag named `expiry_next_week`.
    """
    expiries = last_trading_days() if expiries is None else expiries
    last_days = pd.DatetimeIndex(expiries["last_trading_day"])

    flags = []
    for week in week_index:
        start = week + pd.Timedelta(days=NEXT_WEEK_FIRST_DAY_OFFSET)
        end = week + pd.Timedelta(days=NEXT_WEEK_LAST_DAY_OFFSET)
        flags.append(int(((last_days >= start) & (last_days <= end)).any()))
    return pd.Series(flags, index=week_index, name="expiry_next_week", dtype="int64")


# ---------------------------------------------------------------------------
# 5. Targets and HAR inputs, from the stage 2 panel
# ---------------------------------------------------------------------------

def build_targets(panel: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Next week's volatility, log scale and variance scale.

    `y` is `log_rv` of week t+1 and `y_var` is `rv_adj` of week t+1, shifted back
    one row so they sit next to the features that must predict them.

    Parameters
    ----------
    panel : pandas.DataFrame
        Weekly panel from `cleaning.build_weekly_panel`.
    names : list of str, optional
        Price series; Brent columns get a `brent_` prefix.

    Returns
    -------
    pandas.DataFrame
        `y`, `y_var` (and `brent_y`, `brent_y_var`), indexed by week t.
    """
    names = cl.PRICE_NAMES if names is None else names
    columns = {}
    for name in names:
        prefix = "" if name == "wti" else f"{name}_"
        columns[f"{prefix}y"] = panel[f"{name}_log_rv"].shift(-1)
        columns[f"{prefix}y_var"] = panel[f"{name}_rv_adj"].shift(-1)
    return pd.DataFrame(columns, index=panel.index)


def build_har_inputs(panel: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Past volatility over 1, 4 and 12 weeks, in logs (Corsi, 2009).

    Each is the log of the mean `rv_adj` over a window ending at week t, so only
    observed volatility is used, on the same log scale as the target.

    Parameters
    ----------
    panel : pandas.DataFrame
        Weekly panel.
    names : list of str, optional
        Price series.

    Returns
    -------
    pandas.DataFrame
        `har_w`, `har_m`, `har_q` (log scale), with `brent_` versions.
    """
    names = cl.PRICE_NAMES if names is None else names
    columns = {}
    for name in names:
        prefix = "" if name == "wti" else f"{name}_"
        variance = panel[f"{name}_rv_adj"]
        for column, window in HAR_WINDOWS.items():
            rolling = variance.rolling(window, min_periods=window).mean()
            columns[f"{prefix}{column}"] = np.log(rolling)
    return pd.DataFrame(columns, index=panel.index)


# ---------------------------------------------------------------------------
# 6. Splits
# ---------------------------------------------------------------------------

def assign_splits(week_index: pd.DatetimeIndex,
                  train_end: str = TRAIN_END,
                  valid_end: str = VALID_END,
                  test_end: str = TEST_END) -> pd.Series:
    """Label each week train / validation / test / final by the date of week t.

    Chronological, never random (unlike the random split of Lecture 4):
    shuffling a time series would let a model learn from the future.

    Parameters
    ----------
    week_index : pandas.DatetimeIndex
        Week-ending Fridays.
    train_end, valid_end, test_end : str
        Upper bounds from `config.py`.

    Returns
    -------
    pandas.Series
        The split label of each week.
    """
    labels = pd.Series("final", index=week_index, name="split", dtype="object")
    labels[week_index <= pd.Timestamp(train_end)] = "train"
    labels[(week_index > pd.Timestamp(train_end))
           & (week_index <= pd.Timestamp(valid_end))] = "validation"
    labels[(week_index > pd.Timestamp(valid_end))
           & (week_index <= pd.Timestamp(test_end))] = "test"
    return labels


# ---------------------------------------------------------------------------
# 7. Scaling, drift check and clipping - all fitted on training rows only
# ---------------------------------------------------------------------------

def fit_standard_scaler(frame: pd.DataFrame, train_mask: pd.Series,
                        columns: list[str] | None = None):
    """Lecture 6: fit z = (x - mean) / sd on the TRAINING rows only.

    Uses `sklearn.preprocessing.StandardScaler`, whose standard deviation divides
    by n as in the lecture. Fitting on training rows keeps later years out of the
    model.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature table.
    train_mask : pandas.Series of bool
        Training rows.
    columns : list of str, optional
        Features to scale; default `CONTINUOUS_FEATURES`.

    Returns
    -------
    scaler : sklearn.preprocessing.StandardScaler
        The fitted scaler.
    params : pandas.DataFrame
        `feature`, `train_mean`, `train_std` (feature units), `n_train`.
    """
    from sklearn.preprocessing import StandardScaler

    columns = CONTINUOUS_FEATURES if columns is None else columns
    scaler = StandardScaler().fit(frame.loc[train_mask, columns])
    params = pd.DataFrame({
        "feature": columns,
        "train_mean": scaler.mean_,
        "train_std": scaler.scale_,
        "n_train": int(train_mask.sum()),
    })
    return scaler, params


def fit_scaler(frame: pd.DataFrame, train_mask: pd.Series,
               columns: list[str] | None = None) -> pd.DataFrame:
    """Training mean and standard deviation of each feature, as a table.

    Parameters
    ----------
    frame, train_mask, columns
        As in `fit_standard_scaler`.

    Returns
    -------
    pandas.DataFrame
        The `params` table of `fit_standard_scaler`.
    """
    return fit_standard_scaler(frame, train_mask, columns=columns)[1]


def apply_scaler(frame: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """Standardise features with a saved table of training means and deviations.

    Takes the table rather than the fitted object, so a scaling can be reproduced
    from the CSV alone; a zero deviation is replaced by 1, as `StandardScaler`
    does.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature table.
    params : pandas.DataFrame
        Output of `fit_scaler`.

    Returns
    -------
    pandas.DataFrame
        One `<feature>_z` column per feature, in standard deviations.
    """
    scaled = {}
    for _, row in params.iterrows():
        name, std = row["feature"], row["train_std"]
        scaled[f"{name}_z"] = (frame[name] - row["train_mean"]) / (std if std else 1.0)
    return pd.DataFrame(scaled, index=frame.index)


def fit_clip_limits(scaled: pd.DataFrame, train_mask: pd.Series,
                    percentiles: tuple[float, float] = CLIP_PERCENTILES) -> pd.DataFrame:
    """The training percentile range used for the drift check and for clipping.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised features.
    train_mask : pandas.Series of bool
        Training rows.
    percentiles : tuple of float
        Lower and upper percentile.

    Returns
    -------
    pandas.DataFrame
        `feature`, `lower`, `upper` (standard deviations), `percentile_low`,
        `percentile_high`.
    """
    low, high = percentiles
    train = scaled.loc[train_mask]
    return pd.DataFrame({
        "feature": list(scaled.columns),
        "lower": train.quantile(low / 100).to_numpy(),
        "upper": train.quantile(high / 100).to_numpy(),
        "percentile_low": low,
        "percentile_high": high,
    })


def drift_report(scaled: pd.DataFrame, splits: pd.Series, limits: pd.DataFrame,
                 threshold: float = DRIFT_FLAG_PCT) -> pd.DataFrame:
    """Share of each period's values outside the training range.

    A feature often outside the range it was trained on has drifted: the model
    would be extrapolating there.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised features.
    splits : pandas.Series
        Split label of each week.
    limits : pandas.DataFrame
        Output of `fit_clip_limits`.
    threshold : float
        Flag level, in percent.

    Returns
    -------
    pandas.DataFrame
        `feature`, `pct_outside_<split>` for every split (percent), `flagged`.
    """
    rows = []
    for _, limit in limits.iterrows():
        name = limit["feature"]
        values = scaled[name]
        outside = (values < limit["lower"]) | (values > limit["upper"])
        row = {"feature": name}
        for split in SPLIT_NAMES:
            mask = splits == split
            row[f"pct_outside_{split}"] = round(
                100 * float(outside[mask].mean()) if mask.any() else np.nan, 2)
        row["flagged"] = bool(
            max(row["pct_outside_validation"], row["pct_outside_test"]) > threshold)
        rows.append(row)
    return pd.DataFrame(rows)


def apply_clipping(scaled: pd.DataFrame, limits: pd.DataFrame
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clip each standardised feature to its training range.

    A linear model meeting an unprecedented value would give an absurd forecast;
    clipping treats an extreme week as "extreme" instead. Targets are never
    clipped.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised features.
    limits : pandas.DataFrame
        Output of `fit_clip_limits`.

    Returns
    -------
    clipped : pandas.DataFrame
        Clipped features, standard deviations.
    counts : pandas.DataFrame
        Values clipped low, high and in total, per feature.
    """
    clipped = scaled.copy()
    counts = []
    for _, limit in limits.iterrows():
        name = limit["feature"]
        below = scaled[name] < limit["lower"]
        above = scaled[name] > limit["upper"]
        # limits come from training rows only, so clipping uses no later information
        clipped[name] = scaled[name].clip(limit["lower"], limit["upper"])
        counts.append({"feature": name, "n_clipped_low": int(below.sum()),
                       "n_clipped_high": int(above.sum()),
                       "n_clipped": int((below | above).sum())})
    return clipped, pd.DataFrame(counts)


def clipped_counts_by_split(scaled: pd.DataFrame, limits: pd.DataFrame,
                            splits: pd.Series) -> pd.DataFrame:
    """How many values of each feature were clipped, split by split.

    Parameters
    ----------
    scaled, limits, splits
        As in `drift_report`.

    Returns
    -------
    pandas.DataFrame
        `feature` and `n_clipped_<split>` for every split.
    """
    rows = []
    for _, limit in limits.iterrows():
        name = limit["feature"]
        outside = (scaled[name] < limit["lower"]) | (scaled[name] > limit["upper"])
        row = {"feature": name}
        for split in SPLIT_NAMES:
            row[f"n_clipped_{split}"] = int(outside[splits == split].sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. PCA on the oil-market features
# ---------------------------------------------------------------------------

def fit_pca(clipped: pd.DataFrame, train_mask: pd.Series,
            target: float = PCA_VARIANCE_TARGET,
            oil_features: list[str] | None = None):
    """Lecture 11: PCA on the TRAINING rows of the oil-market features.

    `sklearn.decomposition.PCA`: loadings are `components_` (eigenvectors of the
    training covariance matrix), variance shares `explained_variance_ratio_`.
    Only the oil features go in, so `full_pca` still isolates the EIA data.

    Parameters
    ----------
    clipped : pandas.DataFrame
        Standardised, clipped features.
    train_mask : pandas.Series of bool
        Training rows.
    target : float
        Share of variance to reach.
    oil_features : list of str, optional
        Features to include; default `OIL_FEATURES`.

    Returns
    -------
    model : sklearn.decomposition.PCA
        Fitted PCA.
    n_target, n_90 : int
        Components reaching `target` and reaching 90%.
    columns : list of str
        The `_z` columns used.
    """
    from sklearn.decomposition import PCA

    oil_features = OIL_FEATURES if oil_features is None else oil_features
    columns = [f"{name}_z" for name in oil_features]
    model = PCA(random_state=RANDOM_STATE).fit(clipped.loc[train_mask, columns])
    cumulative = np.cumsum(model.explained_variance_ratio_)
    n_target = int(np.searchsorted(cumulative, target) + 1)
    n_90 = int(np.searchsorted(cumulative, 0.90) + 1)
    return model, n_target, n_90, columns


def pca_scores(model, clipped: pd.DataFrame, columns: list[str],
               n_components: int) -> pd.DataFrame:
    """The component scores pc1..pck for every week.

    Parameters
    ----------
    model : sklearn.decomposition.PCA
        Fitted PCA.
    clipped : pandas.DataFrame
        Standardised, clipped features.
    columns : list of str
        Columns the PCA was fitted on.
    n_components : int
        Components kept.

    Returns
    -------
    pandas.DataFrame
        `pc1`..`pck`, indexed by week.
    """
    scores = model.transform(clipped[columns])[:, :n_components]
    return pd.DataFrame(
        scores, index=clipped.index,
        columns=[f"pc{i}" for i in range(1, n_components + 1)])


def pca_loadings(model, columns: list[str], n_components: int) -> pd.DataFrame:
    """The loadings: how each feature contributes to each kept component.

    Parameters
    ----------
    model : sklearn.decomposition.PCA
        Fitted PCA.
    columns : list of str
        Columns the PCA was fitted on.
    n_components : int
        Components kept.

    Returns
    -------
    pandas.DataFrame
        Index `feature`; columns `pc1`..`pck` (entries of unit-length
        eigenvectors).
    """
    loadings = pd.DataFrame(
        model.components_[:n_components].T,
        index=[c.removesuffix("_z") for c in columns],
        columns=[f"pc{i}" for i in range(1, n_components + 1)])
    return loadings.rename_axis("feature")


def pca_variance_table(model) -> pd.DataFrame:
    """Variance explained by each component, and cumulatively.

    Parameters
    ----------
    model : sklearn.decomposition.PCA
        Fitted PCA.

    Returns
    -------
    pandas.DataFrame
        `component`, `explained_variance_pct`, `cumulative_pct` (percent).
    """
    ratio = model.explained_variance_ratio_
    return pd.DataFrame({
        "component": [f"pc{i}" for i in range(1, len(ratio) + 1)],
        "explained_variance_pct": (100 * ratio).round(2),
        "cumulative_pct": (100 * np.cumsum(ratio)).round(2),
    })


def name_components(loadings: pd.DataFrame, n_top: int = 3) -> pd.DataFrame:
    """List each component's largest loadings, as a basis for naming it.

    Parameters
    ----------
    loadings : pandas.DataFrame
        Output of `pca_loadings`.
    n_top : int
        Loadings to show per component.

    Returns
    -------
    pandas.DataFrame
        `component`, `top_loadings`.
    """
    rows = []
    for component in loadings.columns:
        column = loadings[component]
        top = column.abs().nlargest(n_top).index
        description = ", ".join(
            f"{name} {column[name]:+.2f}" for name in top)
        rows.append({"component": component, "top_loadings": description})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Regimes: a Gaussian mixture on past volatility and the weekly return
# ---------------------------------------------------------------------------

def regime_inputs(frame: pd.DataFrame, train_mask: pd.Series,
                  columns: list[str] | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardise the mixture's inputs with TRAINING statistics.

    The inputs are week t's own past volatility and weekly return, so a regime
    label uses nothing beyond Friday t.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature table.
    train_mask : pandas.Series of bool
        Training rows.
    columns : list of str, optional
        Inputs; default `REGIME_INPUTS`.

    Returns
    -------
    scaled : pandas.DataFrame
        `<input>_z` columns, standard deviations.
    params : pandas.DataFrame
        The scaler parameters.
    """
    columns = REGIME_INPUTS if columns is None else columns
    scaler, params = fit_standard_scaler(frame, train_mask, columns=columns)
    scaled = pd.DataFrame(scaler.transform(frame[columns]), index=frame.index,
                          columns=[f"{name}_z" for name in columns])
    return scaled, params


def regime_bic_table(scaled: pd.DataFrame, train_mask: pd.Series,
                     k_values: tuple[int, ...] = REGIME_K_VALUES,
                     margin: float = REGIME_BIC_MARGIN) -> tuple[pd.DataFrame, int]:
    """Lecture 12: fit the EM mixture for each K on TRAINING rows and report BIC.

    `sklearn.mixture.GaussianMixture` is fitted by expectation-maximisation.
    Its `.bic()` is -2 times the lecture's criterion `L - (p/2) log n`, so lower
    is better here.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised inputs.
    train_mask : pandas.Series of bool
        Training rows.
    k_values : tuple of int
        Candidate numbers of regimes.
    margin : float
        BIC margin for the BIC-only choice.

    Returns
    -------
    table : pandas.DataFrame
        `k`, `bic`, `aic`, `converged`, `bic_minus_best`.
    chosen : int
        Smallest K within `margin` of the best BIC (reported, not used alone).
    """
    from sklearn.mixture import GaussianMixture

    train = scaled.loc[train_mask].to_numpy()
    rows = []
    for k in k_values:
        model = GaussianMixture(n_components=k,
                                covariance_type=REGIME_COVARIANCE_TYPE,
                                n_init=REGIME_N_INIT,
                                random_state=RANDOM_STATE).fit(train)
        rows.append({"k": k, "bic": float(model.bic(train)),
                     "aic": float(model.aic(train)),
                     "converged": bool(model.converged_)})
    table = pd.DataFrame(rows)
    best = table["bic"].min()
    table["bic_minus_best"] = (table["bic"] - best).round(2)
    chosen = int(table.loc[table["bic_minus_best"] <= margin, "k"].min())
    return table, chosen


def fit_regimes(scaled: pd.DataFrame, train_mask: pd.Series, n_regimes: int,
                random_state: int = RANDOM_STATE):
    """Lecture 12: fit a K-regime mixture on TRAINING rows, ordered by calmness.

    Components come out in arbitrary order, so they are renumbered by mean
    standardised `har_w`: regime 0 is always the calmest.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised inputs; column 0 is `har_w`.
    train_mask : pandas.Series of bool
        Training rows.
    n_regimes : int
        K.
    random_state : int
        Seed.

    Returns
    -------
    model : sklearn.mixture.GaussianMixture
        Fitted mixture.
    order : numpy.ndarray
        Component order from calmest to most turbulent.
    """
    from sklearn.mixture import GaussianMixture

    model = GaussianMixture(n_components=n_regimes,
                            covariance_type=REGIME_COVARIANCE_TYPE,
                            n_init=REGIME_N_INIT, random_state=random_state)
    model.fit(scaled.loc[train_mask].to_numpy())
    # column 0 of the inputs is har_w
    order = np.argsort(model.means_[:, 0])
    return model, order


def regime_labels(model, order: np.ndarray, scaled: pd.DataFrame) -> pd.DataFrame:
    """Regime probabilities and the most likely regime, for every week.

    Lecture 12: `predict_proba` gives the EM responsibilities.

    Parameters
    ----------
    model : sklearn.mixture.GaussianMixture
        Fitted mixture.
    order : numpy.ndarray
        Component order from calmest to most turbulent, from `fit_regimes`.
    scaled : pandas.DataFrame
        Standardised inputs.

    Returns
    -------
    pandas.DataFrame
        `regime_p0`..`regime_p<K-1>` (probabilities) and `regime` (0 = calmest).
    """
    probabilities = model.predict_proba(scaled.to_numpy())[:, order]
    columns = {f"regime_p{i}": probabilities[:, i] for i in range(probabilities.shape[1])}
    frame = pd.DataFrame(columns, index=scaled.index)
    frame["regime"] = probabilities.argmax(axis=1)
    return frame


def regime_stability(scaled: pd.DataFrame, train_mask: pd.Series, n_regimes: int,
                     seeds: tuple[int, ...] = STABILITY_SEEDS) -> dict:
    """Share of training weeks given the same regime by every seed, for one K.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised inputs.
    train_mask : pandas.Series of bool
        Training rows.
    n_regimes : int
        K.
    seeds : tuple of int
        Seeds to compare.

    Returns
    -------
    dict
        `n_seeds`, `n_train_weeks`, `share_same_label`, `n_disagreeing_weeks`.
    """
    label_sets = []
    for seed in seeds:
        model, order = fit_regimes(scaled, train_mask, n_regimes, random_state=seed)
        labels = regime_labels(model, order, scaled.loc[train_mask])["regime"]
        label_sets.append(labels)

    stacked = pd.concat(label_sets, axis=1)
    agree = stacked.nunique(axis=1) == 1
    return {"n_seeds": len(seeds), "n_train_weeks": int(len(stacked)),
            "share_same_label": round(float(agree.mean()), 4),
            "n_disagreeing_weeks": int((~agree).sum())}


def regime_stability_table(scaled: pd.DataFrame, train_mask: pd.Series,
                           k_values: tuple[int, ...] = REGIME_K_VALUES,
                           seeds: tuple[int, ...] = STABILITY_SEEDS) -> pd.DataFrame:
    """Stability of every candidate K across seeds.

    `share_same_label` is the share of training weeks given the same regime by all
    seeds; `mean_ari` is the adjusted Rand index against the first seed, which
    ignores how regimes are numbered.

    Parameters
    ----------
    scaled : pandas.DataFrame
        Standardised inputs.
    train_mask : pandas.Series of bool
        Training rows.
    k_values : tuple of int
        Candidate numbers of regimes.
    seeds : tuple of int
        Seeds to compare.

    Returns
    -------
    pandas.DataFrame
        `k`, `share_same_label`, `mean_ari`, `stable` (reaches
        `REGIME_STABILITY_MIN`).
    """
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for k in k_values:
        label_sets = []
        for seed in seeds:
            model, order = fit_regimes(scaled, train_mask, k, random_state=seed)
            label_sets.append(
                regime_labels(model, order, scaled.loc[train_mask])["regime"].to_numpy())
        stacked = np.vstack(label_sets)
        same = float((stacked == stacked[0]).all(axis=0).mean())
        ari = float(np.mean([adjusted_rand_score(label_sets[0], label_sets[i])
                             for i in range(1, len(seeds))])) if len(seeds) > 1 else 1.0
        rows.append({"k": k, "share_same_label": round(same, 3),
                     "mean_ari": round(ari, 3),
                     "stable": bool(same >= REGIME_STABILITY_MIN)})
    return pd.DataFrame(rows)


def choose_regime_count(bic_table: pd.DataFrame, stability_table: pd.DataFrame,
                        margin: float = REGIME_BIC_MARGIN) -> tuple[pd.DataFrame, int]:
    """Pick K: stability first, then the smallest K near the best BIC.

    BIC alone kept improving up to the largest K tried, but a K whose labels move
    with the seed describes nothing real. Only stable K are eligible; among them
    the smallest within `margin` BIC points of the best eligible BIC is taken
    (Kass & Raftery, 1995).

    Parameters
    ----------
    bic_table : pandas.DataFrame
        Output of `regime_bic_table`.
    stability_table : pandas.DataFrame
        Output of `regime_stability_table`.
    margin : float
        BIC margin.

    Returns
    -------
    table : pandas.DataFrame
        One row per K with BIC, stability, `bic_minus_best_stable`, `chosen`.
    k : int
        The chosen number of regimes.

    Raises
    ------
    ValueError
        If no K passes the stability check.
    """
    table = bic_table.merge(stability_table, on="k")
    eligible = table[table["stable"]]
    if eligible.empty:
        raise ValueError("no number of regimes passes the stability check")
    best = eligible["bic"].min()
    table["bic_minus_best_stable"] = (table["bic"] - best).round(2)
    near_best = eligible[eligible["bic"] - best <= margin]
    chosen = int(near_best["k"].min())
    table["chosen"] = table["k"] == chosen
    return table, chosen


def regime_summary(frame: pd.DataFrame, splits: pd.Series,
                   train_mask: pd.Series) -> pd.DataFrame:
    """Weeks per regime in each split, and next-week volatility on TRAINING rows.

    The target is summarised on training rows only: looking at it by regime in
    later years would be peeking.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature table with a `regime` column.
    splits : pandas.Series
        Split label of each week.
    train_mask : pandas.Series of bool
        Training rows.

    Returns
    -------
    pandas.DataFrame
        One row per regime: `n_<split>` counts, and training means of `har_w`,
        the target (log scale) and annualised volatility (percent).
    """
    rows = []
    for regime in sorted(frame["regime"].unique()):
        mask = frame["regime"] == regime
        row = {"regime": int(regime)}
        for split in SPLIT_NAMES:
            row[f"n_{split}"] = int((mask & (splits == split)).sum())
        train_rows = mask & train_mask
        row["mean_har_w_train"] = round(float(frame.loc[train_rows, "har_w"].mean()), 3)
        row["mean_next_week_y_train"] = round(float(frame.loc[train_rows, "y"].mean()), 3)
        row["mean_next_week_rvol_ann_train"] = round(
            float(100 * np.sqrt(52 * frame.loc[train_rows, "y_var"]).mean()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 10. The main entry point
# ---------------------------------------------------------------------------

def read_panel(path=None) -> pd.DataFrame:
    """The weekly panel written by `02_prepare_data`.

    Parameters
    ----------
    path : path-like, optional
        Default `config.WEEKLY_PANEL_PATH`.

    Returns
    -------
    pandas.DataFrame
        The panel, indexed by week-ending Friday.

    Raises
    ------
    FileNotFoundError
        If the panel has not been written yet.
    """
    from .config import WEEKLY_PANEL_PATH

    path = WEEKLY_PANEL_PATH if path is None else path
    if not pd.io.common.file_exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run notebook 02 (or `python run_all.py --only 02`) first."
        )
    return pd.read_csv(path, parse_dates=["date", "eia_week"], index_col="date")


def build_features(extra_lag_weeks: int = 0, panel: pd.DataFrame | None = None,
                   n_regimes: int | None = None, sample_start: str | None = None,
                   exclude_features: list[str] | None = None) -> dict:
    """Build the whole feature table, and everything fitted along the way.

    Parameters
    ----------
    extra_lag_weeks : int
        Delays the EIA data by whole weeks. 0 is the real timing (week t sees the
        EIA week ending t-7); 1 is a robustness check (t-14).
    panel : pandas.DataFrame, optional
        Weekly panel; default read from disk.
    n_regimes : int, optional
        Overrides K. Left as None, `choose_regime_count` decides: only K stable
        across seeds are eligible, then the smallest near the best BIC.
    sample_start : str, optional
        Starts the sample later than the data allow.
    exclude_features : list of str, optional
        Oil features to leave out. A variant with a different sample or feature
        list refits the scaler, clipping, PCA and mixture on its own training
        rows. The function returns the table and never writes `features.csv`.

    Returns
    -------
    dict
        `features` (the table: targets, raw and `_z` features, PCA scores, regime
        probabilities and labels, `split`, `eia_week`), `sample_start`,
        `dropped_rows`, `splits`, and every fitted object and diagnostic table
        (scaler, clip limits, drift, PCA, regime BIC, stability and selection).

    Raises
    ------
    RuntimeError
        If no week has a complete set of features.
    """
    panel = read_panel() if panel is None else panel
    # 6 days is the real release lag; each extra week shifts it by 7 days
    lag_days = EIA_RELEASE_LAG_DAYS + DAYS_PER_CALENDAR_WEEK * extra_lag_weeks

    excluded = set(exclude_features or ())
    oil_features = [name for name in OIL_FEATURES if name not in excluded]
    continuous = [name for name in CONTINUOUS_FEATURES if name not in excluded]

    # --- the parts that come from the stage 2 panel
    targets = build_targets(panel)
    har = build_har_inputs(panel)

    # --- the oil features, built on the full EIA history and then aligned
    oil_on_eia_weeks = build_oil_features()
    aligned = cl.align_eia_to_weeks(panel.index, oil_on_eia_weeks, lag_days=lag_days)

    # --- the expiry flag, known in advance
    flag = expiry_next_week(panel.index)

    frame = pd.concat(
        [targets, har, aligned, flag,
         panel[["wti_ret_w", "brent_ret_w", "wti_negative_price_week"]]],
        axis=1)

    # --- the modelling sample: every week where all of it exists
    # The modelling sample is defined by the MAIN series, WTI. Brent is a
    # robustness check: its one unusable week (2018-12-28, too few trading days)
    # would otherwise blank brent_har_q for the next 12 weeks and delete the
    # start of the WTI test period with it. Brent columns stay in the file with
    # NaN where they are unavailable, and the Brent run drops its own rows.
    required = (["y", "y_var", "har_w", "har_m", "har_q"]
                + oil_features + ["expiry_next_week", "wti_ret_w"])
    complete = frame[required].notna().all(axis=1)
    if not complete.any():
        raise RuntimeError("no week has a complete set of features")
    # the data decide the earliest usable week; a requested start can only be later
    earliest = frame.index[complete][0]
    sample_start = max(earliest, pd.Timestamp(sample_start)) if sample_start else earliest

    in_window = frame.index >= sample_start
    has_target = frame["y"].notna()
    candidate = in_window & has_target
    dropped = frame.index[candidate & ~complete]

    frame = frame.loc[candidate & complete].copy()
    splits = assign_splits(frame.index)
    frame["split"] = splits
    train_mask = splits == "train"

    # --- scaling, drift, clipping: fitted on training rows only
    # Lecture 6: standardise with StandardScaler, fitted on training rows only
    standard_scaler, scaler = fit_standard_scaler(frame, train_mask, columns=continuous)
    scaled = pd.DataFrame(
        standard_scaler.transform(frame[continuous]), index=frame.index,
        columns=[f"{name}_z" for name in continuous])
    limits = fit_clip_limits(scaled, train_mask)
    drift = drift_report(scaled, splits, limits)
    clipped, clip_counts = apply_clipping(scaled, limits)
    clip_by_split = clipped_counts_by_split(scaled, limits, splits)

    # --- PCA on the oil features only
    pca_model, n_components, n_90, pca_columns = fit_pca(
        clipped, train_mask, oil_features=oil_features)
    scores = pca_scores(pca_model, clipped, pca_columns, n_components)
    loadings = pca_loadings(pca_model, pca_columns, n_components)

    # --- regimes
    regime_scaled, regime_scaler = regime_inputs(frame, train_mask)
    bic_table, k_by_bic = regime_bic_table(regime_scaled, train_mask)
    stability_table = regime_stability_table(regime_scaled, train_mask)
    selection, k_by_rule = choose_regime_count(bic_table, stability_table)
    chosen_k = k_by_rule if n_regimes is None else int(n_regimes)
    mixture, order = fit_regimes(regime_scaled, train_mask, chosen_k)
    regimes = regime_labels(mixture, order, regime_scaled)

    features = pd.concat([frame, clipped, scores, regimes], axis=1)
    features = features.loc[:, ~features.columns.duplicated()]
    summary = regime_summary(features, splits, train_mask)
    stability = regime_stability(regime_scaled, train_mask, chosen_k)

    return {
        "features": features,
        "sample_start": sample_start,
        "dropped_rows": dropped,
        "splits": splits,
        "scaler": scaler,
        "clip_limits": limits,
        "drift": drift,
        "clip_counts": clip_counts,
        "clip_by_split": clip_by_split,
        "pca_model": pca_model,
        "pca_variance": pca_variance_table(pca_model),
        "pca_loadings": loadings,
        "pca_names": name_components(loadings),
        "n_components": n_components,
        "n_components_90": n_90,
        "regime_scaler": regime_scaler,
        "regime_bic": bic_table,
        "regime_stability_table": stability_table,
        "regime_selection": selection,
        "n_regimes": chosen_k,
        "n_regimes_by_bic": k_by_bic,
        "n_regimes_rule": ("stability, then BIC" if n_regimes is None
                           else "set by hand"),
        "regime_summary": summary,
        "regime_stability": stability,
        "extra_lag_weeks": extra_lag_weeks,
        "lag_days": lag_days,
        "oil_features": oil_features,
        "excluded_features": sorted(excluded),
    }
