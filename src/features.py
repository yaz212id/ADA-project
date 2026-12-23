"""Build the oil-market features, scale and clip them, and fit the PCA and the regimes.

Step 2 builds one row per Friday holding only what was known that day: past volatility
over 1, 4 and 12 weeks (Corsi, 2009), the 12 oil-market features from EIA weeks already
published, and the futures-expiry flag. The scaler, clipping limits, PCA (Lecture 11) and
regime mixture (Lecture 12) are fitted on training rows only. Two robustness checks of
step 4 rebuild the table with other settings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data_loader as dl
from .config import (CHANGE_HORIZON_WEEKS, CLIP_PERCENTILES, CONTINUOUS_FEATURES,
                     CORE_FEATURES, DAYS_PER_CALENDAR_WEEK, DRIFT_FLAG_PCT,
                     EIA_RELEASE_LAG_DAYS, EXPIRY_BUSINESS_DAYS_BEFORE,
                     EXPIRY_BUSINESS_DAYS_BEFORE_IF_HOLIDAY, EXPIRY_CHECK_DELIVERY_MONTH,
                     EXPIRY_CHECK_LAST_TRADING_DAY, EXPIRY_REFERENCE_DAY, FEATURES_PATH,
                     FEATURE_DRIFT_PATH, HAND_CHECK_WEEK, HAR_WINDOWS,
                     MAX_FORWARD_FILL_WEEKS, MIN_EIA_LAG_DAYS, NEXT_WEEK_FIRST_DAY_OFFSET,
                     NEXT_WEEK_LAST_DAY_OFFSET, OIL_FEATURES, PCA_VARIANCE_TARGET,
                     RANDOM_STATE, REGIME_BIC_MARGIN, REGIME_COVARIANCE_TYPE,
                     REGIME_INPUTS, REGIME_K_VALUES, REGIME_N_INIT, REGIME_SELECTION_PATH,
                     REGIME_STABILITY_MIN, REGIME_STABILITY_SEEDS, ROLLING_Z_MIN_WEEKS,
                     ROLLING_Z_WEEKS, ROOT, SAMPLE_SPLITS_PATH, SEASONAL_CHECK_WEEKS,
                     SEASONAL_MIN_VALUES, SEASONAL_WEEK_WINDOW, SEASONAL_YEARS,
                     SPLIT_NAMES, TEST_END, TRAIN_END, VALID_END, WEEKLY_PANEL_PATH,
                     WEEK_FREQ, YEAR_HORIZON_WEEKS, feature_sets)
from .data_loader import read_series, require, save_csv


# ---- 1. Seasonal norms ----

def _week_positions(index: pd.DatetimeIndex) -> tuple[dict, list]:
    """Position of each (ISO year, ISO week) on the grid, to find the same week in past years."""
    calendar = index.isocalendar()
    keys = list(zip(calendar["year"].astype(int), calendar["week"].astype(int)))
    return {key: position for position, key in enumerate(keys)}, keys


def _seasonal_positions(by_key: dict, iso_year: int, iso_week: int,
                        own_position: int, years: int, week_window: int) -> list[int]:
    """Positions of the comparable weeks in the previous years, never the current one."""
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
    """What this week of the year usually looks like: stocks are seasonal, so levels mislead."""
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
    """The individual values behind one seasonal average, for the hand-check."""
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


# ---- 2. The oil-market features ----

def eia_history(names: list[str] | None = None,
                max_ffill: int = MAX_FORWARD_FILL_WEEKS) -> pd.DataFrame:
    """The EIA history on a complete Friday grid, so a shift by n rows is a shift by n weeks."""
    names = dl.EIA_NAMES if names is None else names
    series = {name: read_series(name) for name in names}
    first = min(s.dropna().index.min() for s in series.values())
    last = max(s.dropna().index.max() for s in series.values())
    grid = pd.date_range(first, last, freq=WEEK_FREQ)

    filled = {}
    for name, values in series.items():
        on_grid = values.reindex(grid)
        # ffill uses the previous week only: never a future value
        filled[name] = on_grid.ffill(limit=max_ffill)
    return pd.DataFrame(filled).rename_axis("eia_week")


def build_oil_features(history: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 12 oil-market features: surprises, scarcity against the norm, and flows."""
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


def rolling_scores(oil: pd.DataFrame) -> pd.DataFrame:
    """Each oil feature scored against its own last ROLLING_Z_WEEKS weeks, to follow drift (_rz)."""
    # mean and standard deviation from earlier weeks only (shift(1)), at least
    # ROLLING_Z_MIN_WEEKS of them; nothing is clipped
    past = oil.shift(1).rolling(ROLLING_Z_WEEKS, min_periods=ROLLING_Z_MIN_WEEKS)
    # ddof=0, as StandardScaler uses for the main scaling
    spread = past.std(ddof=0).replace(0.0, np.nan)
    return ((oil - past.mean()) / spread).add_suffix("_rz")


# ---- 3. The futures expiry calendar ----

def business_days(name: str = "wti") -> pd.DatetimeIndex:
    """The days the market traded, taken as the days with a WTI spot price."""
    return pd.DatetimeIndex(read_series(name).dropna().index)


def last_trading_days(days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """The last trading day of every WTI contract, because prices can jump at expiry."""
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
    """1 when a contract's last trading day falls in week t+1, else 0."""
    expiries = last_trading_days() if expiries is None else expiries
    last_days = pd.DatetimeIndex(expiries["last_trading_day"])

    flags = []
    for week in week_index:
        start = week + pd.Timedelta(days=NEXT_WEEK_FIRST_DAY_OFFSET)
        end = week + pd.Timedelta(days=NEXT_WEEK_LAST_DAY_OFFSET)
        flags.append(int(((last_days >= start) & (last_days <= end)).any()))
    return pd.Series(flags, index=week_index, name="expiry_next_week", dtype="int64")


# ---- 4. Past volatility and the splits ----

def build_har_inputs(panel: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Past volatility over 1, 4 and 12 weeks: volatility has a long memory (Corsi, 2009)."""
    names = dl.PRICE_NAMES if names is None else names
    columns = {}
    for name in names:
        prefix = "" if name == "wti" else f"{name}_"
        variance = panel[f"{name}_rv_adj"]
        for column, window in HAR_WINDOWS.items():
            rolling = variance.rolling(window, min_periods=window).mean()
            columns[f"{prefix}{column}"] = np.log(rolling)
    return pd.DataFrame(columns, index=panel.index)


def assign_splits(week_index: pd.DatetimeIndex,
                  train_end: str = TRAIN_END,
                  valid_end: str = VALID_END,
                  test_end: str = TEST_END) -> pd.Series:
    """Label each week train / validation / test / final by the date of week t."""
    labels = pd.Series("final", index=week_index, name="split", dtype="object")
    labels[week_index <= pd.Timestamp(train_end)] = "train"
    labels[(week_index > pd.Timestamp(train_end))
           & (week_index <= pd.Timestamp(valid_end))] = "validation"
    labels[(week_index > pd.Timestamp(valid_end))
           & (week_index <= pd.Timestamp(test_end))] = "test"
    return labels


# ---- 5. Scaling, drift and clipping, fitted on training rows ----

def fit_standard_scaler(frame: pd.DataFrame, train_mask: pd.Series,
                        columns: list[str] | None = None):
    """Lecture 6: fit z = (x - mean) / sd on the TRAINING rows only."""
    from sklearn.preprocessing import StandardScaler

    columns = CONTINUOUS_FEATURES if columns is None else columns
    # means and standard deviations from later years would leak the future into the
    # validation and test forecasts, so only training rows set them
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
    """Training mean and standard deviation of each feature, as a table."""
    return fit_standard_scaler(frame, train_mask, columns=columns)[1]


def apply_scaler(frame: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """Standardise with a saved table of training means, for a feature added after step 2."""
    scaled = {}
    for _, row in params.iterrows():
        name, std = row["feature"], row["train_std"]
        scaled[f"{name}_z"] = (frame[name] - row["train_mean"]) / (std if std else 1.0)
    return pd.DataFrame(scaled, index=frame.index)


def fit_clip_limits(scaled: pd.DataFrame, train_mask: pd.Series,
                    percentiles: tuple[float, float] = CLIP_PERCENTILES) -> pd.DataFrame:
    """The training percentile range: a linear model must not extrapolate far beyond it."""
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
    """Share of each period outside the training range, to see which features drifted."""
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
    """Clip each feature to its training range, so one extreme week cannot drive a forecast."""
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


# ---- 6. PCA ----

def fit_pca(clipped: pd.DataFrame, train_mask: pd.Series,
            target: float = PCA_VARIANCE_TARGET,
            oil_features: list[str] | None = None):
    """Lecture 11: PCA on the training rows, to turn 12 correlated features into a few."""
    from sklearn.decomposition import PCA

    oil_features = OIL_FEATURES if oil_features is None else oil_features
    columns = [f"{name}_z" for name in oil_features]
    model = PCA(random_state=RANDOM_STATE).fit(clipped.loc[train_mask, columns])
    # the fewest components that keep the target share of the variance (Lecture 11)
    cumulative = np.cumsum(model.explained_variance_ratio_)
    n_target = int(np.searchsorted(cumulative, target) + 1)
    return model, n_target, columns


def pca_scores(model, clipped: pd.DataFrame, columns: list[str],
               n_components: int) -> pd.DataFrame:
    """The component scores pc1..pck for every week."""
    scores = model.transform(clipped[columns])[:, :n_components]
    return pd.DataFrame(
        scores, index=clipped.index,
        columns=[f"pc{i}" for i in range(1, n_components + 1)])


# ---- 7. Regimes ----

# Every modelling constant lives in config.py; nothing is set here.
# The seeds used for the regime stability check are derived from how many are
# wanted, so the count is the only choice to make.
STABILITY_SEEDS = tuple(range(REGIME_STABILITY_SEEDS))


def regime_inputs(frame: pd.DataFrame, train_mask: pd.Series,
                  columns: list[str] | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardise the mixture's inputs on training rows, so neither dominates the distance."""
    columns = REGIME_INPUTS if columns is None else columns
    scaler, params = fit_standard_scaler(frame, train_mask, columns=columns)
    scaled = pd.DataFrame(scaler.transform(frame[columns]), index=frame.index,
                          columns=[f"{name}_z" for name in columns])
    return scaled, params


def regime_bic_table(scaled: pd.DataFrame, train_mask: pd.Series,
                     k_values: tuple[int, ...] = REGIME_K_VALUES,
                     margin: float = REGIME_BIC_MARGIN) -> tuple[pd.DataFrame, int]:
    """Fit the EM mixture for each K on the training rows and report BIC (Lecture 12)."""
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
    # a smaller K is preferred when its BIC is as good: fewer parameters, same fit
    table["bic_minus_best"] = (table["bic"] - best).round(2)
    chosen = int(table.loc[table["bic_minus_best"] <= margin, "k"].min())
    return table, chosen


def fit_regimes(scaled: pd.DataFrame, train_mask: pd.Series, n_regimes: int,
                random_state: int = RANDOM_STATE):
    """Lecture 12: a K-regime Gaussian mixture on training rows, ordered from calm to turbulent."""
    from sklearn.mixture import GaussianMixture

    model = GaussianMixture(n_components=n_regimes,
                            covariance_type=REGIME_COVARIANCE_TYPE,
                            n_init=REGIME_N_INIT, random_state=random_state)
    model.fit(scaled.loc[train_mask].to_numpy())
    # column 0 of the inputs is har_w
    # EM numbers the regimes at random, so they are sorted by volatility: 0 is the calmest
    order = np.argsort(model.means_[:, 0])
    return model, order


def regime_labels(model, order: np.ndarray, scaled: pd.DataFrame) -> pd.DataFrame:
    """Regime probabilities and the most likely regime of every week, to split the results."""
    probabilities = model.predict_proba(scaled.to_numpy())[:, order]
    columns = {f"regime_p{i}": probabilities[:, i] for i in range(probabilities.shape[1])}
    frame = pd.DataFrame(columns, index=scaled.index)
    frame["regime"] = probabilities.argmax(axis=1)
    return frame


def regime_stability_table(scaled: pd.DataFrame, train_mask: pd.Series,
                           k_values: tuple[int, ...] = REGIME_K_VALUES,
                           seeds: tuple[int, ...] = STABILITY_SEEDS) -> pd.DataFrame:
    """How often a week keeps its regime when the seed changes: unstable regimes mean nothing."""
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
    """Pick K: stability first, then the smallest K near the best BIC."""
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


# ---- 8. The feature table ----

def read_panel(path=None) -> pd.DataFrame:
    """The weekly panel that data_loader.make_weekly_panel saved."""
    from .config import WEEKLY_PANEL_PATH

    path = require(WEEKLY_PANEL_PATH if path is None else path, 2)
    return pd.read_csv(path, parse_dates=["date", "eia_week"], index_col="date")


def build_features(extra_lag_weeks: int = 0, panel: pd.DataFrame | None = None,
                   n_regimes: int | None = None, sample_start: str | None = None,
                   exclude_features: list[str] | None = None) -> dict:
    """Build the whole feature table, and everything fitted along the way."""
    # extra_lag_weeks=1 delays the EIA data a week (robustness check 2); sample_start and
    # exclude_features serve the longer sample (check 5); panel=None reads it from disk
    panel = read_panel() if panel is None else panel
    # 6 days is the real release lag; each extra week shifts it by 7 days
    lag_days = EIA_RELEASE_LAG_DAYS + DAYS_PER_CALENDAR_WEEK * extra_lag_weeks

    excluded = set(exclude_features or ())
    oil_features = [name for name in OIL_FEATURES if name not in excluded]
    continuous = [name for name in CONTINUOUS_FEATURES if name not in excluded]

    # --- the parts that come from the weekly panel
    targets = dl.build_targets(panel)
    har = build_har_inputs(panel)

    # --- the oil features, built on the full EIA history and then aligned
    oil_on_eia_weeks = build_oil_features()
    aligned = dl.align_eia_to_weeks(panel.index, oil_on_eia_weeks, lag_days=lag_days)
    # the same features scored on their own past, aligned the same way (amendment)
    rolling = dl.align_eia_to_weeks(panel.index, rolling_scores(oil_on_eia_weeks[oil_features]),
                                    lag_days=lag_days).drop(columns="eia_week")

    # --- the expiry flag, known in advance
    flag = expiry_next_week(panel.index)

    frame = pd.concat(
        [targets, har, aligned, rolling, flag,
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

    candidate = (frame.index >= sample_start) & frame["y"].notna()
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
    clipped, _ = apply_clipping(scaled, limits)

    # --- PCA on the oil features only
    pca_model, n_components, pca_columns = fit_pca(
        clipped, train_mask, oil_features=oil_features)
    scores = pca_scores(pca_model, clipped, pca_columns, n_components)

    # --- regimes: fitted on training rows, then labelled 0 (calmest) upwards on every week
    regime_scaled, _ = regime_inputs(frame, train_mask)
    bic_table, _ = regime_bic_table(regime_scaled, train_mask)
    stability_table = regime_stability_table(regime_scaled, train_mask)
    selection, k_by_rule = choose_regime_count(bic_table, stability_table)
    chosen_k = k_by_rule if n_regimes is None else int(n_regimes)
    mixture, order = fit_regimes(regime_scaled, train_mask, chosen_k)
    regimes = regime_labels(mixture, order, regime_scaled)

    features = pd.concat([frame, clipped, scores, regimes], axis=1)
    features = features.loc[:, ~features.columns.duplicated()]

    return {
        "features": features,
        "sample_start": sample_start,
        "splits": splits,
        "scaler": scaler,
        "drift": drift,
        "pca_model": pca_model,
        "n_components": n_components,
        "regime_selection": selection,
        "n_regimes": chosen_k,
        "oil_features": oil_features,
    }


# ---- 9. Step 2: checks on the features ----

def check_hand_calculation(features: pd.DataFrame) -> str:
    """Rebuild crude_surprise and crude_deviation for one week by hand."""
    history = eia_history()
    week = pd.Timestamp(HAND_CHECK_WEEK)
    eia_week = features.loc[week, "eia_week"]
    stocks = history["crude_stocks"]
    change = stocks.diff()
    change_sources = seasonal_average_sources(change, eia_week)
    level_sources = seasonal_average_sources(stocks, eia_week)
    surprise = change.loc[eia_week] - change_sources["value"].mean()
    deviation = stocks.loc[eia_week] / level_sources["value"].mean() - 1
    # the EIA week is at least a week old, and the seasonal values come only from
    # years before the one being described
    own_year = int(eia_week.isocalendar().year)
    if (week - eia_week).days < MIN_EIA_LAG_DAYS:
        raise AssertionError("the hand-check week uses an EIA week that is too recent")
    if not ((change_sources["iso_year"] < own_year).all()
            and (level_sources["iso_year"] < own_year).all()):
        raise AssertionError("a seasonal value comes from the current year or later")
    if not (np.isclose(features.loc[week, "crude_surprise"], surprise)
            and np.isclose(features.loc[week, "crude_deviation"], deviation)):
        raise AssertionError("the module disagrees with the hand calculation")
    return (f"check passed: crude_surprise and crude_deviation of {week.date()} reproduce by "
            f"hand from EIA week {eia_week.date()}, released "
            f"{(eia_week + pd.Timedelta(days=EIA_RELEASE_LAG_DAYS)).date()}")


def check_rolling_scores(features: pd.DataFrame, names: list[str] = CORE_FEATURES) -> str:
    """Rebuild the rolling scores of one week by hand from earlier EIA weeks only."""
    week = pd.Timestamp(HAND_CHECK_WEEK)
    eia_week = features.loc[week, "eia_week"]
    oil = build_oil_features()
    for name in names:
        past = oil.loc[:eia_week, name].iloc[:-1].tail(ROLLING_Z_WEEKS).dropna()
        if len(past) < ROLLING_Z_MIN_WEEKS:
            raise AssertionError(f"{name}: only {len(past)} earlier weeks")
        by_hand = (oil.loc[eia_week, name] - past.mean()) / past.std(ddof=0)
        if not np.isclose(features.loc[week, f"{name}_rz"], by_hand):
            raise AssertionError(f"{name}_rz of {week.date()} disagrees with the hand calculation")
    return (f"check passed: the rolling scores of {week.date()} reproduce by hand from the "
            f"{ROLLING_Z_WEEKS} EIA weeks before {eia_week.date()}")


def check_expiry_calendar(features: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The last trading day recorded in config, and the flag the Friday before it."""
    expiries = last_trading_days()
    last_day = expiries.loc[expiries["delivery_month"] == EXPIRY_CHECK_DELIVERY_MONTH,
                            "last_trading_day"].iloc[0]
    if last_day != pd.Timestamp(EXPIRY_CHECK_LAST_TRADING_DAY):
        raise AssertionError(f"{EXPIRY_CHECK_DELIVERY_MONTH} contract ends {last_day}")
    flag_week = last_day - pd.Timedelta(days=last_day.weekday() + 3)
    if features.loc[flag_week, "expiry_next_week"] != 1:
        raise AssertionError(f"no expiry flag on {flag_week.date()}")
    return expiries, (f"check passed: the {EXPIRY_CHECK_DELIVERY_MONTH} contract stopped "
                      f"trading on {last_day.date()}, flagged on {flag_week.date()}")


def check_calendar_end(features: pd.DataFrame, expiries: pd.DataFrame) -> str:
    """Contracts past the last price must expire after the last flagged week."""
    # their expiry is unreliable, so it must fall where no sample flag can see it
    last_price_day = business_days().max()
    last_flagged_day = features.index.max() + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)
    unchecked = expiries[pd.to_datetime(expiries["reference_25th"]) > last_price_day]
    if not (pd.to_datetime(unchecked["last_trading_day"]) > last_flagged_day).all():
        raise AssertionError(f"an unreliable expiry falls inside the sample:\n{unchecked}")
    return "check passed: no expiry flag depends on a contract after the last price"


def check_target(features: pd.DataFrame) -> str:
    """y at row t must equal log_rv at row t+1."""
    panel = read_panel()
    next_week = panel["wti_log_rv"].reindex(
        features.index + pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK)).to_numpy()
    if not np.allclose(features["y"], next_week):
        raise AssertionError("y(t) differs from log_rv(t+1) in some rows")
    return "check passed: y at row t is log_rv at row t+1"


def check_scaler(built: dict) -> str:
    """The scaler must come from the training rows only."""
    features, scaler = built["features"], built["scaler"]
    train_mask = built["splits"] == "train"
    refit_train = fit_scaler(features, train_mask)
    refit_all = fit_scaler(features, pd.Series(True, index=features.index))
    if not np.allclose(refit_train["train_mean"], scaler["train_mean"]):
        raise AssertionError("refitting on the training rows does not reproduce the scaler")
    if np.allclose(refit_all["train_mean"], scaler["train_mean"]):
        raise AssertionError("the scaler looks fitted on every row")
    if int(scaler["n_train"].iloc[0]) != int(train_mask.sum()):
        raise AssertionError("the scaler was fitted on the wrong number of rows")
    return f"check passed: the scaler uses the {int(train_mask.sum())} training rows only"


def check_regimes(built: dict) -> str:
    """The chosen number of regimes must be stable across seeds."""
    chosen = built["regime_selection"].loc[built["regime_selection"]["chosen"]].iloc[0]
    if not bool(chosen["stable"]):
        raise AssertionError("the chosen number of regimes is not stable across seeds")
    return (f"check passed: K = {built['n_regimes']} regimes; "
            f"{100 * chosen['share_same_label']:.1f}% of training weeks keep their label "
            f"across seeds (bar {100 * REGIME_STABILITY_MIN:.0f}%)")


def check_model_columns(built: dict) -> str:
    """No missing value in the model columns, and every EIA week at least 7 days old."""
    features, n = built["features"], built["n_components"]
    columns = sorted(set(feature_sets(n)["full"] + feature_sets(n)["full_pca"] + ["y", "y_var"]))
    missing = int(features[columns].isna().sum().sum())
    if missing:
        raise AssertionError(f"{missing} missing values in the modelling columns")
    gap = (pd.Series(features.index, index=features.index) - features["eia_week"]).dt.days
    if not (gap >= MIN_EIA_LAG_DAYS).all():
        raise AssertionError("a row uses EIA data published after its Friday")
    return "check passed: no missing value in the model columns, no EIA week too recent"


def check_pca_refit(built: dict) -> str:
    """Refitting the PCA on the training rows must give the same loadings."""
    features, train_mask = built["features"], built["splits"] == "train"
    clipped_only = features[[f"{name}_z" for name in CONTINUOUS_FEATURES]]
    refit_pca, n_refit, _ = fit_pca(clipped_only, train_mask)
    n = built["n_components"]
    if n_refit != n or not np.allclose(np.abs(refit_pca.components_[:n]),
                                       np.abs(built["pca_model"].components_[:n])):
        raise AssertionError("the PCA does not reproduce on the training rows")
    return f"check passed: the PCA ({n} components) reproduces on the training rows"


def check_seasonal_years() -> str:
    """No seasonal average may use a value from its own year or later."""
    history = eia_history()
    for week in pd.to_datetime(SEASONAL_CHECK_WEEKS):
        sources = seasonal_average_sources(history["crude_stocks"], week)
        if (sources["iso_year"] >= int(week.isocalendar().year)).any():
            raise AssertionError(f"{week.date()}: a seasonal value comes from its own year "
                                 "or later")
    return (f"check passed: no seasonal average of the {len(SEASONAL_CHECK_WEEKS)} checked "
            "weeks uses its own year or later")


# ---- 10. Step 2: save the features and their tables ----

def save_drift(built: dict) -> str:
    """Share of later values outside the training range, per feature (saved)."""
    drift = built["drift"]
    flagged = int(drift["flagged"].sum())
    return (f"{save_csv(drift, FEATURE_DRIFT_PATH, index=False)}: {flagged} of {len(drift)} "
            f"features have more than {DRIFT_FLAG_PCT:.0f}% of validation or test weeks "
            "outside the training range")


def save_splits(built: dict) -> str:
    """Weeks, first and last week of each period (saved)."""
    features, splits = built["features"], built["splits"]
    rows = [{"period": split, "n_weeks": int((splits == split).sum()),
             "first_week": features.index[splits == split].min().date(),
             "last_week": features.index[splits == split].max().date()}
            for split in SPLIT_NAMES]
    return save_csv(pd.DataFrame(rows), SAMPLE_SPLITS_PATH, index=False)


def save_regime_selection(built: dict) -> str:
    """BIC and seed stability of each number of regimes K, and the K chosen (saved)."""
    # BIC alone tends to add regimes, so a K is kept only if its labels survive a
    # change of seed (check_regimes)
    selection = built["regime_selection"]
    by_bic = int(selection.loc[selection["bic"].idxmin(), "k"])
    return (f"{save_csv(selection, REGIME_SELECTION_PATH, index=False)}: K = "
            f"{built['n_regimes']} chosen; the lowest BIC alone is at K = {by_bic}")


def save_features(built: dict) -> str:
    """Write features.csv and read it back as a check."""
    features = built["features"]
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_PATH, date_format="%Y-%m-%d")
    reread = pd.read_csv(FEATURES_PATH, parse_dates=["date", "eia_week"], index_col="date")
    if reread.shape != features.shape or not reread.index.equals(features.index):
        raise AssertionError("features.csv read back differs from the table written")
    return (f"saved {FEATURES_PATH.relative_to(ROOT)}: {features.shape[0]} weeks from "
            f"{features.index.min().date()}, {features.shape[1]} columns")


def make_features() -> dict:
    """Build the feature table from the saved panel, check it, then save it and its tables."""
    built = build_features()
    features = built["features"]
    print(check_hand_calculation(features))
    print(check_rolling_scores(features))
    expiries, text = check_expiry_calendar(features)
    print(text)
    print(check_calendar_end(features, expiries))
    print(check_target(features))
    print(check_scaler(built))
    print(check_regimes(built))
    print(check_model_columns(built))
    print(check_pca_refit(built))
    print(check_seasonal_years())
    print(save_drift(built))
    print(save_splits(built))
    print(save_regime_selection(built))
    print(save_features(built))
    return built
