"""Download the EIA data, clean the prices, and build the weekly panel and the target.

Step 1 downloads the 11 weekly EIA series (.xls history files) and the daily WTI and Brent
prices (EIA API v2, which needs the key in .env), and records every file in
data/raw/manifest.csv. Step 2 turns the daily prices into weekly realised variance, attaches
to each Friday the latest EIA data published by then, adds next week's target, and checks
and saves the weekly panel.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import (DAILY_RETURNS_PATH, DAYS_PER_CALENDAR_WEEK, DAYS_PER_WEEK,
                     EIA_API_KEY_VAR, EIA_RELEASE_LAG_DAYS, ENV_PATH, HAND_CHECK_WEEK,
                     MANIFEST_PATH, MIN_DAYS_PER_WEEK, MIN_EIA_LAG_DAYS,
                     NEGATIVE_PRICE_DATE, NEGATIVE_PRICE_WEEK, PERCENT, RAW_PRICES_DIR,
                     RAW_WEEKLY_DIR, RAW_XLS_DIR, ROOT, SAMPLE_END, SAMPLE_START,
                     WEEKLY_PANEL_PATH, WEEKS_PER_YEAR, WEEK_FREQ)


# ---- 1. The EIA series ----

EIA_HIST_URL = "https://www.eia.gov/dnav/pet/hist_xls/{series_id}{freq}.xls"

# EIA API v2: the spot price route, used for the daily prices
EIA_API_ROUTE = "https://api.eia.gov/v2/petroleum/pri/spt"

EIA_API_PAGE_SIZE = 5000   # the API returns at most 5000 rows per request


# First bytes of every Excel 97 (.xls) file. If EIA returns an HTML error page
# instead of a file, this check catches it before it is saved.
XLS_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@dataclass(frozen=True)
class Series:
    """One EIA series: its code, project name, description, units and frequency."""
    series_id: str    # EIA code
    name: str         # metric name used in the project (CSV file and column name)
    description: str
    units: str
    freq: str         # "d" daily, "w" weekly
    group: str        # "prices" or "weekly"

    @property
    def url(self) -> str:
        """URL of the EIA .xls history file for this series."""
        return EIA_HIST_URL.format(series_id=self.series_id, freq=self.freq)

    @property
    def xls_path(self) -> Path:
        """Where the original .xls download is kept (git-ignored)."""
        return RAW_XLS_DIR / f"{self.series_id}{self.freq}.xls"

    @property
    def csv_path(self) -> Path:
        """The CSV the rest of the project reads."""
        folder = RAW_PRICES_DIR if self.group == "prices" else RAW_WEEKLY_DIR
        return folder / f"{self.name}.csv"


SERIES: list[Series] = [
    # Daily spot prices (target: weekly realised volatility)
    Series("RWTC", "wti", "WTI spot price, Cushing OK (FOB)", "USD per barrel", "d", "prices"),
    Series("RBRTE", "brent", "Brent spot price, Europe (FOB)", "USD per barrel", "d", "prices"),
    # Weekly Petroleum Status Report (features)
    Series("WCESTUS1", "crude_stocks", "U.S. commercial crude oil stocks, excl. SPR",
           "thousand barrels", "w", "weekly"),
    Series("W_EPC0_SAX_YCUOK_MBBL", "cushing_stocks", "Cushing OK crude oil stocks",
           "thousand barrels", "w", "weekly"),
    Series("WCSSTUS1", "spr_stocks", "Strategic Petroleum Reserve crude oil stocks",
           "thousand barrels", "w", "weekly"),
    Series("WGTSTUS1", "gasoline_stocks", "U.S. total motor gasoline stocks",
           "thousand barrels", "w", "weekly"),
    Series("WDISTUS1", "distillate_stocks", "U.S. distillate fuel oil stocks",
           "thousand barrels", "w", "weekly"),
    Series("WCRFPUS2", "crude_production", "U.S. field production of crude oil",
           "thousand barrels per day", "w", "weekly"),
    Series("WCRRIUS2", "refinery_input", "U.S. refiner net input of crude oil",
           "thousand barrels per day", "w", "weekly"),
    Series("WPULEUS3", "refinery_utilization", "U.S. refinery utilisation (% of operable capacity)",
           "percent", "w", "weekly"),
    Series("WCEIMUS2", "crude_imports", "U.S. commercial crude oil imports, excl. SPR",
           "thousand barrels per day", "w", "weekly"),
    Series("WCREXUS2", "crude_exports", "U.S. crude oil exports",
           "thousand barrels per day", "w", "weekly"),
    Series("WRPUPUS2", "product_supplied",
           "U.S. product supplied of petroleum products (demand proxy)",
           "thousand barrels per day", "w", "weekly"),
]

SERIES_BY_ID = {s.series_id: s for s in SERIES}

SERIES_BY_NAME = {s.name: s for s in SERIES}

# The metric names of each group, derived from SERIES so they are written once.
# WTI is the main price series and Brent the robustness check.
PRICE_NAMES = [s.name for s in SERIES if s.group == "prices"]

WEEKLY_NAMES = [s.name for s in SERIES if s.group == "weekly"]


# ---- 2. Downloading the files ----
# Requests go out with the requests library's own User-Agent: EIA's web server answers
# "Access Denied" (HTTP 403) to some custom ones.

class DataSourceError(RuntimeError):
    """Step 1 could not get the data: no API key, no connection, or EIA refused."""


def download_series(s: Series, force: bool = False, timeout: int = 60) -> str:
    """Download one EIA .xls file, unless it is on disk: later runs then need no EIA server."""
    if s.xls_path.exists() and not force:
        return "already present"

    s.xls_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(s.url, timeout=timeout)
    response.raise_for_status()
    if not response.content.startswith(XLS_SIGNATURE):
        raise ValueError(f"{s.url} did not return an .xls file (check the series code)")

    # Write to a temporary file first, so a failed download never leaves a broken file
    tmp_path = s.xls_path.with_suffix(".part")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(s.xls_path)
    return "downloaded"


def download_all(series: list[Series] = SERIES, force: bool = False,
                 pause: float = 1.0) -> pd.DataFrame:
    """Download every series; one failure does not stop the others."""
    rows = []
    for s in series:
        try:
            status = download_series(s, force=force)
        except Exception as exc:  # report the problem and carry on
            status = f"FAILED: {exc}"
        rows.append({"series_id": s.series_id, "status": status, "file": s.xls_path.name})
        if status == "downloaded":
            time.sleep(pause)  # be polite to the EIA server
    return pd.DataFrame(rows)


def eia_api_key() -> str:
    """The EIA API key: the EIA_API_KEY environment variable, or its line in `.env`."""
    import os

    key = os.environ.get(EIA_API_KEY_VAR, "")
    if not key and ENV_PATH.exists():
        # each line of .env reads NAME=value; other lines are skipped
        for line in ENV_PATH.read_text().splitlines():
            name, _, value = line.strip().partition("=")
            if name.removeprefix("export ").strip() == EIA_API_KEY_VAR:
                key = value.strip().strip("'\"")
    if not key:
        raise DataSourceError(
            f"No EIA API key found. Create a file called .env in the repository root "
            f"containing one line:\n    {EIA_API_KEY_VAR}=your_key_here\n"
            "A free key takes a minute to obtain at "
            "https://www.eia.gov/opendata/register.php"
        )
    return key


def _api_get(path: str, params: dict, timeout: int = 120) -> dict:
    """One request to the EIA API, with the key kept out of every message."""
    url = f"{EIA_API_ROUTE}{path}"
    try:
        response = requests.get(url, params={**params, "api_key": eia_api_key()},
                                timeout=timeout)
    except requests.RequestException as exc:
        raise DataSourceError(
            f"EIA could not be reached ({type(exc).__name__}). Step 1 downloads the data, so "
            "it needs an internet connection: check it and run again. If the data were "
            "downloaded before, `python main.py --from 2` reuses them."
        ) from None

    # the API refuses a bad key with a JSON error; an HTML page comes from the web server
    if response.status_code == 403 and "Access Denied" in response.text:
        raise DataSourceError(
            "EIA's web server blocked the request (HTTP 403, Access Denied) before it "
            "reached the API, so the key was not checked. Try again later or from "
            "another network."
        ) from None
    if response.status_code == 403:
        raise DataSourceError(
            "the EIA API refused the key (HTTP 403). Check the value of "
            f"{EIA_API_KEY_VAR} in .env; a free key is available at "
            "https://www.eia.gov/opendata/register.php"
        ) from None
    if response.status_code != 200:
        raise DataSourceError(
            f"the EIA API returned HTTP {response.status_code} for {path}"
        ) from None

    return response.json()["response"]


def api_route_metadata() -> dict:
    """Metadata of the spot-price route; the cheapest request that tests the key."""
    return _api_get("/", {})


def download_price_series(s: Series) -> pd.Series:
    """One daily price series in full from the EIA API, whose .xls files skip many trading days."""
    rows: list[dict] = []
    offset = 0
    while True:
        page = _api_get("/data/", {
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": s.series_id,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": EIA_API_PAGE_SIZE,
        })
        data = page["data"]
        rows.extend(data)
        if len(data) < EIA_API_PAGE_SIZE:
            break
        offset += EIA_API_PAGE_SIZE

    values = pd.Series(
        {pd.Timestamp(row["period"]): row["value"] for row in rows},
        dtype="float64", name=s.name,
    ).sort_index()
    if values.index.has_duplicates:
        raise ValueError(f"{s.series_id}: the API returned duplicated dates")
    return values.rename_axis("date")


def read_price_xls(s: Series) -> pd.Series | None:
    """The same price series from the .xls file, to fill the few days the API lacks."""
    if not s.xls_path.exists():
        return None
    return read_eia_xls(s.xls_path).rename(s.name)


def download_prices(names: list[str] | None = None, fill_from_xls: bool = True) -> pd.DataFrame:
    """Write data/raw/prices/<name>.csv from the API and report what changed."""
    # fill_from_xls fills the few days the API lacks from the .xls file
    series = [s for s in SERIES if s.group == "prices"
              and (names is None or s.name in names)]
    rows = []
    for s in series:
        api = download_price_series(s)
        old = read_price_xls(s) if fill_from_xls else None

        row = {"metric": s.name, "series_id": s.series_id, "n_api": len(api)}
        if old is None:
            row["n_xls"] = None
            row["n_differences"] = None
            row["added_by_api"] = None
            row["filled_from_xls"] = 0
            prices = api
        else:
            common = api.index.intersection(old.index)
            differences = (api.loc[common] - old.loc[common]).abs() > 1e-9
            missing_from_api = old.index.difference(api.index)
            # API first, then the days only the .xls has
            prices = pd.concat([api, old.loc[missing_from_api]]).sort_index()
            row.update({
                "n_xls": len(old),
                "n_differences": int(differences.sum()),
                "added_by_api": len(api.index.difference(old.index)),
                "filled_from_xls": len(missing_from_api),
            })

        s.csv_path.parent.mkdir(parents=True, exist_ok=True)
        prices.rename(s.name).rename_axis("date").to_csv(s.csv_path, date_format="%Y-%m-%d")
        row["n_saved"] = len(prices)
        row["saved_as"] = s.csv_path.relative_to(ROOT).as_posix()
        rows.append(row)

    return pd.DataFrame(rows)


def compare_price_sources(name: str) -> pd.DataFrame:
    """The API against the .xls prices, year by year, to show the two sources agree."""
    s = SERIES_BY_NAME[name]
    old = read_price_xls(s)
    if old is None:
        return pd.DataFrame()
    api = download_price_series(s)

    common = api.index.intersection(old.index)
    differs = pd.Series((api.loc[common] - old.loc[common]).abs() > 1e-9, index=common)
    added = api.index.difference(old.index)
    only_xls = old.index.difference(api.index)

    years = sorted({*api.index.year, *old.index.year})
    table = pd.DataFrame({
        "n_api": pd.Series(api.index.year).value_counts().reindex(years, fill_value=0),
        "n_xls": pd.Series(old.index.year).value_counts().reindex(years, fill_value=0),
        "added_by_api": pd.Series(added.year).value_counts().reindex(years, fill_value=0),
        "only_in_xls": pd.Series(only_xls.year).value_counts().reindex(years, fill_value=0),
        "price_differs": differs.groupby(common.year).sum().reindex(years, fill_value=0),
    })
    return table.rename_axis("year").astype(int)


# ---- 3. Excel files to CSV ----

def read_eia_xls(path: Path | str) -> pd.Series:
    """One EIA history file as a date-indexed series, found by its header row, not its position."""
    raw = pd.read_excel(path, sheet_name="Data 1", header=None, engine="xlrd")
    first_col = raw.iloc[:, 0].astype(str).str.strip()

    header_rows = first_col.index[first_col == "Date"]
    if len(header_rows) == 0:
        raise ValueError(f"{path}: no 'Date' header row found in sheet 'Data 1'")
    header_row = header_rows[0]

    key_rows = first_col.index[first_col == "Sourcekey"]
    series_id = str(raw.iloc[key_rows[0], 1]).strip() if len(key_rows) else Path(path).stem

    data = raw.iloc[header_row + 1:, :2].copy()
    data.columns = ["date", "value"]
    if pd.api.types.is_numeric_dtype(data["date"]):
        # Dates stored as Excel serial numbers
        data["date"] = pd.to_datetime(data["date"], unit="D", origin="1899-12-30")
    else:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values("date")

    if data["date"].duplicated().any():
        raise ValueError(f"{path}: duplicated dates")

    return data.set_index("date")["value"].rename(series_id)


def convert_xls_to_csv(src_dir: Path | str = RAW_XLS_DIR,
                       groups: tuple[str, ...] = ("weekly",)) -> pd.DataFrame:
    """Convert the weekly .xls files to CSV, which git can compare and any tool can read."""
    src_dir = Path(src_dir).expanduser()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {src_dir}")

    rows, done = [], {}
    for path in sorted(src_dir.glob("*.xls")):
        row = {"file": path.name}
        try:
            values = read_eia_xls(path)
        except Exception as exc:
            rows.append({**row, "status": f"skipped: not an EIA history file ({exc})"})
            continue
        s = SERIES_BY_ID.get(values.name)
        if s is None:
            rows.append({**row, "series_id": values.name,
                         "status": "skipped: series not used in the project"})
            continue
        if s.series_id in done:
            rows.append({**row, "series_id": s.series_id,
                         "status": f"skipped: duplicate of {done[s.series_id]}"})
            continue
        if s.group not in groups:
            rows.append({**row, "series_id": s.series_id,
                         "status": "skipped: written by download_prices() from the EIA API"})
            continue

        s.csv_path.parent.mkdir(parents=True, exist_ok=True)
        values.rename(s.name).rename_axis("date").to_csv(s.csv_path, date_format="%Y-%m-%d")
        done[s.series_id] = path.name
        rows.append({**row, "series_id": s.series_id,
                     "saved_as": s.csv_path.relative_to(ROOT).as_posix(), "status": "converted"})

    return pd.DataFrame(rows, columns=["file", "series_id", "saved_as", "status"])


# ---- 4. Reading and writing files, and the manifest ----

def require(path: Path | str, step: int) -> Path:
    """`path`, or a clear error naming the step that writes it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT)} not found. Step {step} writes it: "
            f"run `python main.py --step {step}` first.")
    return path


def read_series(name: str) -> pd.Series:
    """Read one metric from its CSV by its project name, so no module builds file paths."""
    s = SERIES_BY_NAME[name]
    data = pd.read_csv(require(s.csv_path, 1), parse_dates=["date"], index_col="date")
    return data[name]


def save_csv(frame: pd.DataFrame, path: Path, **kwargs) -> str:
    """Write a table as CSV and return a line saying where, so every step reports its output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, **kwargs)
    return f"saved {path.relative_to(ROOT)}"


def file_sha256(path: Path | str) -> str:
    """SHA-256 of a file, as hex: identifies a data file without storing it."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_written_utc(path: Path | str) -> str:
    """When a file was last written, in UTC: the download time the manifest records."""
    stamp = datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc)
    return stamp.strftime("%Y-%m-%d %H:%M:%S UTC")


def price_hash_report(series: list[Series] | None = None) -> pd.DataFrame:
    """Compare the price files with the manifest: they are not in git, so a hash identifies them."""
    series = [s for s in SERIES if s.group == "prices"] if series is None else series
    if not MANIFEST_PATH.exists():
        return pd.DataFrame()

    manifest = pd.read_csv(MANIFEST_PATH).set_index("metric")
    rows = []
    for s in series:
        row = {"metric": s.name, "file": s.csv_path.relative_to(ROOT).as_posix()}
        recorded = manifest["sha256"].get(s.name) if "sha256" in manifest else None
        if not s.csv_path.exists():
            rows.append({**row, "status": "file missing", "matches": False,
                         "recorded_sha256": recorded, "current_sha256": None})
            continue
        current = file_sha256(s.csv_path)
        if not isinstance(recorded, str) or not recorded:
            rows.append({**row, "status": "no hash in manifest", "matches": False,
                         "recorded_sha256": recorded, "current_sha256": current})
            continue
        matches = bool(recorded == current)
        rows.append({**row, "status": "same data" if matches else "DIFFERENT DATA",
                     "matches": matches, "recorded_sha256": recorded,
                     "current_sha256": current})
    return pd.DataFrame(rows)


def build_manifest(series: list[Series] = SERIES, save: bool = True) -> pd.DataFrame:
    """Record the source, coverage and hash of every CSV, so others can check their copy."""
    rows = []
    for s in series:
        row = {"series_id": s.series_id, "metric": s.name, "description": s.description,
               "units": s.units, "frequency": "daily" if s.freq == "d" else "weekly",
               "file": s.csv_path.relative_to(ROOT).as_posix(),
               "source": "EIA API v2" if s.group == "prices" else "EIA .xls history file",
               "url": EIA_API_ROUTE if s.group == "prices" else s.url,
               "committed_to_git": s.group == "weekly"}
        if not s.csv_path.exists():
            rows.append({**row, "status": "missing"})
            continue
        try:
            values = read_series(s.name)
        except Exception as exc:
            rows.append({**row, "status": f"unreadable: {exc}"})
            continue
        rows.append({**row, "status": "ok",
                     "first_date": values.index.min().date(),
                     "last_date": values.index.max().date(),
                     "n_rows": int(len(values)),
                     "n_obs": int(values.notna().sum()),
                     "n_missing": int(values.isna().sum()),
                     "downloaded_utc": file_written_utc(s.csv_path),
                     "sha256": file_sha256(s.csv_path)})

    manifest = pd.DataFrame(rows)
    if save:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(MANIFEST_PATH, index=False)
    return manifest


# ---- 5. Step 1: download and record the data ----

def check_api_key() -> str:
    """Ask the API for the metadata of the spot-price route; fails if the key is wrong."""
    meta = api_route_metadata()
    return f"API key accepted (spot prices {meta['startPeriod']} to {meta['endPeriod']})"


def download_xls() -> pd.DataFrame:
    """Download the original .xls files that are not on disk yet; stop if any failed."""
    status = download_all()
    failed = status[status["status"].str.startswith("FAILED")]
    if not failed.empty:
        raise DataSourceError(
            f"{len(failed)} of {len(status)} EIA .xls files could not be downloaded "
            f"(first: {failed['file'].iloc[0]}, {failed['status'].iloc[0]}). Check the "
            "internet connection and run again.")
    return status


def convert_weekly() -> pd.DataFrame:
    """Convert the weekly .xls files to one CSV per metric."""
    return convert_xls_to_csv()


def download_daily_prices() -> pd.DataFrame:
    """Download WTI and Brent from the API, filling the API's few gaps from the .xls."""
    return download_prices()


def compare_sources() -> str:
    """The API against the published .xls price files, one line per series."""
    lines = []
    for name in PRICE_NAMES:
        table = compare_price_sources(name)
        if table.empty:
            lines.append(f"{name}: no .xls file on disk, so no comparison")
            continue
        totals = table[["added_by_api", "only_in_xls", "price_differs"]].sum()
        lines.append(f"{name}: {totals['added_by_api']} days added by the API, "
                     f"{totals['only_in_xls']} filled from the .xls, "
                     f"{totals['price_differs']} dates where the two differ")
    return "\n".join(lines)


def write_manifest() -> pd.DataFrame:
    """Write data/raw/manifest.csv: source, download time, rows, dates and hash per file."""
    return build_manifest()


def check_manifest(manifest: pd.DataFrame) -> str:
    """Every series must be on disk and readable."""
    problems = manifest[manifest["status"] != "ok"]
    if not problems.empty:
        raise RuntimeError("These series are missing or unreadable:\n"
                           + problems[["metric", "status", "url"]].to_string(index=False))
    return (f"check passed: all {len(manifest)} series are on disk "
            f"({MANIFEST_PATH.relative_to(ROOT)})")


def download_eia_data() -> None:
    """Download the weekly .xls files and the daily prices, convert them, compare the sources."""
    print(f"{len(download_xls())} .xls files on disk")
    print(f"{len(convert_weekly())} weekly series converted to CSV")
    download_daily_prices()
    print(compare_sources())


# ---- 6. Daily returns ----

# The weekly EIA series, in the order the panel holds them.
EIA_NAMES = WEEKLY_NAMES

# The price variables computed for each price series, in panel order.
PRICE_VARS = ["rv", "rv_adj", "n_days", "log_rv", "rvol_ann", "ret_w", "rv_fss"]


def daily_log_returns(prices: pd.Series) -> pd.DataFrame:
    """Daily log returns, bridging over a price that is not positive because it has no log."""
    prices = prices.sort_index()
    positive = prices[prices > 0]

    # Position of each positive price in the full trading calendar of the
    # series, so a skipped day is counted rather than ignored.
    position = pd.Series(np.arange(len(prices)), index=prices.index)
    days_covered = position.loc[positive.index].diff()

    returns = np.log(positive).diff()
    return pd.DataFrame({"ret": returns, "days_covered": days_covered}).rename_axis("date")


def bridged_returns(name: str = "wti") -> pd.DataFrame:
    """The returns that span more than one trading day, listed so that none goes unnoticed."""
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
    """Daily returns of every price series, side by side."""
    columns = {}
    for name in names:
        frame = daily_log_returns(read_series(name))
        columns[f"{name}_ret"] = frame["ret"]
        columns[f"{name}_days"] = frame["days_covered"]
    return pd.DataFrame(columns).sort_index().rename_axis("date")


def non_positive_prices(name: str) -> pd.Series:
    """The prices that are zero or negative: a log return cannot use them."""
    prices = read_series(name)
    return prices[prices <= 0]


# ---- 7. Weekly realised variance ----

def _fss_sum(week_returns: pd.Series) -> float:
    """One week's variance with the autocovariance term of French, Schwert and Stambaugh (1987)."""
    values = week_returns.dropna().to_numpy()
    if values.size == 0:
        return np.nan
    squares = float((values ** 2).sum())
    cross = float((values[1:] * values[:-1]).sum()) if values.size > 1 else 0.0
    return squares + 2 * cross


def weekly_price_vars(prices: pd.Series, returns: pd.DataFrame,
                      min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """Weekly realised variance from daily returns (Andersen et al., 2003), and return."""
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
    rvol_ann = PERCENT * np.sqrt(WEEKS_PER_YEAR * rv_adj)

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


def build_weekly_price_panel(returns: pd.DataFrame,
                             names: list[str] = PRICE_NAMES,
                             min_days: int = MIN_DAYS_PER_WEEK) -> pd.DataFrame:
    """The weekly price variables of every price series, as `<name>_<variable>`."""
    frames = []
    for name in names:
        daily = returns[[f"{name}_ret", f"{name}_days"]].rename(
            columns={f"{name}_ret": "ret", f"{name}_days": "days_covered"})
        weekly = weekly_price_vars(read_series(name), daily, min_days=min_days)
        frames.append(weekly.add_prefix(f"{name}_"))
    return pd.concat(frames, axis=1)


# ---- 8. EIA release dates ----

def build_eia_table(names: list[str] = EIA_NAMES) -> pd.DataFrame:
    """The EIA weekly series side by side, so one release date applies to a whole row."""
    table = pd.concat({name: read_series(name) for name in names}, axis=1)
    return table[names].sort_index().rename_axis("eia_week")


def add_release_dates(table: pd.DataFrame,
                      lag_days: int = EIA_RELEASE_LAG_DAYS) -> pd.DataFrame:
    """Add the date each EIA week became public, which decides who could have known it."""
    out = table.reset_index()
    # An EIA week ends on a Friday and is published the next Wednesday, or Thursday after a
    # holiday. Six days later is that Thursday, never before the real release, so a forecast
    # made on a Friday only sees EIA weeks that were already public.
    out["release_date"] = out["eia_week"] + pd.Timedelta(days=lag_days)
    return out


def align_eia_to_weeks(week_index: pd.DatetimeIndex,
                       table: pd.DataFrame,
                       lag_days: int = EIA_RELEASE_LAG_DAYS) -> pd.DataFrame:
    """Attach to each Friday the latest EIA data published by then, so no row sees the future."""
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
    """Rows whose EIA week is less than min_lag_days before week t (expected: none)."""
    used = panel["eia_week"]
    gap = pd.Series(panel.index, index=panel.index) - used
    bad = used.notna() & (gap < pd.Timedelta(days=min_lag_days))
    return pd.DataFrame({"eia_week": used, "gap_days": gap.dt.days}).loc[bad]


# ---- 9. The weekly panel and the target ----

def week_index(start: str = SAMPLE_START, end: str = SAMPLE_END) -> pd.DatetimeIndex:
    """Every week-ending Friday of the sample: one fixed calendar for prices and EIA data."""
    return pd.date_range(start=start, end=end, freq=WEEK_FREQ)


def negative_price_weeks(week_index: pd.DatetimeIndex, name: str = "wti") -> pd.Series:
    """1 for a week with a non-positive price, so the robustness checks can drop it."""
    prices = read_series(name)
    weeks = prices[prices <= 0].index.to_series().resample(WEEK_FREQ).count()
    flag = weeks.reindex(week_index, fill_value=0)
    return (flag > 0).astype("int64").rename(f"{name}_negative_price_week")


def build_weekly_panel(start: str = SAMPLE_START, end: str = SAMPLE_END,
                       min_days: int = MIN_DAYS_PER_WEEK,
                       lag_days: int = EIA_RELEASE_LAG_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns and the weekly panel, from the raw price and EIA files."""
    returns = build_daily_returns()
    weeks = week_index(start, end)

    prices_panel = build_weekly_price_panel(returns, min_days=min_days).reindex(weeks)
    eia_panel = align_eia_to_weeks(weeks, build_eia_table(), lag_days=lag_days)
    flag = negative_price_weeks(weeks)

    panel = pd.concat([prices_panel, flag, eia_panel], axis=1)
    ordered = ([f"{name}_{var}" for name in PRICE_NAMES for var in PRICE_VARS]
               + [flag.name, "eia_week"] + EIA_NAMES)
    return returns, panel[ordered].rename_axis("date")


def check_panel(panel: pd.DataFrame, min_lag_days: int = MIN_EIA_LAG_DAYS) -> None:
    """Raise if the panel breaks a rule the later steps rely on."""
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


def panel_eia_missing_weeks(panel: pd.DataFrame,
                            names: list[str] = EIA_NAMES) -> pd.DataFrame:
    """Weeks with a missing EIA value in the panel, after each column starts."""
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


def build_targets(panel: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Next week's volatility: in logs to fit the models, as a variance to score them."""
    names = PRICE_NAMES if names is None else names
    columns = {}
    for name in names:
        prefix = "" if name == "wti" else f"{name}_"
        columns[f"{prefix}y"] = panel[f"{name}_log_rv"].shift(-1)
        columns[f"{prefix}y_var"] = panel[f"{name}_rv_adj"].shift(-1)
    return pd.DataFrame(columns, index=panel.index)


# ---- 10. Step 2: check and save the panel ----

def price_versions() -> str:
    """Compare the price files with the hashes step 1 recorded; warns, never stops."""
    hashes = price_hash_report()
    if hashes.empty:
        return "WARNING: no manifest found; run `python main.py --step 1` first."
    if not hashes["matches"].all():
        return ("WARNING: a price file differs from data/raw/manifest.csv: "
                + ", ".join(hashes.loc[~hashes["matches"], "metric"]))
    return "both price files match the manifest written by step 1"


def check_negative_price(returns: pd.DataFrame) -> str:
    """The one negative WTI price is the one in config, and its return is bridged."""
    negative = non_positive_prices("wti")
    if len(negative) != 1:
        raise AssertionError(f"expected one non-positive WTI price, found:\n{negative}")
    if negative.index[0] != pd.Timestamp(NEGATIVE_PRICE_DATE):
        raise AssertionError(f"negative price on {negative.index[0].date()}, "
                             f"config says {NEGATIVE_PRICE_DATE}")
    # the bridge joins the last positive price before it to the first one after it
    bridge = bridged_returns("wti")
    if len(bridge) != 1:
        raise AssertionError("expected exactly one bridged WTI return")
    row = bridge.iloc[0]
    if not np.isclose(row["ret"], np.log(row["price"] / row["from_price"])):
        raise AssertionError("the bridged return is not ln(price after / price before)")
    # the non-positive day has no return of its own, so the week has one return fewer
    week_end = pd.Timestamp(NEGATIVE_PRICE_WEEK)
    week = returns.loc[week_end - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK - 1):week_end]
    n_returns, days_covered = int(week["wti_ret"].notna().sum()), int(week["wti_days"].sum())
    if days_covered != DAYS_PER_WEEK or n_returns != DAYS_PER_WEEK - 1:
        raise AssertionError(f"week ending {week_end.date()}: {n_returns} returns "
                             f"covering {days_covered} days")
    return (f"check passed: WTI settled at {negative.iloc[0]:.2f} USD on {NEGATIVE_PRICE_DATE}; "
            f"one bridged return of {row['ret']:.3f} covers {int(row['days_covered'])} days")


def check_negative_week_flag(panel: pd.DataFrame) -> str:
    """The negative-price flag must mark exactly the week recorded in config."""
    flagged = panel.index[panel["wti_negative_price_week"] == 1]
    if list(flagged) != [pd.Timestamp(NEGATIVE_PRICE_WEEK)]:
        raise AssertionError(f"flagged weeks: {list(flagged)}")
    return f"check passed: only the week ending {NEGATIVE_PRICE_WEEK} carries the flag"


def check_panel_rules(panel: pd.DataFrame) -> str:
    """Unique sorted Fridays, and no row using EIA data published after it."""
    check_panel(panel)
    return ("check passed: one row per Friday, and every row uses an EIA week at least "
            f"{MIN_EIA_LAG_DAYS} days old")


def check_negative_week(panel: pd.DataFrame) -> str:
    """The negative-price week must cover a full week and keep its variance."""
    week = pd.Timestamp(NEGATIVE_PRICE_WEEK)
    if panel.loc[week, "wti_n_days"] != DAYS_PER_WEEK:
        raise AssertionError("the bridge should restore the week")
    if pd.isna(panel.loc[week, "wti_rv_adj"]) or panel.loc[week, "wti_negative_price_week"] != 1:
        raise AssertionError("the negative-price week lost its variance or its flag")
    return (f"check passed: the negative-price week covers {DAYS_PER_WEEK} trading days "
            f"and keeps its variance ({panel.loc[week, 'wti_rvol_ann']:.0f}% a year)")


def check_calmest_weeks(panel: pd.DataFrame, n: int = 5) -> str:
    """The calmest weeks must still show moving prices; a stale feed would not."""
    wti_prices = read_series("wti")
    for week in panel["wti_rvol_ann"].dropna().nsmallest(n).index:
        days = wti_prices.loc[week - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK - 1):week]
        if days.nunique() <= 1:
            raise AssertionError(f"{week.date()} looks stale: {days.tolist()}")
    return f"check passed: prices move in each of the {n} calmest weeks"


def check_panel_eia_values(panel: pd.DataFrame) -> str:
    """No EIA value may be missing in the panel after its column starts."""
    missing = panel_eia_missing_weeks(panel)
    if int(missing["n_missing_after_start"].sum()) != 0:
        raise AssertionError(missing[missing["n_missing_after_start"] > 0].to_string())
    return "check passed: no EIA value is missing after its series starts"


def check_hand_variance(returns: pd.DataFrame, panel: pd.DataFrame) -> str:
    """Rebuild the realised variance of one week by hand from its daily returns."""
    week = pd.Timestamp(HAND_CHECK_WEEK)
    # the week ending Friday `week` runs from the Saturday before it
    days = returns.loc[week - pd.Timedelta(days=DAYS_PER_CALENDAR_WEEK - 1):week,
                       ["wti_ret", "wti_days"]].dropna()
    rv_adj = float((days["wti_ret"] ** 2).sum()) * DAYS_PER_WEEK / int(days["wti_days"].sum())
    rvol = PERCENT * np.sqrt(WEEKS_PER_YEAR * rv_adj)
    if not (np.isclose(rv_adj, panel.loc[week, "wti_rv_adj"])
            and np.isclose(rvol, panel.loc[week, "wti_rvol_ann"])):
        raise AssertionError(f"the panel disagrees with the hand calculation for {week.date()}")
    return f"check passed: the week ending {week.date()} reproduces by hand ({rvol:.1f}% a year)"


def save_panel(returns: pd.DataFrame, panel: pd.DataFrame) -> str:
    """Write the daily returns and the panel, then read the panel back as a check."""
    DAILY_RETURNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    returns.to_csv(DAILY_RETURNS_PATH, date_format="%Y-%m-%d")
    panel.to_csv(WEEKLY_PANEL_PATH, date_format="%Y-%m-%d")
    check = pd.read_csv(WEEKLY_PANEL_PATH, parse_dates=["date", "eia_week"], index_col="date")
    if check.shape != panel.shape or not check.index.equals(panel.index):
        raise AssertionError("the panel read back from disk differs from the one written")
    return (f"saved {WEEKLY_PANEL_PATH.relative_to(ROOT)}: {panel.shape[0]} weeks from "
            f"{panel.index.min().date()} to {panel.index.max().date()}")


def make_weekly_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the daily returns and the weekly panel, check them, then save them."""
    print(price_versions())
    returns, panel = build_weekly_panel()
    # every check raises before the file it guards is written
    print(check_negative_price(returns))
    print(check_negative_week_flag(panel))
    print(check_panel_rules(panel))
    print(check_negative_week(panel))
    print(check_calmest_weeks(panel))
    print(check_panel_eia_values(panel))
    print(check_hand_variance(returns, panel))
    print(save_panel(returns, panel))
    return returns, panel
