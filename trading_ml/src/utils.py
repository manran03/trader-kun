"""Shared helpers for the NSE ML pipeline."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import feature_allowlist, settings


logger = logging.getLogger(__name__)


def write_parquet(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write via a temp file so an interrupted write cannot corrupt `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, **kwargs)
    os.replace(tmp, path)


def check_reserved(date: pd.Timestamp | str, what: str, allow: bool = False) -> None:
    """Stop accidental use of the one-shot holdout."""
    if not allow and pd.Timestamp(date) >= pd.Timestamp(settings.RESERVED_HOLDOUT_START):
        raise ValueError(
            f"{what} reaches {pd.Timestamp(date).date()}, inside the reserved holdout "
            f"(from {settings.RESERVED_HOLDOUT_START}). Freeze the rules first, then pass "
            "--allow-reserved-holdout."
        )


def consensus_calendar(
    dates_by_ticker: dict[str, pd.DatetimeIndex], grace_days: int = 30
) -> pd.DatetimeIndex:
    """
    Market sessions = dates on which at least half of the listed stocks traded.

    A stock counts as listed from its first bar until `grace_days` after its
    last, so one early-updated or bad file cannot create a session by itself.
    """
    traded: pd.Series = pd.Series(dtype=float)
    parts = [pd.Series(1, index=pd.DatetimeIndex(d).unique()) for d in dates_by_ticker.values() if len(d)]
    if not parts:
        raise ValueError("no dates to build a trading calendar from")
    traded = pd.concat(parts).groupby(level=0).sum().sort_index()
    firsts = np.sort([p.index.min().to_datetime64() for p in parts])
    ends = np.sort([(p.index.max() + pd.Timedelta(days=grace_days)).to_datetime64() for p in parts])
    when = traded.index.to_numpy()
    listed = np.searchsorted(firsts, when, side="right") - np.searchsorted(ends, when, side="left")
    return pd.DatetimeIndex(traded.index[traded.to_numpy() >= 0.5 * listed], name="date")


def load_calendar() -> pd.DatetimeIndex:
    if not settings.CALENDAR_PARQUET.exists():
        raise FileNotFoundError("calendar.parquet missing - run the targets stage")
    return pd.DatetimeIndex(pd.read_parquet(settings.CALENDAR_PARQUET)["date"])


def load_universe(path: Path | None = None) -> pd.DataFrame:
    path = path or settings.UNIVERSE_CSV
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["ticker"], keep="first").reset_index(drop=True)
    df = df.set_index("ticker", drop=False)
    return df


def safe_ticker_filename(ticker: str) -> str:
    """Yahoo tickers like ^NSEI are invalid as raw filenames on Windows."""
    return ticker.replace("^", "").replace("/", "_")


def raw_stock_path(ticker: str) -> Path:
    return settings.RAW_STOCKS_DIR / f"{safe_ticker_filename(ticker)}.parquet"


def raw_index_path(ticker: str) -> Path:
    return settings.RAW_INDEXES_DIR / f"{safe_ticker_filename(ticker)}.parquet"


def feature_path(ticker: str) -> Path:
    return settings.FEATURES_DIR / f"{safe_ticker_filename(ticker)}.parquet"


def monthly_expiry(ts: pd.Timestamp) -> pd.Timestamp:
    """NSE monthly expiry: last Thursday, or last Tuesday from September 2025.

    Exchange holidays are not modelled.
    """
    month_end = ts + pd.offsets.MonthEnd(0)
    weekday = 1 if month_end >= pd.Timestamp("2025-09-01") else 3
    offset = (month_end.weekday() - weekday) % 7
    return month_end - pd.Timedelta(days=offset)


def days_to_fno_expiry(index: pd.DatetimeIndex) -> pd.Series:
    values = []
    for d in index:
        expiry = monthly_expiry(pd.Timestamp(d))
        if d > expiry:
            # already past this month's expiry → next month
            nxt = pd.Timestamp(d) + pd.offsets.MonthBegin(1)
            expiry = monthly_expiry(nxt + pd.offsets.MonthEnd(0))
        values.append((expiry - pd.Timestamp(d)).days)
    return pd.Series(values, index=index, name="days_to_expiry")


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Allowlisted features; fails if any is missing or looks like a label."""
    cols = feature_allowlist()
    bad = [
        c
        for c in cols
        if c in settings.NON_FEATURE_COLS or c.startswith(("target", "fwd_", "label"))
    ]
    if bad:
        raise ValueError(f"label/price columns in the feature allowlist: {bad}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"master is missing {len(missing)} features (rebuild it): {missing[:10]}")
    return cols


def feature_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The one preprocessing step shared by training and prediction: inf -> NaN."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing model features: {missing[:10]}")
    return df[cols].astype(np.float32).replace([np.inf, -np.inf], np.nan)


def build_master(
    feature_dir: Path | None = None,
    universe_df: pd.DataFrame | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """
    Concatenate per-ticker feature parquets, apply PIT tier filter,
    add cross-sectional ranks, write master.parquet.

    Memory-conscious: date as column (not shared index), float32 downcast,
    sort_values instead of sort_index on a huge duplicate DatetimeIndex.
    """
    import gc

    feature_dir = feature_dir or settings.FEATURES_DIR
    universe_df = universe_df if universe_df is not None else load_universe()
    out_path = out_path or settings.MASTER_PARQUET

    calendar = load_calendar()
    dfs: list[pd.DataFrame] = []
    missing: list[str] = []
    for ticker in universe_df["ticker"]:
        path = feature_path(ticker)
        if not path.exists():
            missing.append(ticker)
            continue
        df = pd.read_parquet(path)
        if "target_return" not in df.columns or "label_ready_date" not in df.columns:
            raise ValueError(f"{path.name} has no current labels - run the targets stage")
        if "date" not in df.columns:
            df = df.reset_index()
            if "index" in df.columns and "date" not in df.columns:
                df = df.rename(columns={"index": "date"})
        df["date"] = pd.to_datetime(df["date"])
        meta = universe_df.loc[ticker]
        start_year = int(meta["data_start_year"])
        df = df[df["date"].dt.year >= start_year + 1]
        # Eligible = a market session with a full year of price history behind it
        df = df[df["date"].isin(calendar) & df["dist_52w_high"].notna()]
        if len(df) == 0:
            continue
        df["ticker"] = ticker
        df["sector"] = meta["sector"]
        df["tier"] = np.int8(int(meta["tier"]))
        # Downcast floats early to cut RAM ~50%
        # (prices and labels stay float64: the backtest reconciles to the paisa)
        float_cols = [
            c
            for c in df.select_dtypes(include=["float64"]).columns
            if c not in settings.NON_FEATURE_COLS and not c.startswith(("target", "fwd_"))
        ]
        df[float_cols] = df[float_cols].astype(np.float32)
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No feature files found in {feature_dir}")

    coverage = 1 - len(missing) / len(universe_df)
    if coverage < settings.MIN_UNIVERSE_COVERAGE:
        raise RuntimeError(
            f"only {coverage:.0%} of the universe has feature files; refusing to write a "
            f"partial master. Missing e.g. {missing[:10]}"
        )
    if missing:
        logger.warning("%d tickers have no feature file: %s", len(missing), missing)

    master = pd.concat(dfs, axis=0, ignore_index=True)
    del dfs
    gc.collect()

    master = master.sort_values(["date", "ticker"], kind="mergesort")
    master = master.reset_index(drop=True)

    for col in settings.CROSS_SECTIONAL_RANK_COLS:
        if col in master.columns:
            master[f"{col}_rank"] = (
                master.groupby("date", sort=False)[col].rank(pct=True).astype(np.float32)
            )

    if "return_21d" in master.columns:
        sector_med = master.groupby(["date", "sector"], sort=False)["return_21d"].transform(
            "median"
        )
        master["sector_rel_21d"] = (master["return_21d"] - sector_med).astype(np.float32)

    # Primary label: same-date percentile rank among labelled, eligible stocks.
    # Needs no benchmark. Dates with too few stocks get no label.
    by_date = master.groupby("date", sort=False)["target_return"]
    n_labelled = by_date.transform("count")
    master["target"] = by_date.rank(pct=True).where(n_labelled >= settings.MIN_CROSS_SECTION)
    master["label_version"] = settings.LABEL_VERSION

    per_day = master.groupby("date").agg(eligible=("ticker", "size"), labelled=("target", "count"))
    settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    per_day.to_csv(settings.OUTPUTS_DIR / "eligible_per_day.csv")
    logger.info(
        "eligible stocks on %s: %d (median per day over the last 250: %d)",
        per_day.index[-1].date(),
        per_day["eligible"].iloc[-1],
        per_day["eligible"].tail(250).median(),
    )

    write_parquet(master, out_path, index=False)
    return master


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ensemble_predict(lgbm_pred: np.ndarray, rf_pred: np.ndarray) -> np.ndarray:
    w = settings.ENSEMBLE_WEIGHTS
    return w["lgbm"] * lgbm_pred + w["rf"] * rf_pred


def list_fold_dirs(models_dir: Path | None = None) -> list[Path]:
    models_dir = models_dir or settings.MODELS_DIR
    if not models_dir.exists():
        return []
    folds = [
        p
        for p in models_dir.iterdir()
        if p.is_dir()
        and (
            p.name.startswith("fold_")
            or p.name.startswith("holdout_")
            or p.name.startswith(settings.RETRAIN_FOLDER_PREFIX)
        )
    ]
    return sorted(folds, key=lambda p: p.name)


def get_latest_fold(as_of: pd.Timestamp, models_dir: Path | None = None) -> Path | None:
    """
    Newest current-label model that saw no data from `as_of` or later.

    Uses knowledge_cutoff: the last date whose prices influenced the model,
    including label windows and early-stopping rows (not the last feature date).
    """
    as_of = pd.Timestamp(as_of)
    best: tuple[pd.Timestamp, Path] | None = None
    for fold in list_fold_dirs(models_dir):
        meta_path = fold / "meta.json"
        if not meta_path.exists():
            continue
        meta = load_json(meta_path)
        if meta.get("label_version") != settings.LABEL_VERSION:
            logger.debug("ignoring %s: different label version", fold.name)
            continue
        cutoff = pd.Timestamp(meta["knowledge_cutoff"])
        if cutoff < as_of and (best is None or cutoff > best[0]):
            best = (cutoff, fold)
    return best[1] if best else None


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        out = out.set_index("date")
    else:
        out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    return out


def flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance sometimes returns MultiIndex columns."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df
