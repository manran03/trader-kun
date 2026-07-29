"""Shared helpers for the NSE ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import settings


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


def last_thursday_of_month(ts: pd.Timestamp) -> pd.Timestamp:
    """NSE monthly F&O expiry ≈ last Thursday of the month."""
    month_end = ts + pd.offsets.MonthEnd(0)
    # walk back to Thursday (weekday 3)
    offset = (month_end.weekday() - 3) % 7
    return month_end - pd.Timedelta(days=offset)


def days_to_fno_expiry(index: pd.DatetimeIndex) -> pd.Series:
    values = []
    for d in index:
        expiry = last_thursday_of_month(pd.Timestamp(d))
        if d > expiry:
            # already past this month's expiry → next month
            nxt = pd.Timestamp(d) + pd.offsets.MonthBegin(1)
            expiry = last_thursday_of_month(nxt + pd.offsets.MonthEnd(0))
        values.append((expiry - pd.Timestamp(d)).days)
    return pd.Series(values, index=index, name="days_to_expiry")


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = settings.NON_FEATURE_COLS | {"date"}
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    return cols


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

    dfs: list[pd.DataFrame] = []
    for ticker in universe_df["ticker"]:
        path = feature_path(ticker)
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if "date" not in df.columns:
            df = df.reset_index()
            if "index" in df.columns and "date" not in df.columns:
                df = df.rename(columns={"index": "date"})
        df["date"] = pd.to_datetime(df["date"])
        meta = universe_df.loc[ticker]
        start_year = int(meta["data_start_year"])
        df = df[df["date"].dt.year >= start_year + 1]
        if len(df) == 0:
            continue
        df["ticker"] = ticker
        df["sector"] = meta["sector"]
        df["tier"] = np.int8(int(meta["tier"]))
        # Downcast floats early to cut RAM ~50%
        float_cols = df.select_dtypes(include=["float64"]).columns
        df[float_cols] = df[float_cols].astype(np.float32)
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No feature files found in {feature_dir}")

    master = pd.concat(dfs, axis=0, ignore_index=True, copy=False)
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

    master.to_parquet(out_path, index=False)
    return master


def sanitize_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Replace ±inf with NaN for ML safety."""
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return out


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
    """Return most recent fold whose train_end < as_of."""
    as_of = pd.Timestamp(as_of)
    best: Path | None = None
    best_end: pd.Timestamp | None = None
    for fold in list_fold_dirs(models_dir):
        meta_path = fold / "meta.json"
        if not meta_path.exists():
            continue
        meta = load_json(meta_path)
        train_end = pd.Timestamp(meta["train_end"])
        if train_end < as_of and (best_end is None or train_end > best_end):
            best = fold
            best_end = train_end
    return best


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
