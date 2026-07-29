"""Download OHLCV from Yahoo Finance into parquet cache."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.settings import settings
from src.utils import (
    flatten_yf_columns,
    load_universe,
    raw_index_path,
    raw_stock_path,
)

logger = logging.getLogger(__name__)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = flatten_yf_columns(df)
    rename = {c: c.capitalize() if c.lower() in {"open", "high", "low", "close", "volume"} else c for c in df.columns}
    df = df.rename(columns=rename)
    # Handle Adj Close if present when auto_adjust=False; with auto_adjust Close is adjusted
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def qa_clean(df: pd.DataFrame, ticker: str, *, is_index: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Apply data-quality filters; return cleaned df and warning flags."""
    flags: list[str] = []
    if df.empty:
        flags.append("empty")
        return df, flags

    out = df.copy()
    out = out[out["Close"] > 0]
    # Indexes (esp. VIX) often have Volume==0; only drop zero-volume for stocks
    if "Volume" in out.columns and not is_index:
        out = out[out["Volume"] > 0]

    min_days = max(100, settings.MIN_TRADING_DAYS // 5) if is_index else settings.MIN_TRADING_DAYS
    if len(out) < min_days:
        flags.append(f"too_few_rows:{len(out)}")
        return out, flags

    # Missing days by year vs trading-day approx (252)
    years = out.groupby(out.index.year).size()
    for year, n in years.items():
        if n < 252 * (1 - settings.MAX_MISSING_YEAR_FRAC) and year not in (
            out.index.year.min(),
            out.index.year.max(),
        ):
            flags.append(f"sparse_year:{year}:{n}")

    ret = out["Close"].pct_change().abs()
    jump_days = int((ret > settings.PRICE_JUMP_FLAG).sum())
    if jump_days > 0:
        flags.append(f"price_jumps:{jump_days}")

    return out, flags


def download_ticker(
    ticker: str,
    start: str | None = None,
    out_path: Path | None = None,
    force: bool = False,
    pause: float = 0.15,
    is_index: bool | None = None,
) -> pd.DataFrame | None:
    start = start or settings.DOWNLOAD_START
    out_path = out_path or raw_stock_path(ticker)
    if is_index is None:
        is_index = ticker in settings.INDEXES or ticker.startswith("^")

    if out_path.exists() and not force:
        logger.info("skip existing %s", ticker)
        return pd.read_parquet(out_path)

    try:
        raw = yf.download(
            ticker,
            start=start,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("download failed %s: %s", ticker, exc)
        time.sleep(pause)
        return None

    if raw is None or raw.empty:
        logger.warning("no data %s", ticker)
        time.sleep(pause)
        return None

    df = _normalize_ohlcv(raw)
    df, flags = qa_clean(df, ticker, is_index=is_index)
    if "too_few_rows" in ",".join(flags) or df.empty:
        logger.warning("QA reject %s flags=%s", ticker, flags)
        time.sleep(pause)
        return None
    if flags:
        logger.info("%s flags=%s", ticker, flags)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    time.sleep(pause)
    return df


def download_all(force: bool = False) -> dict[str, int]:
    """Download universe stocks + indexes. Returns counts."""
    settings.ensure_dirs()
    universe = load_universe()
    stats = {"stocks_ok": 0, "stocks_fail": 0, "indexes_ok": 0, "indexes_fail": 0}

    for ticker in universe["ticker"]:
        df = download_ticker(ticker, out_path=raw_stock_path(ticker), force=force)
        if df is None:
            stats["stocks_fail"] += 1
        else:
            stats["stocks_ok"] += 1

    for ticker in settings.INDEXES:
        df = download_ticker(ticker, out_path=raw_index_path(ticker), force=force, is_index=True)
        if df is None:
            stats["indexes_fail"] += 1
        else:
            stats["indexes_ok"] += 1

    logger.info("download done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_all()
