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
    write_parquet,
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


def drop_unfinished_bar(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop today's bar until 16:00 IST; before that it is still changing."""
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Kolkata")
    if now.hour >= 16:
        return df
    return df[df.index < now.tz_localize(None).normalize()]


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
    if not is_index:
        # Impossible bars are removed, so later stages treat them as missing
        tol = 1e-6 * out["Close"]
        ok = (
            out[["Open", "High", "Low"]].notna().all(axis=1)
            & (out["Low"] > 0)
            & (out["High"] + tol >= out[["Open", "Close"]].max(axis=1))
            & (out["Low"] - tol <= out[["Open", "Close"]].min(axis=1))
        )
        if not ok.all():
            days = [str(d.date()) for d in out.index[~ok]]
            logger.warning("%s: removed %d invalid OHLC bars: %s", ticker, len(days), days[:10])
            flags.append(f"bad_ohlc:{len(days)}")
            out = out[ok]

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
    force: bool = True,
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
    df = drop_unfinished_bar(df)
    df, flags = qa_clean(df, ticker, is_index=is_index)
    if "too_few_rows" in ",".join(flags) or df.empty:
        logger.warning("QA reject %s flags=%s", ticker, flags)
        time.sleep(pause)
        return None
    if flags:
        logger.info("%s flags=%s", ticker, flags)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(df, out_path)
    time.sleep(pause)
    return df


def download_all(force: bool = True) -> dict[str, int]:
    """
    Download universe stocks + indexes. Returns counts.

    By default the full history is refetched: adjusted prices change backwards
    after every split or dividend, so appending new bars would mix two scales.
    force=False keeps existing files (useful to resume an interrupted download).
    A failed refresh leaves the previous file in place; failures are listed.
    """
    settings.ensure_dirs()
    universe = load_universe()
    stats = {"stocks_ok": 0, "stocks_fail": 0, "indexes_ok": 0, "indexes_fail": 0}

    failed: list[str] = []
    for ticker in universe["ticker"]:
        df = download_ticker(ticker, out_path=raw_stock_path(ticker), force=force)
        if df is None:
            stats["stocks_fail"] += 1
            failed.append(ticker)
        else:
            stats["stocks_ok"] += 1

    for ticker in settings.INDEXES:
        df = download_ticker(ticker, out_path=raw_index_path(ticker), force=force, is_index=True)
        if df is None:
            stats["indexes_fail"] += 1
            failed.append(ticker)
        else:
            stats["indexes_ok"] += 1

    logger.info("download done: %s", stats)
    if failed:
        logger.warning("not refreshed: %s", failed)
    if stats["indexes_fail"]:
        raise RuntimeError(f"index download failed; not refreshed: {failed}")
    share = stats["stocks_ok"] / max(len(universe), 1)
    if share < settings.MIN_UNIVERSE_COVERAGE:
        raise RuntimeError(f"only {share:.0%} of stocks refreshed; failed: {failed}")
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_all()
