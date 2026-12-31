"""Executable forward labels, counted in market sessions.

Signal after close[t] -> enter open[t+1] -> exit close[t+H].
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config.settings import settings
from src.utils import consensus_calendar, feature_path, load_universe, write_parquet

logger = logging.getLogger(__name__)

# Written by this or earlier versions; always dropped before recomputing.
_LABEL_PREFIXES = ("target", "fwd_", "label_")


def compute_targets(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    horizon: int | None = None,
) -> pd.DataFrame:
    """
    Attach labels. Keeps every row, so recent rows stay available for
    prediction (labels NaN), and running it again gives the same output.

    target_return    close[t+H] / open[t+1] - 1
    target_return_5d, target_return_10d   same entry, earlier exit
    target_vol_adj   target_return / (ATR% * sqrt(H)); diagnostic only
    target_mfe/mae   best High / worst Low over t+1..t+H versus entry
    fwd_vol          std of daily close returns from t to t+H
    label_ready_date session t+H, when all of the above become known

    The cross-sectional `target` rank is added in build_master.

    If the stock has no bar on the entry or exit session, the label is NaN.
    Nothing is filled in. Stocks that stop trading therefore lose their last
    labels: a known survivorship gap until delisting returns are available.
    """
    h = horizon or settings.TARGET_HORIZON
    base = df[[c for c in df.columns if not c.startswith(_LABEL_PREFIXES)]]
    px = base[["Open", "High", "Low", "Close"]].reindex(calendar)

    entry = px["Open"].shift(-1)
    entry = entry.where(entry > 0)
    lab = pd.DataFrame(index=calendar)
    lab["target_return"] = px["Close"].shift(-h) / entry - 1
    for n in (5, 10):
        lab[f"target_return_{n}d"] = px["Close"].shift(-n) / entry - 1

    valid = lab["target_return"].notna()
    # rolling(h) ending at t+h covers exactly t+1..t+h
    high = px["High"].rolling(h, min_periods=1).max().shift(-h)
    low = px["Low"].rolling(h, min_periods=1).min().shift(-h)
    lab["target_mfe"] = (high / entry - 1).where(valid)
    lab["target_mae"] = (low / entry - 1).where(valid)
    daily = px["Close"] / px["Close"].shift(1) - 1
    lab["fwd_vol"] = daily.rolling(h, min_periods=2).std().shift(-h).where(valid)
    lab["label_ready_date"] = pd.Series(calendar, index=calendar).shift(-h)

    out = base.join(lab, how="left")
    if settings.ATR_COL in out.columns:
        scale = out[settings.ATR_COL] * np.sqrt(h)
        out["target_vol_adj"] = out["target_return"] / scale.where(scale > 0)
    return out


def attach_targets_to_features(force: bool = True) -> int:
    """
    Rebuild the trading calendar and recompute labels in every feature file.

    Always recomputes (`force` is accepted for older callers and ignored), so
    labels can never be left over from an earlier definition.
    """
    settings.ensure_dirs()
    tickers = [t for t in load_universe()["ticker"] if feature_path(t).exists()]
    if not tickers:
        raise FileNotFoundError("No feature files - run the features stage first")

    dates = {
        t: pd.DatetimeIndex(pd.read_parquet(feature_path(t), columns=["Close"]).index)
        for t in tickers
    }
    calendar = consensus_calendar(dates)
    write_parquet(pd.DataFrame({"date": calendar}), settings.CALENDAR_PARQUET, index=False)

    for ticker in tickers:
        path = feature_path(ticker)
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index)
        write_parquet(compute_targets(df, calendar), path)

    logger.info("targets attached for %d tickers, calendar ends %s", len(tickers), calendar[-1].date())
    return len(tickers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    attach_targets_to_features()
