"""Target variable construction — 21-day excess return over Nifty."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config.settings import settings
from src.utils import feature_path, load_universe, raw_index_path

logger = logging.getLogger(__name__)


def compute_targets(
    df: pd.DataFrame,
    nifty_close: pd.Series,
    horizon: int | None = None,
) -> pd.DataFrame:
    """
    Attach primary + secondary targets.
    Features at t use data ≤ t; targets look forward to t+horizon.
    Last `horizon` rows get NaN targets (caller may drop).
    """
    horizon = horizon or settings.TARGET_HORIZON
    out = df.copy()
    close = out["Close"]

    out["fwd_return_21d"] = close.shift(-horizon) / close - 1
    nifty_fwd = nifty_close.shift(-horizon) / nifty_close - 1
    nifty_fwd = nifty_fwd.reindex(out.index)
    out["target"] = out["fwd_return_21d"] - nifty_fwd

    # Max high over next horizon days / current close - 1
    # rolling max of future highs: shift(-horizon) then rolling(horizon).max on reversed logic
    future_max_high = (
        out["High"].iloc[::-1].rolling(horizon, min_periods=horizon).max().iloc[::-1].shift(-1)
    )
    # Alternative clearer: for each t, max(High[t+1 : t+horizon])
    # Using shift(-k) over k=1..horizon
    highs = [out["High"].shift(-k) for k in range(1, horizon + 1)]
    future_max = pd.concat(highs, axis=1).max(axis=1)
    out["target_max_gain"] = future_max / close - 1

    out["target_binary"] = (out["target"] > settings.BINARY_EXCESS_THRESHOLD).astype("float")
    out["target_5d"] = close.shift(-5) / close - 1
    out["target_10d"] = close.shift(-10) / close - 1

    # Drop rows without complete forward window for primary target
    out = out.iloc[:-horizon] if len(out) > horizon else out.iloc[0:0]
    return out


def attach_targets_to_features(force: bool = False) -> int:
    """
    Read feature parquets, attach targets using Nifty close, overwrite feature files.
    Idempotent if target already present unless force=True.
    """
    settings.ensure_dirs()
    nifty_path = raw_index_path(settings.NIFTY_TICKER)
    if not nifty_path.exists():
        raise FileNotFoundError(f"Nifty data missing: {nifty_path}")

    nifty = pd.read_parquet(nifty_path)
    nifty.index = pd.to_datetime(nifty.index)
    nifty_close = nifty["Close"]

    universe = load_universe()
    n_ok = 0
    for ticker in universe["ticker"]:
        path = feature_path(ticker)
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index)
        if "target" in df.columns and not force:
            n_ok += 1
            continue
        # Need Close/High — should still be in feature file from OHLCV join
        if "Close" not in df.columns:
            from src.utils import raw_stock_path

            raw = pd.read_parquet(raw_stock_path(ticker))
            raw.index = pd.to_datetime(raw.index)
            df = df.join(raw[["Open", "High", "Low", "Close", "Volume"]], how="left", rsuffix="_raw")
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                if f"{col}_raw" in df.columns and col not in df.columns:
                    df[col] = df[f"{col}_raw"]
                df.drop(columns=[c for c in df.columns if c.endswith("_raw")], inplace=True, errors="ignore")

        try:
            out = compute_targets(df, nifty_close)
        except Exception as exc:  # noqa: BLE001
            logger.warning("targets failed %s: %s", ticker, exc)
            continue
        out.to_parquet(path)
        n_ok += 1

    logger.info("targets attached for %d tickers", n_ok)
    return n_ok


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    attach_targets_to_features(force=True)
