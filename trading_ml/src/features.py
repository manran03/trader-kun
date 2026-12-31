"""Feature engineering for NSE stocks and indexes (sections 3A–3J)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import settings
from src.utils import (
    days_to_fno_expiry,
    feature_path,
    load_universe,
    raw_index_path,
    raw_stock_path,
    write_parquet,
)

from src import indicators as ta

logger = logging.getLogger(__name__)


def compute_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stock/index technical features from OHLCV. Past-only rolling windows."""
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"] if "Volume" in out.columns else pd.Series(1.0, index=out.index)

    # ---- 3A Price & returns ----
    for n in settings.RETURN_LOOKBACKS:
        out[f"return_{n}d"] = close.pct_change(n)

    for n in settings.HIGH_LOW_LOOKBACKS:
        out[f"high_{n}d"] = high.rolling(n).max() / close - 1
        out[f"low_{n}d"] = low.rolling(n).min() / close - 1

    for n in settings.MA_LOOKBACKS:
        out[f"price_vs_ma{n}"] = close / close.rolling(n).mean() - 1

    out["gap"] = out["Open"] / close.shift(1) - 1
    out["intraday_range"] = (high - low) / close

    # ---- 3B Volume ----
    out["volume_change_1d"] = volume.pct_change(1)
    out["volume_change_5d"] = volume.pct_change(5)
    for n in settings.VOLUME_AVG_LOOKBACKS:
        out[f"volume_vs_avg{n}d"] = volume / volume.rolling(n).mean()
    out["volume_trend"] = volume.rolling(5).mean() / volume.rolling(20).mean()

    # ---- 3C Trend ----
    ema_cols = {}
    for period in settings.EMA_PERIODS:
        ema = ta.ema(close, length=period)
        ema_cols[period] = ema
        out[f"ema_{period}"] = ema / close - 1

    out["ema_9_21_cross"] = out["ema_9"] - out["ema_21"]
    out["ema_21_50_cross"] = out["ema_21"] - out["ema_50"]
    out["ema_50_200_cross"] = out["ema_50"] - out["ema_200"]

    adx = ta.adx(high, low, close, length=14)
    if adx is not None and not adx.empty:
        out["adx"] = adx.get("ADX_14", adx.iloc[:, 0])
        # column names vary slightly across pandas-ta versions
        for cand, dest in (("DMP_14", "di_plus"), ("DMN_14", "di_minus")):
            if cand in adx.columns:
                out[dest] = adx[cand]
        if "di_plus" in out.columns and "di_minus" in out.columns:
            out["di_diff"] = out["di_plus"] - out["di_minus"]

    macd = ta.macd(close)
    if macd is not None and not macd.empty:
        for src, dest in (
            ("MACD_12_26_9", "macd"),
            ("MACDs_12_26_9", "macd_signal"),
            ("MACDh_12_26_9", "macd_hist"),
        ):
            if src in macd.columns:
                out[dest] = macd[src] / close  # rupee MACD would leak later splits
        if "macd" in out.columns and "macd_signal" in out.columns:
            out["macd_cross"] = out["macd"] - out["macd_signal"]

    # ---- 3D Volatility ----
    atr14 = ta.atr(high, low, close, length=14)
    atr5 = ta.atr(high, low, close, length=5)
    if atr14 is not None:
        out["atr_14"] = atr14 / close
    if atr5 is not None:
        out["atr_5"] = atr5 / close

    bb = ta.bbands(close, length=20, std=2)
    if bb is not None and not bb.empty:
        # column names depend on version: BBU_20_2.0 etc.
        upper = next((c for c in bb.columns if c.startswith("BBU")), None)
        lower = next((c for c in bb.columns if c.startswith("BBL")), None)
        pct = next((c for c in bb.columns if c.startswith("BBP")), None)
        width = next((c for c in bb.columns if c.startswith("BBB")), None)
        if upper:
            out["bb_upper"] = bb[upper] / close - 1
        if lower:
            out["bb_lower"] = bb[lower] / close - 1
        if pct:
            out["bb_pct"] = bb[pct]
        if width:
            out["bb_width"] = bb[width]

    for n in settings.HVOL_LOOKBACKS:
        out[f"hvol_{n}d"] = out["return_1d"].rolling(n).std() * np.sqrt(252)

    kc = ta.kc(high, low, close)
    if kc is not None and not kc.empty:
        ku = next((c for c in kc.columns if "KCU" in c.upper() or c.startswith("KCUe")), None)
        kl = next((c for c in kc.columns if "KCL" in c.upper() or c.startswith("KCLe")), None)
        # broader match
        if ku is None:
            ku = next((c for c in kc.columns if "U" in c and "KC" in c), None)
        if kl is None:
            kl = next((c for c in kc.columns if "L" in c and "KC" in c), None)
        if ku:
            out["kc_upper"] = kc[ku] / close - 1
        if kl:
            out["kc_lower"] = kc[kl] / close - 1

    # ---- 3E Momentum ----
    rsi14 = ta.rsi(close, length=14)
    rsi7 = ta.rsi(close, length=7)
    if rsi14 is not None:
        out["rsi_14"] = rsi14
    if rsi7 is not None:
        out["rsi_7"] = rsi7

    stoch = ta.stoch(high, low, close)
    if stoch is not None and not stoch.empty:
        kcol = next((c for c in stoch.columns if c.startswith("STOCHk")), None)
        dcol = next((c for c in stoch.columns if c.startswith("STOCHd")), None)
        if kcol:
            out["stoch_k"] = stoch[kcol]
        if dcol:
            out["stoch_d"] = stoch[dcol]

    willr = ta.willr(high, low, close, length=14)
    if willr is not None:
        out["willr"] = willr

    cci = ta.cci(high, low, close, length=20)
    if cci is not None:
        out["cci_20"] = cci

    for n in settings.ROC_LOOKBACKS:
        roc = ta.roc(close, length=n)
        if roc is not None:
            out[f"roc_{n}"] = roc

    mom10 = ta.mom(close, length=10)
    mom21 = ta.mom(close, length=21)
    if mom10 is not None:
        out["mom_10"] = mom10 / close  # normalize
    if mom21 is not None:
        out["mom_21"] = mom21 / close

    # ---- 3F Volume-price ----
    obv = ta.obv(close, volume)
    if obv is not None:
        out["obv_zscore"] = (obv - obv.rolling(20).mean()) / obv.rolling(20).std()

    mfi = ta.mfi(high, low, close, volume, length=14)
    if mfi is not None:
        out["mfi_14"] = mfi

    ad = ta.ad(high, low, close, volume)
    if ad is not None:
        out["ad"] = ad
        out["ad_zscore"] = (ad - ad.rolling(20).mean()) / ad.rolling(20).std()

    vwap_num = (close * volume).rolling(10).sum()
    vwap_den = volume.rolling(10).sum()
    # Only the ratio is kept: an adjusted price *level* encodes later splits/dividends.
    out["price_vs_vwap"] = close / (vwap_num / vwap_den) - 1

    # ---- 3G Pattern / structure ----
    out["dist_52w_high"] = close / high.rolling(252).max() - 1
    out["dist_52w_low"] = close / low.rolling(252).min() - 1
    out["dist_20d_high"] = close / high.rolling(20).max() - 1
    out["dist_20d_low"] = close / low.rolling(20).min() - 1
    out["price_accel"] = out["return_1d"] - out["return_1d"].shift(1)

    up_day = (out["return_1d"] > 0).astype(int)
    streak_id = (up_day != up_day.shift()).cumsum()
    streak = up_day.groupby(streak_id).cumcount() + 1
    out["streak"] = streak * (2 * up_day - 1)

    # ---- 3J Calendar ----
    idx = out.index
    out["day_of_week"] = idx.dayofweek
    out["day_of_month"] = idx.day
    out["week_of_year"] = idx.isocalendar().week.astype(int)
    out["month"] = idx.month
    out["quarter"] = idx.quarter
    out["is_month_end"] = idx.is_month_end.astype(int)
    out["is_quarter_end"] = idx.is_quarter_end.astype(int)
    out["is_jan"] = (idx.month == 1).astype(int)
    out["is_dec"] = (idx.month == 12).astype(int)
    out["days_to_expiry"] = days_to_fno_expiry(idx)

    # Drop unbounded raw AD if kept
    if "ad" in out.columns:
        out = out.drop(columns=["ad"])

    return out


def compute_index_feature_frame(ohlcv: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Subset of features for an index, renamed with prefix."""
    feats = compute_base_features(ohlcv)
    cols = [c for c in settings.INDEX_FEATURE_COLS if c in feats.columns]
    sub = feats[cols].copy()
    sub.columns = [f"{prefix}_{c}" for c in sub.columns]

    if prefix == "vix":
        sub["vix_level"] = ohlcv["Close"]
        sub["vix_change_1d"] = ohlcv["Close"].pct_change(1)
        sub["vix_change_5d"] = ohlcv["Close"].pct_change(5)
        # Approximate percentile: rank within rolling window via expanding formula
        # (x - rolling_min) / (rolling_max - rolling_min)
        roll_min = ohlcv["Close"].rolling(252, min_periods=21).min()
        roll_max = ohlcv["Close"].rolling(252, min_periods=21).max()
        sub["vix_percentile_252d"] = (ohlcv["Close"] - roll_min) / (roll_max - roll_min).replace(0, np.nan)
    return sub


def add_relative_features(stock: pd.DataFrame, nifty: pd.DataFrame) -> pd.DataFrame:
    """3I — stock vs Nifty alpha and beta."""
    out = stock.copy()
    n = nifty.reindex(out.index)
    if "return_5d" in out.columns and "return_5d" in n.columns:
        out["alpha_5d"] = out["return_5d"] - n["return_5d"]
    if "return_21d" in out.columns and "return_21d" in n.columns:
        out["alpha_21d"] = out["return_21d"] - n["return_21d"]
    if "return_1d" in out.columns and "return_1d" in n.columns:
        cov = out["return_1d"].rolling(60).cov(n["return_1d"])
        var = n["return_1d"].rolling(60).var()
        out["beta_60d"] = cov / var
    return out


def load_all_index_features() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for ticker, prefix in settings.INDEX_PREFIXES.items():
        path = raw_index_path(ticker)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing index data for {ticker} ({path}). Download it, or remove the "
                "index from INDEXES and INDEX_PREFIXES in config/settings.py."
            )
        ohlcv = pd.read_parquet(path)
        ohlcv.index = pd.to_datetime(ohlcv.index)
        frames[prefix] = compute_index_feature_frame(ohlcv, prefix)
    return frames


def build_ticker_features(
    ticker: str,
    index_frames: dict[str, pd.DataFrame] | None = None,
    nifty_base: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    path = raw_stock_path(ticker)
    if not path.exists():
        return None
    ohlcv = pd.read_parquet(path)
    ohlcv.index = pd.to_datetime(ohlcv.index)
    feats = compute_base_features(ohlcv)

    if index_frames is None:
        index_frames = load_all_index_features()

    for _prefix, iframe in index_frames.items():
        aligned = iframe.reindex(feats.index)
        feats = feats.join(aligned, how="left")

    if nifty_base is None:
        nifty_path = raw_index_path(settings.NIFTY_TICKER)
        if nifty_path.exists():
            nifty_ohlcv = pd.read_parquet(nifty_path)
            nifty_ohlcv.index = pd.to_datetime(nifty_ohlcv.index)
            nifty_base = compute_base_features(nifty_ohlcv)

    if nifty_base is not None:
        feats = add_relative_features(feats, nifty_base)

    return feats


def build_all_features(force: bool = True) -> int:
    """Write per-ticker feature parquets. Returns count written."""
    settings.ensure_dirs()
    universe = load_universe()
    index_frames = load_all_index_features()

    nifty_base = None
    nifty_path = raw_index_path(settings.NIFTY_TICKER)
    if nifty_path.exists():
        nifty_ohlcv = pd.read_parquet(nifty_path)
        nifty_ohlcv.index = pd.to_datetime(nifty_ohlcv.index)
        nifty_base = compute_base_features(nifty_ohlcv)

    n_ok = 0
    failed: dict[str, str] = {}
    for ticker in universe["ticker"]:
        out = feature_path(ticker)
        if out.exists() and not force:
            n_ok += 1
            continue
        try:
            feats = build_ticker_features(ticker, index_frames=index_frames, nifty_base=nifty_base)
        except Exception as exc:  # noqa: BLE001
            failed[ticker] = repr(exc)
            continue
        if feats is None or feats.empty:
            continue
        write_parquet(feats, out)
        n_ok += 1
        if n_ok % 50 == 0:
            logger.info("features written for %d tickers", n_ok)

    if failed:
        raise RuntimeError(f"feature build failed for {len(failed)} tickers: {failed}")
    logger.info("feature build done: %d tickers", n_ok)
    return n_ok


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_all_features(force=True)
