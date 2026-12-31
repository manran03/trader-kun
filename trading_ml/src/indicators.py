"""Pure pandas/numpy technical indicators (pandas-ta alternative for Py3.14)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    # No losses: 100 if there were gains, 50 if the price never moved.
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return out.mask((avg_loss == 0) & (avg_gain == 0), 50.0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.DataFrame:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr_atr = atr(high, low, close, length)
    plus_di = 100 * plus_dm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / tr_atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / length, min_periods=length, adjust=False).mean() / tr_atr
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    adx_s = dx.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    return pd.DataFrame({"ADX_14": adx_s, "DMP_14": plus_di, "DMN_14": minus_di})


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    hist = line - sig
    return pd.DataFrame({"MACD_12_26_9": line, "MACDs_12_26_9": sig, "MACDh_12_26_9": hist})


def bbands(close: pd.Series, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = sma(close, length)
    sd = close.rolling(length).std()
    upper = mid + std * sd
    lower = mid - std * sd
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    pct = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "BBU_20_2.0": upper,
            "BBL_20_2.0": lower,
            "BBM_20_2.0": mid,
            "BBB_20_2.0": bandwidth,
            "BBP_20_2.0": pct,
        }
    )


def kc(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 20, scalar: float = 2.0) -> pd.DataFrame:
    mid = ema(close, length)
    range_atr = atr(high, low, close, length)
    return pd.DataFrame(
        {
            "KCUe_20_2": mid + scalar * range_atr,
            "KCLe_20_2": mid - scalar * range_atr,
            "KCBe_20_2": mid,
        }
    )


def stoch(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k: int = 14,
    d: int = 3,
    smooth_k: int = 3,
) -> pd.DataFrame:
    lowest = low.rolling(k).min()
    highest = high.rolling(k).max()
    raw_k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    stoch_k = raw_k.rolling(smooth_k).mean()
    stoch_d = stoch_k.rolling(d).mean()
    return pd.DataFrame({"STOCHk_14_3_3": stoch_k, "STOCHd_14_3_3": stoch_d})


def willr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    hh = high.rolling(length).max()
    ll = low.rolling(length).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)


def cci(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(length).mean()
    mad = tp.rolling(length).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))


def roc(close: pd.Series, length: int = 10) -> pd.Series:
    return close.pct_change(length) * 100


def mom(close: pd.Series, length: int = 10) -> pd.Series:
    return close.diff(length)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, length: int = 14) -> pd.Series:
    tp = (high + low + close) / 3
    rmf = tp * volume
    delta = tp.diff()
    pos = rmf.where(delta > 0, 0.0)
    neg = rmf.where(delta < 0, 0.0)
    pos_sum = pos.rolling(length).sum()
    neg_sum = neg.rolling(length).sum()
    ratio = pos_sum / neg_sum.replace(0, np.nan)
    out = 100 - (100 / (1 + ratio))
    out = out.mask((neg_sum == 0) & (pos_sum > 0), 100.0)
    return out.mask((neg_sum == 0) & (pos_sum == 0), 50.0)


def ad(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    return (clv.fillna(0.0) * volume).cumsum()
