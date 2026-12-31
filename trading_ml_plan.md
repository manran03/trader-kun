# NSE ML Trading System — Full Architecture & Plan

---

## Overview

Build a machine learning system that:
1. Downloads 25 years of OHLCV data for 500–1000 NSE stocks + major indexes
2. Engineers 150+ features per stock per day
3. Trains an ensemble model (LGBM + RF) using expanding walk-forward validation
4. Produces a daily ranked list of stocks with highest predicted 14-day max-High upside excess over Nifty

---

## Directory Structure

```
trading_ml/
│
├── config/
│   └── settings.py              # all constants, paths, hyperparams
│
├── data/
│   ├── raw/                     # parquet files, one per ticker
│   │   ├── stocks/
│   │   │   ├── RELIANCE.NS.parquet
│   │   │   └── ...
│   │   └── indexes/
│   │       ├── ^BSESN.parquet   # Sensex
│   │       ├── ^NSEI.parquet    # Nifty 50
│   │       └── ...
│   ├── features/                # feature store, one parquet per ticker
│   │   ├── RELIANCE.NS.parquet
│   │   └── ...
│   ├── master.parquet           # all tickers + features merged into one big df
│   └── universe.csv             # tiered universe list with metadata
│
├── models/
│   └── walk_forward/
│       ├── fold_2003/
│       │   ├── lgbm.pkl
│       │   ├── rf.pkl
│       │   └── meta.json        # fold dates, val metrics
│       ├── fold_2004/
│       └── ...
│
├── outputs/
│   ├── predictions/             # daily prediction CSVs
│   ├── feature_importance/      # SHAP values per fold
│   └── backtest/                # backtest results
│
├── src/
│   ├── download.py
│   ├── features.py
│   ├── targets.py
│   ├── train.py
│   ├── predict.py
│   ├── backtest.py
│   └── utils.py
│
├── notebooks/                   # EDA, debugging, analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_backtest_analysis.ipynb
│
└── main.py                      # orchestrator — run full pipeline
```

---

## Stage 1 — Universe Definition (`config/settings.py` + `data/universe.csv`)

### Tiered Universe Strategy

Instead of pulling all current Nifty 500 (survivorship bias), we tier by approximate era:

| Tier | Count | History Available | Rationale |
|------|-------|-------------------|-----------|
| Tier 1 | ~100 stocks | 2000–present | Large-cap, long-listed: RELIANCE, TCS, INFY, HDFC, ITC etc |
| Tier 2 | ~150 stocks | 2005–present | Mid-large cap listed pre-2005 |
| Tier 3 | ~150 stocks | 2010–present | Mid-cap, listed pre-2010 |
| Tier 4 | ~100 stocks | 2015–present | Smaller/newer names |
| Tier 5 | ~100 stocks | 2018–present | Recent listings |

**Implementation**: `universe.csv` has columns: `ticker`, `tier`, `data_start_year`, `sector`, `market_cap_bucket`

When building the master dataset, for a given date `t`, only include a stock if `t >= stock.data_start_year + 1 year buffer`.

### Indexes to Pull (always full history)

```python
INDEXES = {
    "^NSEI":    "Nifty 50",
    "^BSESN":  "Sensex",
    "^NSEBANK": "Bank Nifty",
    "^CNXIT":   "Nifty IT",
    "^NSMIDCP": "Nifty Midcap",
    "^INDIAVIX": "India VIX",
}
```

---

## Stage 2 — Data Download (`src/download.py`)

### What to Download

For every ticker in universe + all indexes:
- Daily OHLCV from Yahoo Finance (`yfinance`)
- Adjusted close (handles splits, dividends)
- As far back as Yahoo has data (usually 2000–2001 for large NSE stocks)

### Download Logic

```python
# Pseudocode
def download_ticker(ticker, start="2000-01-01"):
    df = yf.download(ticker, start=start, auto_adjust=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.dropna(subset=["Close"], inplace=True)
    df.to_parquet(f"data/raw/stocks/{ticker}.parquet")
```

### Data Quality Checks (run after download)

- Drop rows where `Close <= 0`
- Drop rows where `Volume == 0` (non-trading days)
- Flag tickers with >10% missing days in any year
- Check for price jumps >80% in a single day (likely split not adjusted — flag for manual review)
- Minimum rows threshold: skip ticker if fewer than 500 trading days

### Output

One parquet per ticker. Schema:
```
date (index), Open, High, Low, Close, Volume
```

---

## Stage 3 — Feature Engineering (`src/features.py`)

All features computed **per stock per day**. Library: `pandas-ta` (covers 130+ indicators in one line).

### 3A — Price & Return Features

```python
# Returns over multiple lookbacks
for n in [1, 2, 3, 5, 10, 15, 21, 42, 63]:
    df[f"return_{n}d"] = df["Close"].pct_change(n)

# Rolling max/min (normalized)
for n in [5, 10, 21, 42]:
    df[f"high_{n}d"] = df["High"].rolling(n).max() / df["Close"] - 1
    df[f"low_{n}d"]  = df["Low"].rolling(n).min()  / df["Close"] - 1

# Price vs rolling mean
for n in [10, 20, 50, 200]:
    df[f"price_vs_ma{n}"] = df["Close"] / df["Close"].rolling(n).mean() - 1

# Gap (open vs prev close)
df["gap"] = df["Open"] / df["Close"].shift(1) - 1

# Intraday range
df["intraday_range"] = (df["High"] - df["Low"]) / df["Close"]
```

### 3B — Volume Features

```python
df["volume_change_1d"] = df["Volume"].pct_change(1)
df["volume_change_5d"] = df["Volume"].pct_change(5)

for n in [5, 10, 20]:
    df[f"volume_vs_avg{n}d"] = df["Volume"] / df["Volume"].rolling(n).mean()

# Volume trend
df["volume_trend"] = df["Volume"].rolling(5).mean() / df["Volume"].rolling(20).mean()
```

### 3C — Trend Indicators

```python
# EMAs
for period in [9, 21, 50, 200]:
    df[f"ema_{period}"] = ta.ema(df["Close"], length=period) / df["Close"] - 1  # normalized

# EMA crossover signals
df["ema_9_21_cross"]  = df["ema_9"]  - df["ema_21"]   # positive = fast above slow
df["ema_21_50_cross"] = df["ema_21"] - df["ema_50"]
df["ema_50_200_cross"]= df["ema_50"] - df["ema_200"]

# ADX + DI
adx = ta.adx(df["High"], df["Low"], df["Close"], length=14)
df["adx"]    = adx["ADX_14"]
df["di_plus"]  = adx["DMP_14"]
df["di_minus"] = adx["DMN_14"]
df["di_diff"]  = df["di_plus"] - df["di_minus"]

# MACD
macd = ta.macd(df["Close"])
df["macd"]        = macd["MACD_12_26_9"]
df["macd_signal"] = macd["MACDs_12_26_9"]
df["macd_hist"]   = macd["MACDh_12_26_9"]
df["macd_cross"]  = df["macd"] - df["macd_signal"]
```

### 3D — Volatility Indicators

```python
# ATR (normalized)
df["atr_14"] = ta.atr(df["High"], df["Low"], df["Close"], length=14) / df["Close"]
df["atr_5"]  = ta.atr(df["High"], df["Low"], df["Close"], length=5)  / df["Close"]

# Bollinger Bands
bb = ta.bbands(df["Close"], length=20, std=2)
df["bb_upper"]     = bb["BBU_20_2.0"] / df["Close"] - 1
df["bb_lower"]     = bb["BBL_20_2.0"] / df["Close"] - 1
df["bb_pct"]       = bb["BBP_20_2.0"]   # %B: where price is in the band (0=lower, 1=upper)
df["bb_width"]     = bb["BBB_20_2.0"]   # bandwidth: how wide the band is

# Historical volatility
for n in [10, 21, 42, 63]:
    df[f"hvol_{n}d"] = df["return_1d"].rolling(n).std() * (252 ** 0.5)  # annualized

# Keltner Channels
kc = ta.kc(df["High"], df["Low"], df["Close"])
df["kc_upper"] = kc["KCUe_20_2"] / df["Close"] - 1
df["kc_lower"] = kc["KCLe_20_2"] / df["Close"] - 1
```

### 3E — Momentum Indicators

```python
# RSI
df["rsi_14"] = ta.rsi(df["Close"], length=14)
df["rsi_7"]  = ta.rsi(df["Close"], length=7)

# Stochastic
stoch = ta.stoch(df["High"], df["Low"], df["Close"])
df["stoch_k"] = stoch["STOCHk_14_3_3"]
df["stoch_d"] = stoch["STOCHd_14_3_3"]

# Williams %R
df["willr"] = ta.willr(df["High"], df["Low"], df["Close"], length=14)

# CCI
df["cci_20"] = ta.cci(df["High"], df["Low"], df["Close"], length=20)

# Rate of Change
for n in [5, 10, 21]:
    df[f"roc_{n}"] = ta.roc(df["Close"], length=n)

# Momentum
df["mom_10"] = ta.mom(df["Close"], length=10)
df["mom_21"] = ta.mom(df["Close"], length=21)
```

### 3F — Volume-Price Indicators

```python
# OBV (normalized — convert to rolling zscore)
obv = ta.obv(df["Close"], df["Volume"])
df["obv_zscore"] = (obv - obv.rolling(20).mean()) / obv.rolling(20).std()

# Money Flow Index
df["mfi_14"] = ta.mfi(df["High"], df["Low"], df["Close"], df["Volume"], length=14)

# Accumulation/Distribution
df["ad"] = ta.ad(df["High"], df["Low"], df["Close"], df["Volume"])
df["ad_zscore"] = (df["ad"] - df["ad"].rolling(20).mean()) / df["ad"].rolling(20).std()

# VWAP (rolling — true VWAP needs intraday)
df["vwap_10d"] = (df["Close"] * df["Volume"]).rolling(10).sum() / df["Volume"].rolling(10).sum()
df["price_vs_vwap"] = df["Close"] / df["vwap_10d"] - 1
```

### 3G — Pattern / Structure Features

```python
# 52-week high/low distance
df["dist_52w_high"] = df["Close"] / df["High"].rolling(252).max() - 1
df["dist_52w_low"]  = df["Close"] / df["Low"].rolling(252).min() - 1

# Near support/resistance (recent pivot high/low)
df["dist_20d_high"] = df["Close"] / df["High"].rolling(20).max() - 1
df["dist_20d_low"]  = df["Close"] / df["Low"].rolling(20).min() - 1

# Price acceleration (2nd derivative of price)
df["price_accel"] = df["return_1d"] - df["return_1d"].shift(1)

# Consecutive up/down days
df["up_day"] = (df["return_1d"] > 0).astype(int)
df["streak"] = df["up_day"].groupby((df["up_day"] != df["up_day"].shift()).cumsum()).cumcount() + 1
df["streak"] = df["streak"] * (2 * df["up_day"] - 1)  # negative for down streaks
```

### 3H — Market Context Features (Index Features)

For EACH of the 6 indexes, compute a subset of the above:

```python
INDEX_FEATURES = [
    "return_1d", "return_5d", "return_21d",
    "ema_9_21_cross", "ema_21_50_cross",
    "adx", "rsi_14", "bb_pct", "bb_width",
    "hvol_21d", "atr_14",
    "dist_52w_high", "dist_52w_low",
]
```

Prefix each with index name: `nifty50_return_1d`, `banknifty_rsi_14`, `vix_return_1d` etc.

**VIX specifically**: add `vix_level`, `vix_change_1d`, `vix_change_5d`, `vix_percentile_252d`

### 3I — Relative / Cross-Sectional Features

```python
# Stock vs Nifty
df["alpha_5d"]  = df["return_5d"]  - nifty["return_5d"]
df["alpha_21d"] = df["return_21d"] - nifty["return_21d"]

# Rolling beta (60-day)
cov  = df["return_1d"].rolling(60).cov(nifty["return_1d"])
var  = nifty["return_1d"].rolling(60).var()
df["beta_60d"] = cov / var

# Sector relative strength (stock return vs sector median return)
# compute after all stocks in a sector are processed

# Cross-sectional rank features (where is this stock vs all others today)
# compute after all stocks merged into master df
# df["return_21d_rank"] = df.groupby("date")["return_21d"].rank(pct=True)
```

### 3J — Calendar Features

```python
df["day_of_week"]   = df.index.dayofweek        # 0=Mon, 4=Fri
df["day_of_month"]  = df.index.day
df["week_of_year"]  = df.index.isocalendar().week.astype(int)
df["month"]         = df.index.month
df["quarter"]       = df.index.quarter
df["is_month_end"]  = df.index.is_month_end.astype(int)
df["is_quarter_end"]= df.index.is_quarter_end.astype(int)
df["is_jan"]        = (df.index.month == 1).astype(int)   # Jan effect
df["is_dec"]        = (df.index.month == 12).astype(int)
```

NSE F&O expiry is last Thursday of month — add `days_to_expiry` feature.

### Total Feature Count

| Category | Approx Features |
|----------|----------------|
| Price & returns | ~25 |
| Volume | ~8 |
| Trend indicators | ~15 |
| Volatility | ~12 |
| Momentum | ~12 |
| Volume-price | ~8 |
| Pattern/structure | ~8 |
| Index context (6 indexes × ~12) | ~72 |
| Relative/cross-sectional | ~8 |
| Calendar | ~12 |
| **Total** | **~180 features** |

---

## Stage 4 — Target Variable (`src/targets.py`)

### Primary Target

**14-day max-High upside excess over Nifty 50 (regression)** — `TARGET_HORIZON = 14`

```python
def compute_targets(df, nifty_close, horizon=14):
    # Nifty endpoint return over the same horizon
    nifty_fwd = nifty_close.shift(-horizon) / nifty_close - 1

    # Max High over next `horizon` trading sessions
    highs = [df["High"].shift(-k) for k in range(1, horizon + 1)]
    df["target_max_gain"] = pd.concat(highs, axis=1).max(axis=1) / df["Close"] - 1

    # Primary: path max upside − Nifty 14d close return (relative ranking)
    df["target"] = df["target_max_gain"] - nifty_fwd.reindex(df.index)

    # Drop last `horizon` rows (future not available)
    df = df.iloc[:-horizon]
    return df
```

### Secondary Targets (compute, store, use later for analysis)

```python
df["fwd_return_14d"]   = df["Close"].shift(-14) / df["Close"] - 1   # endpoint close return
df["fwd_excess_14d"]   = df["fwd_return_14d"] - nifty_fwd           # endpoint excess
df["target_binary"]    = (df["target"] > 0.03).astype(int)          # primary > 3%
df["target_5d"]        = df["Close"].shift(-5)  / df["Close"] - 1
df["target_10d"]       = df["Close"].shift(-10) / df["Close"] - 1
```

**Use `target` (max-High upside − Nifty) as primary for regression.** Endpoint excess (`fwd_excess_14d`) is kept for diagnostics. Can switch to binary for classification experiments later.

---

## Stage 5 — Master Dataset (`src/utils.py`)

```python
def build_master(feature_dir, universe_df):
    dfs = []
    for ticker in universe_df["ticker"]:
        df = pd.read_parquet(f"{feature_dir}/{ticker}.parquet")
        df["ticker"] = ticker
        df["sector"] = universe_df.loc[ticker, "sector"]
        df["tier"]   = universe_df.loc[ticker, "tier"]

        # Apply PIT filter: only use rows after data_start + 1yr buffer
        start = universe_df.loc[ticker, "data_start_year"]
        df = df[df.index.year >= start + 1]
        dfs.append(df)

    master = pd.concat(dfs).sort_index()

    # Cross-sectional rank features (computed on full master)
    for col in ["return_5d", "return_21d", "rsi_14", "adx", "hvol_21d"]:
        master[f"{col}_rank"] = master.groupby("date")[col].rank(pct=True)

    master.to_parquet("data/master.parquet")
    return master
```

**Master parquet schema**: `date (index), ticker, sector, tier, [~180 features], target`

---

## Stage 6 — Walk-Forward Training (`src/train.py`)

### Expanding Window Walk-Forward

```
Train: 2001-01-01 → 2002-12-31  |  Val: 2003-01-01 → 2003-12-31
Train: 2001-01-01 → 2003-12-31  |  Val: 2004-01-01 → 2004-12-31
Train: 2001-01-01 → 2004-12-31  |  Val: 2005-01-01 → 2005-12-31
...
Train: 2001-01-01 → 2023-12-31  |  Val: 2024-01-01 → 2024-12-31
```

- Minimum training data required: 2 years (skip early folds if less data)
- Step size: 1 year (can tune to 6 months for more folds)
- Gap between train end and val start: **≥14 trading days** (purge matches `TARGET_HORIZON`; enforced in trading-day space, not calendar days)

### Models per Fold

For each fold, train 3 models:

**Model 1: LightGBM**
```python
lgbm_params = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "max_depth": -1,
    "min_child_samples": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "early_stopping_rounds": 50,
    "verbose": -1,
}
```

**Model 2: Random Forest**
```python
rf_params = {
    "n_estimators": 500,
    "max_depth": 15,
    "min_samples_leaf": 50,
    "max_features": 0.5,
    "n_jobs": -1,
    "random_state": 42,
}
```

**Model 3: XGBoost** (optional, add if time permits)
```python
xgb_params = {
    "objective": "reg:squarederror",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "early_stopping_rounds": 50,
}
```

### Sample Weights (recency bias)

```python
# Exponential decay — recent samples weighted higher
days_from_end = (train_end_date - X_train.index).days
weights = np.exp(-decay_rate * days_from_end)  # decay_rate = 0.0005 (tune)
```

### Ensemble

Simple average (can tune weights later):
```python
pred_val = (lgbm_pred + rf_pred) / 2
# or
pred_val = 0.6 * lgbm_pred + 0.4 * rf_pred
```

### Per-Fold Outputs

```
models/walk_forward/fold_2003/
  lgbm.pkl
  rf.pkl
  meta.json = {
    "train_start": "2001-01-01",
    "train_end":   "2002-12-31",
    "val_start":   "2003-01-01",
    "val_end":     "2003-12-31",
    "val_rmse":    0.082,
    "val_ic":      0.043,        # information coefficient = rank corr(pred, actual)
    "val_icir":    0.31,         # IC / std(IC) — signal consistency
    "n_train":     45000,
    "n_val":       12000,
  }
  feature_importance.csv
  shap_values_sample.parquet     # SHAP for 1000 random val rows
```

### Key Metric: Information Coefficient (IC)

```python
from scipy.stats import spearmanr

ic = spearmanr(y_pred, y_val).correlation
```

- IC > 0.05 = weak but usable signal
- IC > 0.10 = good signal
- IC > 0.15 = strong signal (rare in practice)
- ICIR (IC / rolling_std_IC) > 0.5 = consistent signal

---

## Stage 7 — Prediction (`src/predict.py`)

For any given date (live or backtest):
1. Load latest fold model (the most recently trained fold before that date)
2. Compute features for all stocks on that date
3. Generate prediction scores
4. Rank stocks by predicted max-High upside excess (14d)
5. Output: top N stocks with scores

```python
def predict_date(date, master_df, models_dir):
    # Find most recent fold trained before this date
    fold = get_latest_fold(date, models_dir)
    lgbm = load(fold / "lgbm.pkl")
    rf   = load(fold / "rf.pkl")

    # Get features for this date
    X = master_df[master_df.index == date].drop(columns=["target", "ticker", "sector"])

    pred_lgbm = lgbm.predict(X)
    pred_rf   = rf.predict(X)
    pred      = 0.6 * pred_lgbm + 0.4 * pred_rf

    result = master_df[master_df.index == date][["ticker", "sector"]].copy()
    result["score"] = pred
    result["rank"]  = result["score"].rank(ascending=False)
    return result.sort_values("rank")
```

---

## Stage 8 — Backtest (`src/backtest.py`)

### Logic

```
For each week (Friday rebalance):
  1. Get model predictions for that date
  2. Buy top-N ranked stocks (e.g., top 10)
  3. Exit via rank_atr (ATR stop + rank drop + max hold 21d)
     or fixed_hold baseline (14d, aligned with label horizon)
  4. Apply realistic costs: 0.1% brokerage each way + STT + slippage
  5. Track portfolio vs Nifty 50 benchmark
```

### Metrics to Track

- Total return, annualized return
- Sharpe ratio (annualized)
- Max drawdown, drawdown duration
- Win rate (% of trades profitable)
- Avg win / avg loss (payoff ratio)
- Information ratio vs Nifty
- Turnover % per month
- Cost drag (gross return - net return)

---

## Stage 9 — Analysis & Iteration (`notebooks/`)

### What to look at

1. **Feature importance across folds** — which features consistently rank high?
2. **IC over time** — is signal degrading, improving, stable?
3. **Sector/cap bias** — does model prefer certain sectors? Exploit or neutralize.
4. **Worst prediction periods** — crash years (2008, 2020), sideways markets — understand where model fails
5. **SHAP analysis** — for a top-ranked stock on any given day, what drove the score?

---

## Implementation Order

| Phase | Files | Est. Time |
|-------|-------|-----------|
| 1 | `config/settings.py` + `universe.csv` | 0.5 days |
| 2 | `src/download.py` | 1 day (+ data download time ~2–4 hrs) |
| 3 | `src/features.py` | 2 days |
| 4 | `src/targets.py` | 0.5 days |
| 5 | `src/utils.py` (master build) | 1 day |
| 6 | `src/train.py` (walk-forward) | 2 days |
| 7 | `src/predict.py` | 0.5 days |
| 8 | `src/backtest.py` | 1 day |
| 9 | Notebooks + analysis | ongoing |

**Total**: ~8–9 days of focused work

---

## Key Rules / Non-Negotiables

1. **No lookahead leakage** — features at time `t` can only use data up to `t`. Targets use `t+1` to `t+14` (Highs / Nifty).
2. **No shuffle in train/val split** — always time-ordered.
3. **≥14 trading-day purge** between train end and val start (matches `TARGET_HORIZON`).
4. **PIT universe** — per date, only stocks in their eligible tier are included.
5. **Percentage, not absolute** — all price-derived features normalized.
6. **Target is max-High upside excess vs Nifty**, not raw absolute return.
7. **Save all fold models** — never retrain from scratch, accumulate.

---

## Libraries

```
yfinance          # data download
pandas-ta         # technical indicators
pandas, numpy     # data manipulation
lightgbm          # primary model
scikit-learn      # RF, metrics, preprocessing
xgboost           # optional 3rd model
shap              # feature importance
scipy             # IC calculation
joblib            # model serialization
pyarrow           # parquet I/O
matplotlib, seaborn  # visualization
jupyter           # notebooks
```

Install:
```bash
pip install yfinance pandas-ta lightgbm xgboost shap pyarrow scikit-learn scipy matplotlib seaborn jupyter
```
