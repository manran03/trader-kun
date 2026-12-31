"""All constants, paths, and hyperparameters for the NSE ML pipeline."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]  # trading_ml/
DATA_DIR = ROOT / "data"
RAW_STOCKS_DIR = DATA_DIR / "raw" / "stocks"
RAW_INDEXES_DIR = DATA_DIR / "raw" / "indexes"
FEATURES_DIR = DATA_DIR / "features"
UNIVERSE_CSV = DATA_DIR / "universe.csv"
MASTER_PARQUET = DATA_DIR / "master.parquet"
MODELS_DIR = ROOT / "models" / "walk_forward"
OUTPUTS_DIR = ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
FEATURE_IMPORTANCE_DIR = OUTPUTS_DIR / "feature_importance"
BACKTEST_DIR = OUTPUTS_DIR / "backtest"

# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------
DOWNLOAD_START = "2000-01-01"
MIN_TRADING_DAYS = 500
MAX_MISSING_YEAR_FRAC = 0.10
PRICE_JUMP_FLAG = 0.80  # flag single-day moves > 80%

INDEXES: dict[str, str] = {
    "^NSEI": "Nifty 50",
    "^BSESN": "Sensex",
    "^NSEBANK": "Bank Nifty",
    "^CNXIT": "Nifty IT",
    "^NSMIDCP": "Nifty Midcap",
    "^INDIAVIX": "India VIX",
}

# Short prefixes used for feature column names
INDEX_PREFIXES: dict[str, str] = {
    "^NSEI": "nifty50",
    "^BSESN": "sensex",
    "^NSEBANK": "banknifty",
    "^CNXIT": "niftyit",
    "^NSMIDCP": "niftymid",
    "^INDIAVIX": "vix",
}

NIFTY_TICKER = "^NSEI"

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
RETURN_LOOKBACKS = [1, 2, 3, 5, 10, 15, 21, 42, 63]
HIGH_LOW_LOOKBACKS = [5, 10, 21, 42]
MA_LOOKBACKS = [10, 20, 50, 200]
EMA_PERIODS = [9, 21, 50, 200]
HVOL_LOOKBACKS = [10, 21, 42, 63]
ROC_LOOKBACKS = [5, 10, 21]
VOLUME_AVG_LOOKBACKS = [5, 10, 20]

INDEX_FEATURE_COLS = [
    "return_1d",
    "return_5d",
    "return_21d",
    "ema_9_21_cross",
    "ema_21_50_cross",
    "adx",
    "rsi_14",
    "bb_pct",
    "bb_width",
    "hvol_21d",
    "atr_14",
    "dist_52w_high",
    "dist_52w_low",
]

CROSS_SECTIONAL_RANK_COLS = ["return_5d", "return_21d", "rsi_14", "adx", "hvol_21d"]

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# Signal after close[t]; enter open[t+1]; exit close[t+TARGET_HORIZON], counted
# in market sessions (not per-stock rows). `target` is the same-date percentile
# rank of that return, so no benchmark is needed in the label.
TARGET_HORIZON = 14
# Bump whenever label meaning changes: old panels/models are then rejected.
LABEL_VERSION = "open_to_close_rank_v2"
# Fewer stocks than this on a date cannot be ranked meaningfully.
MIN_CROSS_SECTION = 30
# A master build fails if fewer than this share of universe tickers is present.
MIN_UNIVERSE_COVERAGE = 0.80
# predict fails if more than this share of features is entirely missing that day.
MAX_EMPTY_FEATURE_FRAC = 0.20
# `predict` without --date fails if the newest data is older than this.
MAX_DATA_AGE_DAYS = 7

# ---------------------------------------------------------------------------
# Walk-forward training
# ---------------------------------------------------------------------------
TRAIN_MIN_YEARS = 2
WF_START_YEAR = 2003
WF_END_YEAR = 2025  # last val year inclusive if data exists
SAMPLE_DECAY_RATE = 0.0005

# ---------------------------------------------------------------------------
# Holdout evaluation (no leakage)
# Knowledge cutoff: model may only use labels fully known by this date.
# A row on date t has a TARGET_HORIZON-trading-day label ready on label_ready_date;
# training keeps only rows with label_ready_date <= HOLDOUT_AS_OF.
# Test predictions use features from HOLDOUT_TEST_START..HOLDOUT_TEST_END
# but NEVER for fitting / early-stopping.
# ---------------------------------------------------------------------------
HOLDOUT_AS_OF = "2026-01-29"
HOLDOUT_TEST_START = "2026-01-30"
HOLDOUT_TEST_END = "2026-07-29"
# Internal validation slice (inside train era only) for LGBM early stopping
INTERNAL_VAL_CALENDAR_DAYS = 126  # ~4 months
# One-shot final holdout. Evaluation, backtests and training that touch outcomes
# on/after this date fail unless explicitly allowed.
RESERVED_HOLDOUT_START = "2026-07-30"

# Continuous / live retrain: expand window ending at as_of, save fold_YYYYMMDD
RETRAIN_FOLDER_PREFIX = "asof_"

LGBM_PARAMS: dict = {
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
    "verbose": -1,
    "n_jobs": -1,
}
LGBM_EARLY_STOPPING = 50

RF_PARAMS: dict = {
    "n_estimators": 500,
    "max_depth": 15,
    "min_samples_leaf": 50,
    "max_features": 0.5,
    "n_jobs": -1,
    "random_state": 42,
}

ENSEMBLE_WEIGHTS = {"lgbm": 0.6, "rf": 0.4}

# Columns never used as features
NON_FEATURE_COLS = {
    "ticker",
    "sector",
    "tier",
    "target",
    "target_binary",
    "target_max_gain",
    "target_5d",
    "target_10d",
    "fwd_return_14d",
    "fwd_excess_14d",
    "label_ready_date",
    "fwd_return_21d",  # legacy column name if old master still present
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
}

# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
TOP_N = 10
# "rank_atr"   = weekly rank exit + ATR stop (max hold optional)
# "fixed_hold" = exit at the close of session HOLD_SESSIONS (matches the label)
EXIT_MODE = "rank_atr"
HOLD_SESSIONS = TARGET_HORIZON  # fixed_hold only; entry session counts as 1
MAX_HOLD_SESSIONS = 0  # rank_atr only; 0 = no forced time exit
EXIT_RANK = 20  # rank_atr sells when rank > EXIT_RANK (entry is rank <= TOP_N)
ATR_STOP_MULT = 2.0  # stop = entry - mult * ATR; 0 disables
ATR_COL = "atr_14"  # normalized ATR (ATR/Close) from feature store
REBALANCE_FREQ = "W-FRI"  # "W-FRI" (weekly) or "M" (monthly)
# Held stock without a bar is marked at its last close for this many sessions.
MAX_STALE_SESSIONS = 20
# After that: "error" (default) or "write_off" (exit at zero).
STALE_POLICY = "error"
SLIPPAGE_BPS = 10  # each way, applied to the fill price
INITIAL_CAPITAL = 20000

# Broker tariff: Zerodha (Kite), equity delivery, from zerodha.com/charges as
# read on 2026-12-01. Recheck against a contract note. dp_fee is rupees per
# stock sold per day, GST included.
BROKER = {"name": "zerodha", "brokerage_bps": 0.0, "dp_fee": 15.34}
COST_SCHEDULE_CSV = ROOT / "config" / "cost_schedule.csv"
# "current" = latest rates on every date (a "would this work now?" scenario).
# "dated"   = rates in force on each trade date; fails before the first row.
COST_MODE = "current"


def feature_allowlist() -> list[str]:
    """Every column a model may use. Anything else can never enter training."""
    cols = [f"return_{n}d" for n in RETURN_LOOKBACKS]
    cols += [f"{s}_{n}d" for n in HIGH_LOW_LOOKBACKS for s in ("high", "low")]
    cols += [f"price_vs_ma{n}" for n in MA_LOOKBACKS]
    cols += ["gap", "intraday_range", "volume_change_1d", "volume_change_5d"]
    cols += [f"volume_vs_avg{n}d" for n in VOLUME_AVG_LOOKBACKS]
    cols += ["volume_trend"]
    cols += [f"ema_{n}" for n in EMA_PERIODS]
    cols += """ema_9_21_cross ema_21_50_cross ema_50_200_cross adx di_plus di_minus
        di_diff macd macd_signal macd_hist macd_cross atr_14 atr_5 bb_upper bb_lower
        bb_pct bb_width""".split()
    cols += [f"hvol_{n}d" for n in HVOL_LOOKBACKS]
    cols += "kc_upper kc_lower rsi_14 rsi_7 stoch_k stoch_d willr cci_20".split()
    cols += [f"roc_{n}" for n in ROC_LOOKBACKS]
    cols += """mom_10 mom_21 obv_zscore mfi_14 ad_zscore price_vs_vwap dist_52w_high
        dist_52w_low dist_20d_high dist_20d_low price_accel streak day_of_week
        day_of_month week_of_year month quarter is_month_end is_quarter_end is_jan
        is_dec days_to_expiry alpha_5d alpha_21d beta_60d""".split()
    cols += [f"{p}_{c}" for p in INDEX_PREFIXES.values() for c in INDEX_FEATURE_COLS]
    cols += "vix_level vix_change_1d vix_change_5d vix_percentile_252d".split()
    cols += [f"{c}_rank" for c in CROSS_SECTIONAL_RANK_COLS] + ["sector_rel_21d"]
    return cols


class Settings:
    """Namespace mirror so callers can do `from config.settings import settings`."""

    ROOT = ROOT
    DATA_DIR = DATA_DIR
    RAW_STOCKS_DIR = RAW_STOCKS_DIR
    RAW_INDEXES_DIR = RAW_INDEXES_DIR
    FEATURES_DIR = FEATURES_DIR
    UNIVERSE_CSV = UNIVERSE_CSV
    MASTER_PARQUET = MASTER_PARQUET
    MODELS_DIR = MODELS_DIR
    OUTPUTS_DIR = OUTPUTS_DIR
    PREDICTIONS_DIR = PREDICTIONS_DIR
    FEATURE_IMPORTANCE_DIR = FEATURE_IMPORTANCE_DIR
    BACKTEST_DIR = BACKTEST_DIR
    DOWNLOAD_START = DOWNLOAD_START
    MIN_TRADING_DAYS = MIN_TRADING_DAYS
    MAX_MISSING_YEAR_FRAC = MAX_MISSING_YEAR_FRAC
    PRICE_JUMP_FLAG = PRICE_JUMP_FLAG
    INDEXES = INDEXES
    INDEX_PREFIXES = INDEX_PREFIXES
    NIFTY_TICKER = NIFTY_TICKER
    RETURN_LOOKBACKS = RETURN_LOOKBACKS
    HIGH_LOW_LOOKBACKS = HIGH_LOW_LOOKBACKS
    MA_LOOKBACKS = MA_LOOKBACKS
    EMA_PERIODS = EMA_PERIODS
    HVOL_LOOKBACKS = HVOL_LOOKBACKS
    ROC_LOOKBACKS = ROC_LOOKBACKS
    VOLUME_AVG_LOOKBACKS = VOLUME_AVG_LOOKBACKS
    INDEX_FEATURE_COLS = INDEX_FEATURE_COLS
    CROSS_SECTIONAL_RANK_COLS = CROSS_SECTIONAL_RANK_COLS
    TARGET_HORIZON = TARGET_HORIZON
    TRAIN_MIN_YEARS = TRAIN_MIN_YEARS
    WF_START_YEAR = WF_START_YEAR
    WF_END_YEAR = WF_END_YEAR
    SAMPLE_DECAY_RATE = SAMPLE_DECAY_RATE
    HOLDOUT_AS_OF = HOLDOUT_AS_OF
    HOLDOUT_TEST_START = HOLDOUT_TEST_START
    HOLDOUT_TEST_END = HOLDOUT_TEST_END
    INTERNAL_VAL_CALENDAR_DAYS = INTERNAL_VAL_CALENDAR_DAYS
    RETRAIN_FOLDER_PREFIX = RETRAIN_FOLDER_PREFIX
    LGBM_PARAMS = LGBM_PARAMS
    LGBM_EARLY_STOPPING = LGBM_EARLY_STOPPING
    RF_PARAMS = RF_PARAMS
    ENSEMBLE_WEIGHTS = ENSEMBLE_WEIGHTS
    NON_FEATURE_COLS = NON_FEATURE_COLS
    TOP_N = TOP_N
    EXIT_MODE = EXIT_MODE
    ATR_STOP_MULT = ATR_STOP_MULT
    ATR_COL = ATR_COL
    REBALANCE_FREQ = REBALANCE_FREQ
    SLIPPAGE_BPS = SLIPPAGE_BPS
    INITIAL_CAPITAL = INITIAL_CAPITAL
    CALENDAR_PARQUET = DATA_DIR / "calendar.parquet"
    LABEL_VERSION = LABEL_VERSION
    MIN_CROSS_SECTION = MIN_CROSS_SECTION
    MIN_UNIVERSE_COVERAGE = MIN_UNIVERSE_COVERAGE
    MAX_EMPTY_FEATURE_FRAC = MAX_EMPTY_FEATURE_FRAC
    MAX_DATA_AGE_DAYS = MAX_DATA_AGE_DAYS
    RESERVED_HOLDOUT_START = RESERVED_HOLDOUT_START
    HOLD_SESSIONS = HOLD_SESSIONS
    MAX_HOLD_SESSIONS = MAX_HOLD_SESSIONS
    EXIT_RANK = EXIT_RANK
    MAX_STALE_SESSIONS = MAX_STALE_SESSIONS
    STALE_POLICY = STALE_POLICY
    BROKER = BROKER
    COST_SCHEDULE_CSV = COST_SCHEDULE_CSV
    COST_MODE = COST_MODE

    def use_root(self, root: Path) -> None:
        """Redirect every generated file to `root` (tests and smoke runs)."""
        root = Path(root)
        for name, value in vars(Settings).items():
            if isinstance(value, Path) and value.is_relative_to(ROOT) and name not in {
                "ROOT",
                "COST_SCHEDULE_CSV",
            }:
                setattr(self, name, root / value.relative_to(ROOT))

    def ensure_dirs(self) -> None:
        for d in (
            self.RAW_STOCKS_DIR,
            self.RAW_INDEXES_DIR,
            self.FEATURES_DIR,
            self.MODELS_DIR,
            self.PREDICTIONS_DIR,
            self.FEATURE_IMPORTANCE_DIR,
            self.BACKTEST_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
