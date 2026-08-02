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
# Primary label look-ahead (trading sessions): max High upside − Nifty return
TARGET_HORIZON = 14
BINARY_EXCESS_THRESHOLD = 0.03

# ---------------------------------------------------------------------------
# Walk-forward training
# ---------------------------------------------------------------------------
TRAIN_MIN_YEARS = 2
WF_START_YEAR = 2003
WF_END_YEAR = 2025  # last val year inclusive if data exists
PURGE_GAP_DAYS = 14  # must be >= TARGET_HORIZON (label look-ahead, trading days)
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
INTERNAL_VAL_CALENDAR_DAYS = 126  # ~6 months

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
# "rank_atr" = weekly top-N rebalance + ATR stop + max hold (default)
# "fixed_hold" = classic fixed HOLD_DAYS calendar exit (baseline A/B)
EXIT_MODE = "rank_atr"
HOLD_DAYS = 14  # used only when EXIT_MODE == "fixed_hold" (aligns with label horizon)
MAX_HOLD_DAYS = 21  # zombie force-exit for rank_atr
ATR_STOP_MULT = 2.0  # exit if close <= entry * (1 - ATR_STOP_MULT * atr_14)
ATR_COL = "atr_14"  # normalized ATR (ATR/Close) from feature store
REBALANCE_FREQ = "W-FRI"  # weekly on Friday
BROKERAGE_BPS = 10  # 0.1% each way
STT_BPS = 10  # approx sell-side STT
SLIPPAGE_BPS = 10  # 0.1%
INITIAL_CAPITAL = 20000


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
    BINARY_EXCESS_THRESHOLD = BINARY_EXCESS_THRESHOLD
    TRAIN_MIN_YEARS = TRAIN_MIN_YEARS
    WF_START_YEAR = WF_START_YEAR
    WF_END_YEAR = WF_END_YEAR
    PURGE_GAP_DAYS = PURGE_GAP_DAYS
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
    HOLD_DAYS = HOLD_DAYS
    MAX_HOLD_DAYS = MAX_HOLD_DAYS
    ATR_STOP_MULT = ATR_STOP_MULT
    ATR_COL = ATR_COL
    REBALANCE_FREQ = REBALANCE_FREQ
    BROKERAGE_BPS = BROKERAGE_BPS
    STT_BPS = STT_BPS
    SLIPPAGE_BPS = SLIPPAGE_BPS
    INITIAL_CAPITAL = INITIAL_CAPITAL

    @staticmethod
    def ensure_dirs() -> None:
        for d in (
            RAW_STOCKS_DIR,
            RAW_INDEXES_DIR,
            FEATURES_DIR,
            MODELS_DIR,
            PREDICTIONS_DIR,
            FEATURE_IMPORTANCE_DIR,
            BACKTEST_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
