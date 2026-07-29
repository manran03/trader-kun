"""Quick smoke test for features → targets → master → mini train."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

import pandas as pd
from config.settings import settings
from src.features import build_ticker_features, compute_base_features, load_all_index_features
from src.targets import compute_targets
from src.train import make_folds, train_fold
from src.utils import build_master, feature_columns, feature_path, raw_index_path, save_json

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ITC.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "LT.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
]


def main() -> None:
    settings.ensure_dirs()
    idx = load_all_index_features()
    print("indexes", list(idx.keys()))
    nifty = pd.read_parquet(raw_index_path("^NSEI"))
    nifty.index = pd.to_datetime(nifty.index)
    nifty_base = compute_base_features(nifty)

    for t in TICKERS:
        feats = build_ticker_features(t, index_frames=idx, nifty_base=nifty_base)
        out = compute_targets(feats, nifty["Close"])
        out.to_parquet(feature_path(t))
        print(t, out.shape)

    master = build_master()
    print("master", master.shape, "has target", "target" in master.columns)

    # Speed up RF for smoke
    settings.RF_PARAMS["n_estimators"] = 50
    settings.LGBM_PARAMS["n_estimators"] = 100
    feat_cols = feature_columns(master)
    save_json({"features": feat_cols}, settings.MODELS_DIR / "feature_list.json")
    folds = [f for f in make_folds(start_year=2022, end_year=2023) if master["date"].max() >= f["val_start"]]
    for fold in folds:
        train_fold(master, fold, feat_cols)

    from src.predict import predict_date

    last = master["date"].max()
    ranking = predict_date(last, master_df=master)
    print(ranking.head(10))
    print("SMOKE OK")


if __name__ == "__main__":
    main()
