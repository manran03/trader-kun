"""End-to-end smoke test on synthetic data in a temporary folder.

Never reads or writes the real data, models or outputs, and needs no network.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from config.settings import settings

N_STOCKS, N_DAYS = 40, 800


def fake_ohlcv(rng: np.random.Generator, idx: pd.DatetimeIndex, vol: float) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, len(idx))))
    open_ = close * np.exp(rng.normal(0, vol / 3, len(idx)))
    spread = 1 + np.abs(rng.normal(0, vol / 2, len(idx))) + 1e-4
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * spread,
            "Low": np.minimum(open_, close) / spread,
            "Close": close,
            "Volume": rng.integers(10_000, 1_000_000, len(idx)).astype(float),
        },
        index=idx,
    )


def write_fake_inputs(seed: int = 0) -> pd.DatetimeIndex:
    """Write a synthetic universe and raw prices under the current settings root."""
    from src.utils import raw_index_path, raw_stock_path, write_parquet

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=N_DAYS, name="date")
    tickers = [f"FAKE{i:02d}.NS" for i in range(N_STOCKS)]
    settings.ensure_dirs()
    pd.DataFrame(
        {
            "ticker": tickers,
            "tier": 1,
            "data_start_year": 2020,
            "sector": [f"S{i % 4}" for i in range(N_STOCKS)],
            "market_cap_bucket": "Large",
        }
    ).to_csv(settings.UNIVERSE_CSV, index=False)
    for t in tickers:
        write_parquet(fake_ohlcv(rng, idx, rng.uniform(0.01, 0.03)), raw_stock_path(t))
    for t in settings.INDEXES:
        write_parquet(fake_ohlcv(rng, idx, 0.01), raw_index_path(t))
    return idx


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    with tempfile.TemporaryDirectory(prefix="trader_smoke_") as tmp:
        settings.use_root(Path(tmp))
        settings.LGBM_PARAMS = {**settings.LGBM_PARAMS, "n_estimators": 20}
        settings.RF_PARAMS = {**settings.RF_PARAMS, "n_estimators": 10, "max_depth": 5}

        from src.backtest import run_backtest
        from src.features import build_all_features
        from src.predict import predict_date
        from src.targets import attach_targets_to_features
        from src.train import run_holdout
        from src.utils import build_master

        idx = write_fake_inputs()
        build_all_features()
        attach_targets_to_features()
        master = build_master()
        assert master["date"].max() == idx[-1], "recent unlabelled rows were lost"

        as_of, start, end = (str(idx[i].date()) for i in (-101, -100, -1))
        result = run_holdout(as_of=as_of, test_start=start, test_end=end)
        assert result["test_ic"]["median_stocks_per_day"] == N_STOCKS
        assert len(predict_date(idx[-1])) == N_STOCKS
        fold_dir = Path(result["train"]["fold_dir"])
        run_backtest(start=start, end=end, exit_mode="fixed_hold", fold_dir=fold_dir)
        print("test IC (random data, should be near 0):", round(result["test_ic"]["test_ic"], 3))
    print("SMOKE OK")


if __name__ == "__main__":
    main()
