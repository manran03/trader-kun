"""Daily ranking predictions from the latest eligible walk-forward fold."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from config.settings import settings
from src.train import load_master
from src.utils import ensemble_predict, get_latest_fold, load_json

logger = logging.getLogger(__name__)


def _feature_list() -> list[str]:
    path = settings.MODELS_DIR / "feature_list.json"
    if path.exists():
        return load_json(path)["features"]
    raise FileNotFoundError("feature_list.json missing — train first")


def predict_date(
    date: pd.Timestamp | str,
    master_df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    fold_dir: Path | None = None,
) -> pd.DataFrame:
    date = pd.Timestamp(date)
    master_df = master_df if master_df is not None else load_master()
    fold = Path(fold_dir) if fold_dir is not None else get_latest_fold(date, models_dir)
    if fold is None:
        raise RuntimeError(f"No trained fold available before {date.date()}")

    lgbm = joblib.load(fold / "lgbm.pkl")
    rf = joblib.load(fold / "rf.pkl")
    feat_cols = _feature_list()

    day = master_df[master_df["date"] == date].copy()
    if day.empty:
        # nearest available trading day ≤ date
        available = master_df.loc[master_df["date"] <= date, "date"]
        if available.empty:
            raise ValueError(f"No master rows on/before {date.date()}")
        date = available.max()
        day = master_df[master_df["date"] == date].copy()

    X = day.reindex(columns=feat_cols)
    # fill residual NaNs with column median from the day panel
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    pred_lgbm = lgbm.predict(X)
    pred_rf = rf.predict(X)
    pred = ensemble_predict(pred_lgbm, pred_rf)

    result = day[["ticker", "sector"]].copy() if "sector" in day.columns else day[["ticker"]].copy()
    result["date"] = date
    result["score"] = pred
    result["rank"] = result["score"].rank(ascending=False, method="first").astype(int)
    result["fold"] = fold.name
    return result.sort_values("rank").reset_index(drop=True)


def predict_range(
    start: str,
    end: str,
    master_df: pd.DataFrame | None = None,
    save: bool = True,
    fold_dir: Path | None = None,
) -> pd.DataFrame:
    """Generate rankings for each unique date in [start, end] present in master."""
    master_df = master_df if master_df is not None else load_master()
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    dates = sorted(master_df.loc[(master_df["date"] >= start_ts) & (master_df["date"] <= end_ts), "date"].unique())
    frames = []
    for d in dates:
        try:
            frames.append(predict_date(d, master_df=master_df, fold_dir=fold_dir))
        except Exception as exc:  # noqa: BLE001
            logger.warning("predict skip %s: %s", d, exc)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if save:
        settings.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = settings.PREDICTIONS_DIR / f"preds_{start_ts.date()}_{end_ts.date()}.parquet"
        out.to_parquet(out_path, index=False)
        logger.info("wrote %s (%d rows)", out_path, len(out))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    m = load_master()
    last = m["date"].max()
    print(predict_date(last, master_df=m).head(20))
