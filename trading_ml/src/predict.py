"""Daily ranking predictions from the latest eligible walk-forward fold."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from config.settings import settings
from src.train import load_master, predict_models
from src.utils import feature_matrix, get_latest_fold, load_json

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_fold(fold: Path, mtime: float):  # mtime reloads a retrained fold
    meta = load_json(fold / "meta.json")
    if meta.get("label_version") != settings.LABEL_VERSION:
        raise ValueError(f"{fold.name} was trained on a different label version; retrain it")
    spec = load_json(fold / "features.json")
    return joblib.load(fold / "lgbm.pkl"), joblib.load(fold / "rf.pkl"), spec, meta


def predict_date(
    date: pd.Timestamp | str,
    master_df: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    fold_dir: Path | None = None,
) -> pd.DataFrame:
    """Rank every eligible stock on exactly `date`. Never substitutes another date."""
    date = pd.Timestamp(date)
    master_df = master_df if master_df is not None else load_master()
    fold = Path(fold_dir) if fold_dir is not None else get_latest_fold(date, models_dir)
    if fold is None:
        raise RuntimeError(f"No current-label model with a cutoff before {date.date()}")
    lgbm, rf, spec, meta = _load_fold(fold, (fold / "meta.json").stat().st_mtime)
    if pd.Timestamp(meta["knowledge_cutoff"]) >= date:
        raise ValueError(
            f"{fold.name} used data up to {meta['knowledge_cutoff']}; it cannot score {date.date()}"
        )

    day = master_df[master_df["date"] == date]
    if day.empty:
        last = master_df["date"].max().date()
        raise ValueError(f"No data for {date.date()} (not a session? data ends {last})")
    if len(day) < settings.MIN_CROSS_SECTION:
        raise ValueError(
            f"only {len(day)} eligible stocks on {date.date()}; "
            f"need at least {settings.MIN_CROSS_SECTION}"
        )
    empty = feature_matrix(day, spec["features"]).isna().all()
    if empty.mean() > settings.MAX_EMPTY_FEATURE_FRAC:
        raise ValueError(
            f"{empty.sum()} features have no data on {date.date()}, "
            f"e.g. {list(empty[empty].index[:5])}"
        )
    if empty.any():
        logger.warning("no data on %s for features: %s", date.date(), list(empty[empty].index))

    pred = predict_models(day, lgbm, rf, spec["features"], spec["medians"])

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
        frames.append(predict_date(d, master_df=master_df, fold_dir=fold_dir))
    if not frames:
        raise ValueError(f"no sessions between {start_ts.date()} and {end_ts.date()}")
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
