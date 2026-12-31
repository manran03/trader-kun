"""Walk-forward + leakage-safe as-of / holdout training."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from config.settings import settings
from src.utils import (
    check_reserved,
    ensemble_predict,
    feature_columns,
    feature_matrix,
    save_json,
)

logger = logging.getLogger(__name__)


def load_master(path: Path | None = None) -> pd.DataFrame:
    path = path or settings.MASTER_PARQUET
    if not path.exists():
        raise FileNotFoundError(f"Master panel missing: {path}. Run master stage first.")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    versions = set(df["label_version"].unique()) if "label_version" in df.columns else {"none"}
    if versions != {settings.LABEL_VERSION}:
        raise ValueError(
            f"{path.name} has label version {versions}, expected {settings.LABEL_VERSION!r}. "
            "Rebuild it: download, features, targets, master."
        )
    return df


def known_by(master: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Labelled rows whose whole label window had finished by the close of `date`."""
    return master[master["target"].notna() & (master["label_ready_date"] <= date)]


def split_internal(
    rows: pd.DataFrame, val_days: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split already-known rows into train and early-stopping validation.

    Train labels must be complete before validation starts (the purge), in
    market sessions because label_ready_date is. Falls back to the last 10%
    of dates if the normal window is too small; fails if that is too.
    """
    if rows.empty:
        raise ValueError("no rows with known labels")
    dates = np.sort(rows["date"].unique())
    val_days = val_days or settings.INTERNAL_VAL_CALENDAR_DAYS
    starts = [
        rows["date"].max() - pd.Timedelta(days=val_days),
        pd.Timestamp(dates[int(len(dates) * 0.9)]),
    ]
    for val_start in starts:
        train = rows[rows["label_ready_date"] < val_start]
        val = rows[rows["date"] >= val_start]
        if len(train) >= 1000 and len(val) >= 100:
            return train, val
    raise ValueError(f"not enough labelled rows to train: {len(rows)}")


def make_folds(
    start_year: int | None = None,
    end_year: int | None = None,
) -> list[dict]:
    """
    Expanding-window yearly folds. train_fold uses only labels completed before
    val_start, so the purge needs no separate gap here.
    """
    start_year = start_year or settings.WF_START_YEAR
    end_year = end_year or settings.WF_END_YEAR
    folds = []
    for val_year in range(start_year, end_year + 1):
        train_end = pd.Timestamp(f"{val_year - 1}-12-31")
        val_start = pd.Timestamp(f"{val_year}-01-01")
        val_end = pd.Timestamp(f"{val_year}-12-31")
        train_start = pd.Timestamp("2001-01-01")
        min_train_end = train_start + pd.DateOffset(years=settings.TRAIN_MIN_YEARS)
        if train_end < min_train_end:
            continue
        folds.append(
            {
                "name": f"fold_{val_year}",
                "train_start": train_start,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
                "val_year": val_year,
            }
        )
    return folds


def _sample_weights(dates: pd.Series, train_end: pd.Timestamp) -> np.ndarray:
    days_from_end = (train_end - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy()
    return np.exp(-settings.SAMPLE_DECAY_RATE * days_from_end)


def _ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 10:
        return float("nan")
    corr, _ = spearmanr(y_true[mask], y_pred[mask])
    return float(corr) if corr is not None else float("nan")


def daily_ic(dates: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> pd.Series:
    """Rank IC per date, so differences between dates cannot inflate it."""
    tmp = pd.DataFrame({"date": pd.to_datetime(dates).values, "y": y_true, "p": y_pred})
    out = {}
    for date, g in tmp.dropna().groupby("date"):
        if len(g) >= settings.MIN_CROSS_SECTION and g["y"].nunique() > 1 and g["p"].nunique() > 1:
            out[date] = _ic(g["y"].to_numpy(), g["p"].to_numpy())
    return pd.Series(out, dtype=float)


def _ic_summary(ics: pd.Series) -> tuple[float, float]:
    """
    Mean daily IC and its ICIR. Labels overlap for TARGET_HORIZON sessions, so
    daily ICs are not independent: do not turn ICIR into a t-stat.
    """
    if len(ics) < 5:
        return float("nan"), float("nan")
    sd = ics.std(ddof=1)
    return float(ics.mean()), float(ics.mean() / sd) if sd > 1e-12 else float("nan")


def _fit_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feat_cols: list[str],
    weights: np.ndarray,
) -> tuple[lgb.LGBMRegressor, RandomForestRegressor, dict[str, float]]:
    """Fit both models. `val` only controls LightGBM early stopping."""
    X_train, X_val = feature_matrix(train, feat_cols), feature_matrix(val, feat_cols)
    y_train, y_val = train["target"].to_numpy(), val["target"].to_numpy()

    lgbm = lgb.LGBMRegressor(**settings.LGBM_PARAMS)
    fit_kwargs = {
        "sample_weight": weights,
        "callbacks": [
            lgb.early_stopping(settings.LGBM_EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    }
    try:
        lgbm.fit(X_train, y_train, eval_X=X_val, eval_y=y_val, **fit_kwargs)
    except TypeError:  # older LightGBM
        lgbm.fit(X_train, y_train, eval_set=[(X_val, y_val)], **fit_kwargs)

    # LightGBM handles NaN itself; the forest gets training-only medians.
    medians = X_train.median().fillna(0.0)
    rf = RandomForestRegressor(**settings.RF_PARAMS)
    rf.fit(X_train.fillna(medians), y_train, sample_weight=weights)
    return lgbm, rf, {c: float(v) for c, v in medians.items()}


def predict_models(
    rows: pd.DataFrame,
    lgbm: lgb.LGBMRegressor,
    rf: RandomForestRegressor,
    feat_cols: list[str],
    medians: dict[str, float],
) -> np.ndarray:
    X = feature_matrix(rows, feat_cols)
    pred = ensemble_predict(lgbm.predict(X), rf.predict(X.fillna(medians)))
    if not np.isfinite(pred).all():
        raise ValueError("model produced non-finite predictions")
    return pred


def _save_fold(
    fold_dir: Path,
    lgbm: lgb.LGBMRegressor,
    rf: RandomForestRegressor,
    feat_cols: list[str],
    medians: dict[str, float],
    meta: dict,
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm, fold_dir / "lgbm.pkl")
    joblib.dump(rf, fold_dir / "rf.pkl")
    # Saved with the model, so retraining cannot change what an older model expects
    save_json({"features": feat_cols, "medians": medians}, fold_dir / "features.json")
    imp = pd.DataFrame(
        {
            "feature": feat_cols,
            "lgbm_importance": lgbm.feature_importances_,
            "rf_importance": rf.feature_importances_,
        }
    ).sort_values("lgbm_importance", ascending=False)
    imp.to_csv(fold_dir / "feature_importance.csv", index=False)
    settings.FEATURE_IMPORTANCE_DIR.mkdir(parents=True, exist_ok=True)
    imp.to_csv(settings.FEATURE_IMPORTANCE_DIR / f"{fold_dir.name}_importance.csv", index=False)
    save_json(meta, fold_dir / "meta.json")


def _evaluate(rows: pd.DataFrame, pred: np.ndarray) -> dict:
    ic, icir = _ic_summary(daily_ic(rows["date"], rows["target"].to_numpy(), pred))
    rmse = float(np.sqrt(mean_squared_error(rows["target"], pred)))
    return {"val_rmse": rmse, "val_ic": ic, "val_icir": icir}


def train_fold(master: pd.DataFrame, fold: dict, feat_cols: list[str]) -> dict:
    """Train before the validation year, which is used only for scoring."""
    known = known_by(master, fold["val_start"] - pd.Timedelta(days=1))
    known = known[known["date"] >= fold["train_start"]]
    test = master[
        master["date"].between(fold["val_start"], fold["val_end"])
        & master["target"].notna()
        & (master["label_ready_date"] < pd.Timestamp(settings.RESERVED_HOLDOUT_START))
    ]
    if len(test) < 100:
        logger.warning("skip %s: only %d test rows", fold["name"], len(test))
        return {"skipped": True, **fold}
    try:
        train, stop = split_internal(known)
    except ValueError as exc:
        logger.warning("skip %s: %s", fold["name"], exc)
        return {"skipped": True, **fold}

    weights = _sample_weights(train["date"], train["date"].max())
    lgbm, rf, medians = _fit_models(train, stop, feat_cols, weights)
    pred = predict_models(test, lgbm, rf, feat_cols, medians)

    meta = {
        "train_start": str(train["date"].min().date()),
        "train_end": str(train["date"].max().date()),
        "knowledge_cutoff": str(known["label_ready_date"].max().date()),
        "val_start": str(fold["val_start"].date()),
        "val_end": str(fold["val_end"].date()),
        **_evaluate(test, pred),
        "n_train": int(len(train)),
        "n_early_stop": int(len(stop)),
        "n_val": int(len(test)),
        "n_features": len(feat_cols),
        "ensemble_weights": settings.ENSEMBLE_WEIGHTS,
        "target_horizon": settings.TARGET_HORIZON,
        "label_version": settings.LABEL_VERSION,
        "mode": "walk_forward",
    }
    _save_fold(settings.MODELS_DIR / fold["name"], lgbm, rf, feat_cols, medians, meta)
    logger.info("%s IC=%.4f ICIR=%.3f", fold["name"], meta["val_ic"], meta["val_icir"])
    return {"skipped": False, "meta": meta, **fold}


def run_walk_forward(master: pd.DataFrame | None = None) -> list[dict]:
    settings.ensure_dirs()
    master = master if master is not None else load_master()
    feat_cols = feature_columns(master)

    results = []
    for fold in make_folds():
        if master["date"].max() < fold["val_start"]:
            break
        results.append(train_fold(master, fold, feat_cols))
    if all(res["skipped"] for res in results):
        raise RuntimeError("no walk-forward fold could be trained")

    summary = [
        {
            "fold": r.get("name"),
            "ic": r.get("meta", {}).get("val_ic"),
            "icir": r.get("meta", {}).get("val_icir"),
            "rmse": r.get("meta", {}).get("val_rmse"),
            "skipped": r.get("skipped", False),
        }
        for r in results
    ]
    save_json({"folds": summary}, settings.MODELS_DIR / "walk_forward_summary.json")
    return results


def train_as_of(
    as_of: str | pd.Timestamp,
    master: pd.DataFrame | None = None,
    fold_name: str | None = None,
    internal_val_days: int | None = None,
    allow_reserved: bool = False,
) -> dict:
    """
    Train a single production model using only labels fully known by `as_of`.

    Leakage rules enforced:
    1. Keep rows where label_ready_date <= as_of.
    2. Early-stopping rows come from inside the known era only.
    3. Training labels are complete before the early-stopping rows begin.

    The reported val_ic is on the early-stopping rows, so it is optimistic.
    """
    settings.ensure_dirs()
    as_of = pd.Timestamp(as_of)
    check_reserved(as_of, "training", allow_reserved)
    master = master if master is not None else load_master()
    feat_cols = feature_columns(master)
    known = known_by(master, as_of)
    train, val = split_internal(known, internal_val_days)

    weights = _sample_weights(train["date"], train["date"].max())
    lgbm, rf, medians = _fit_models(train, val, feat_cols, weights)
    pred = predict_models(val, lgbm, rf, feat_cols, medians)

    fold_name = fold_name or f"{settings.RETRAIN_FOLDER_PREFIX}{as_of.strftime('%Y%m%d')}"
    fold_dir = settings.MODELS_DIR / fold_name
    meta = {
        "as_of": str(as_of.date()),
        "train_start": str(train["date"].min().date()),
        "feature_train_end": str(train["date"].max().date()),
        "val_start": str(val["date"].min().date()),
        "val_end": str(val["date"].max().date()),
        "label_ready_max": str(known["label_ready_date"].max().date()),
        "knowledge_cutoff": str(as_of.date()),
        "label_version": settings.LABEL_VERSION,
        "target_horizon": settings.TARGET_HORIZON,
        **_evaluate(val, pred),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_eligible": int(len(known)),
        "n_features": len(feat_cols),
        "ensemble_weights": settings.ENSEMBLE_WEIGHTS,
        "mode": "as_of",
    }

    _save_fold(fold_dir, lgbm, rf, feat_cols, medians, meta)
    logger.info(
        "trained %s as_of=%s IC=%.4f ICIR=%.3f n_train=%d n_val=%d label_ready_max=%s",
        fold_name,
        as_of.date(),
        meta["val_ic"],
        meta["val_icir"],
        len(train),
        len(val),
        meta["label_ready_max"],
    )
    return {"skipped": False, "fold_dir": str(fold_dir), "meta": meta, "name": fold_name}


def evaluate_holdout_ic(
    master: pd.DataFrame,
    preds: pd.DataFrame,
    test_start: str | pd.Timestamp,
    test_end: str | pd.Timestamp,
    allow_reserved: bool = False,
) -> dict:
    """
    Daily IC of the model and of the mandatory volatility-only baseline, on the
    same rows. Labels that need reserved-holdout prices are left out.
    """
    test_start, test_end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    check_reserved(test_end, "evaluation", allow_reserved)
    m = master[master["date"].between(test_start, test_end) & master["target"].notna()]
    if not allow_reserved:
        m = m[m["label_ready_date"] < pd.Timestamp(settings.RESERVED_HOLDOUT_START)]
    cols = ["date", "ticker", "target_return", "target_vol_adj", "hvol_21d"]
    merged = preds[["date", "ticker", "score"]].merge(
        m[cols], on=["date", "ticker"], how="inner", validate="one_to_one"
    )
    merged = merged.dropna(subset=["target_return", "score", "hvol_21d"])
    if merged.empty:
        raise ValueError("no labelled predictions to evaluate in the test window")

    def score(pred: str, label: str = "target_return") -> tuple[float, float]:
        ics = daily_ic(merged["date"], merged[label].to_numpy(), merged[pred].to_numpy())
        return _ic_summary(ics)

    ic, icir = score("score")
    vol_ic, vol_icir = score("hvol_21d")
    return {
        "test_ic": ic,
        "test_icir": icir,
        "vol_baseline_ic": vol_ic,
        "vol_baseline_icir": vol_icir,
        "model_ic_vs_vol_adj_return": score("score", "target_vol_adj")[0],
        "n": int(len(merged)),
        "n_dates": int(merged["date"].nunique()),
        "median_stocks_per_day": float(merged.groupby("date").size().median()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
    }


def run_holdout(
    as_of: str | None = None,
    test_start: str | None = None,
    test_end: str | None = None,
    run_bt: bool = True,
    allow_reserved: bool = False,
) -> dict:
    """
    Train through knowledge cutoff `as_of`, then score/backtest the next window.
    Holdout test data is never used for fitting or early stopping.
    """
    from src.backtest import run_backtest
    from src.predict import predict_range

    as_of = as_of or settings.HOLDOUT_AS_OF
    test_start = test_start or settings.HOLDOUT_TEST_START
    test_end = test_end or settings.HOLDOUT_TEST_END

    if pd.Timestamp(as_of) >= pd.Timestamp(test_start):
        raise ValueError("as_of must be before test_start")
    check_reserved(test_end, "holdout", allow_reserved)

    master = load_master()
    train_result = train_as_of(
        as_of,
        master=master,
        fold_name=f"holdout_{pd.Timestamp(as_of).strftime('%Y%m%d')}",
        allow_reserved=allow_reserved,
    )

    preds = predict_range(
        test_start,
        test_end,
        master_df=master,
        save=True,
        fold_dir=Path(train_result["fold_dir"]),
    )
    ic_metrics = evaluate_holdout_ic(master, preds, test_start, test_end, allow_reserved)
    save_json(
        {"train": train_result["meta"], "test_ic": ic_metrics},
        settings.MODELS_DIR / "holdout_summary.json",
    )
    logger.info("holdout test IC=%.4f ICIR=%.3f n=%d", ic_metrics["test_ic"], ic_metrics.get("test_icir", float("nan")), ic_metrics["n"])

    bt_metrics = None
    if run_bt:
        bt = run_backtest(
            start=test_start,
            end=test_end,
            fold_dir=Path(train_result["fold_dir"]),
            master=master,
            allow_reserved=allow_reserved,
        )
        bt_metrics = bt["metrics"]

    return {
        "train": train_result,
        "test_ic": ic_metrics,
        "backtest": bt_metrics,
        "n_preds": int(len(preds)),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_holdout()
