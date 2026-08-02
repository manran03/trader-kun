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
from src.utils import ensemble_predict, feature_columns, sanitize_numeric, save_json

logger = logging.getLogger(__name__)


def load_master(path: Path | None = None) -> pd.DataFrame:
    path = path or settings.MASTER_PARQUET
    if not path.exists():
        raise FileNotFoundError(f"Master panel missing: {path}. Run master stage first.")
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_label_ready_date(master: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """
    For each row on date t, the forward target uses prices through horizon
    trading days later. label_ready_date is that future date — the first day
    the label is fully known (no peek beyond it).
    """
    horizon = horizon or settings.TARGET_HORIZON
    out = master.sort_values(["ticker", "date"]).copy()
    out["label_ready_date"] = out.groupby("ticker")["date"].shift(-horizon)
    return out


def purge_train_feat_end(
    trading_dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    val_start: pd.Timestamp,
    horizon: int | None = None,
) -> pd.Timestamp:
    """
    Last allowed train feature date so the forward label window ends strictly
    before val_start (horizon trading sessions, not calendar days).
    """
    horizon = horizon if horizon is not None else settings.TARGET_HORIZON
    dates = pd.DatetimeIndex(pd.to_datetime(trading_dates)).unique().sort_values()
    before = dates[dates < pd.Timestamp(val_start)]
    if len(before) == 0:
        return pd.Timestamp(val_start) - pd.Timedelta(days=1)
    # Need ≥ horizon sessions between last train date and val_start
    if len(before) <= horizon:
        return pd.Timestamp(before[0]) - pd.Timedelta(days=1)
    return pd.Timestamp(before[-(horizon + 1)])


def make_folds(
    start_year: int | None = None,
    end_year: int | None = None,
) -> list[dict]:
    """Expanding-window yearly folds with purge gap after train_end.

    Year-boundary val_start uses a calendar buffer ≈ 1.5× trading horizon;
    train_fold further tightens train_end with trading-day purge.
    """
    start_year = start_year or settings.WF_START_YEAR
    end_year = end_year or settings.WF_END_YEAR
    # ~1.5 calendar days per trading session so year-fold gap is not short
    calendar_buffer = int(settings.PURGE_GAP_DAYS * 1.5) + 1
    folds = []
    for val_year in range(start_year, end_year + 1):
        train_end = pd.Timestamp(f"{val_year - 1}-12-31")
        val_start = train_end + pd.Timedelta(days=calendar_buffer)
        year_start = pd.Timestamp(f"{val_year}-01-01")
        if val_start < year_start:
            val_start = year_start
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


def _daily_icir(dates: pd.Series, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tmp = pd.DataFrame({"date": pd.to_datetime(dates).values, "y": y_true, "p": y_pred})
    ics = []
    for _, g in tmp.groupby("date"):
        if len(g) < 5:
            continue
        c = _ic(g["y"].to_numpy(), g["p"].to_numpy())
        if np.isfinite(c):
            ics.append(c)
    if len(ics) < 5:
        return float("nan")
    arr = np.array(ics)
    std = arr.std(ddof=1)
    return float(arr.mean() / std) if std > 1e-12 else float("nan")


def _fit_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    weights: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[lgb.LGBMRegressor, RandomForestRegressor]:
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
    except TypeError:
        lgbm.fit(X_train, y_train, eval_set=[(X_val, y_val)], **fit_kwargs)

    rf = RandomForestRegressor(**settings.RF_PARAMS)
    rf.fit(X_train, y_train, sample_weight=weights)
    return lgbm, rf


def _save_fold(
    fold_dir: Path,
    lgbm: lgb.LGBMRegressor,
    rf: RandomForestRegressor,
    feat_cols: list[str],
    meta: dict,
) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm, fold_dir / "lgbm.pkl")
    joblib.dump(rf, fold_dir / "rf.pkl")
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


def train_fold(master: pd.DataFrame, fold: dict, feat_cols: list[str]) -> dict:
    safe_train_end = purge_train_feat_end(master["date"], fold["val_start"])
    train_end = min(pd.Timestamp(fold["train_end"]), safe_train_end)
    train_mask = (master["date"] >= fold["train_start"]) & (master["date"] <= train_end)
    val_mask = (master["date"] >= fold["val_start"]) & (master["date"] <= fold["val_end"])

    train = master.loc[train_mask].dropna(subset=["target"] + feat_cols)
    val = master.loc[val_mask].dropna(subset=["target"] + feat_cols)

    if len(train) < 1000 or len(val) < 100:
        logger.warning("skip %s — insufficient rows train=%d val=%d", fold["name"], len(train), len(val))
        return {"skipped": True, **fold}

    X_train = train[feat_cols]
    y_train = train["target"].to_numpy()
    X_val = val[feat_cols]
    y_val = val["target"].to_numpy()
    weights = _sample_weights(train["date"], train_end)

    lgbm, rf = _fit_models(X_train, y_train, weights, X_val, y_val)
    pred = ensemble_predict(lgbm.predict(X_val), rf.predict(X_val))
    rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
    ic = _ic(y_val, pred)
    icir = _daily_icir(val["date"], y_val, pred)

    fold_dir = settings.MODELS_DIR / fold["name"]
    meta = {
        "train_start": str(fold["train_start"].date()),
        "train_end": str(train_end.date()),
        "val_start": str(fold["val_start"].date()),
        "val_end": str(fold["val_end"].date()),
        "val_rmse": rmse,
        "val_ic": ic,
        "val_icir": icir,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_features": len(feat_cols),
        "ensemble_weights": settings.ENSEMBLE_WEIGHTS,
        "target_horizon": settings.TARGET_HORIZON,
        "purge_gap_trading_days": settings.PURGE_GAP_DAYS,
        "mode": "walk_forward",
    }
    _save_fold(fold_dir, lgbm, rf, feat_cols, meta)
    logger.info(
        "%s IC=%.4f ICIR=%.3f RMSE=%.4f n_train=%d n_val=%d",
        fold["name"],
        ic,
        icir if np.isfinite(icir) else float("nan"),
        rmse,
        len(train),
        len(val),
    )
    return {"skipped": False, "meta": meta, **fold}


def run_walk_forward(master: pd.DataFrame | None = None) -> list[dict]:
    settings.ensure_dirs()
    master = master if master is not None else load_master()
    master = sanitize_numeric(master)
    feat_cols = feature_columns(master)
    if not feat_cols:
        raise ValueError("No feature columns found in master panel")

    save_json({"features": feat_cols}, settings.MODELS_DIR / "feature_list.json")

    results = []
    for fold in make_folds():
        if master["date"].max() < fold["val_start"]:
            break
        results.append(train_fold(master, fold, feat_cols))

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
) -> dict:
    """
    Train a single production model using only labels fully known by `as_of`.

    Leakage rules enforced:
    1. Keep rows where label_ready_date <= as_of (forward prices ≤ as_of).
    2. Early-stopping validation is carved from the *train era only*
       (never from a future holdout/test window).
    3. Purge gap (≥ TARGET_HORIZON trading days) between internal-train and
       internal-val feature dates so labels do not overlap the val window.
    """
    settings.ensure_dirs()
    as_of = pd.Timestamp(as_of)
    internal_val_days = internal_val_days or settings.INTERNAL_VAL_CALENDAR_DAYS
    master = master if master is not None else load_master()
    master = sanitize_numeric(master)
    master = add_label_ready_date(master)

    feat_cols = feature_columns(master)
    if not feat_cols:
        raise ValueError("No feature columns found in master panel")
    save_json({"features": feat_cols}, settings.MODELS_DIR / "feature_list.json")

    # All rows whose labels are fully observed by as_of
    eligible = master[
        master["label_ready_date"].notna() & (master["label_ready_date"] <= as_of)
    ].dropna(subset=["target"] + feat_cols)
    if len(eligible) < 1000:
        raise RuntimeError(
            f"Too few eligible train rows by as_of={as_of.date()}: {len(eligible)}. "
            "Need more history in master.parquet."
        )

    # Internal val = last internal_val_days of feature dates within eligible
    max_feat_date = eligible["date"].max()
    val_start = max_feat_date - pd.Timedelta(days=internal_val_days)
    # Purge: train feature dates must end ≥ horizon trading days before val_start
    train_feat_end = purge_train_feat_end(eligible["date"], val_start)

    train = eligible[eligible["date"] <= train_feat_end]
    val = eligible[(eligible["date"] >= val_start) & (eligible["date"] <= max_feat_date)]

    if len(train) < 1000 or len(val) < 100:
        # Fall back: no internal split — train on all eligible, tiny holdout from tail
        logger.warning(
            "internal split too small (train=%d val=%d); using 90/10 time split with purge",
            len(train),
            len(val),
        )
        dates = np.sort(eligible["date"].unique())
        cut = pd.Timestamp(dates[int(len(dates) * 0.9)])
        train_feat_end = purge_train_feat_end(eligible["date"], cut)
        train = eligible[eligible["date"] <= train_feat_end]
        val = eligible[eligible["date"] >= cut]

    X_train, y_train = train[feat_cols], train["target"].to_numpy()
    X_val, y_val = val[feat_cols], val["target"].to_numpy()
    weights = _sample_weights(train["date"], train["date"].max())

    lgbm, rf = _fit_models(X_train, y_train, weights, X_val, y_val)
    pred = ensemble_predict(lgbm.predict(X_val), rf.predict(X_val))
    rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
    ic = _ic(y_val, pred)
    icir = _daily_icir(val["date"], y_val, pred)

    fold_name = fold_name or f"{settings.RETRAIN_FOLDER_PREFIX}{as_of.strftime('%Y%m%d')}"
    fold_dir = settings.MODELS_DIR / fold_name
    meta = {
        "as_of": str(as_of.date()),
        "train_start": str(train["date"].min().date()),
        "feature_train_end": str(train["date"].max().date()),
        "val_start": str(val["date"].min().date()),
        "val_end": str(val["date"].max().date()),
        "label_ready_max": str(eligible["label_ready_date"].max().date()),
        "purge_gap_days": settings.PURGE_GAP_DAYS,
        "target_horizon": settings.TARGET_HORIZON,
        "val_rmse": rmse,
        "val_ic": ic,
        "val_icir": icir,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_eligible": int(len(eligible)),
        "n_features": len(feat_cols),
        "ensemble_weights": settings.ENSEMBLE_WEIGHTS,
        "mode": "as_of",
        # get_latest_fold: model eligible for any predict_date > as_of
        "train_end": str(as_of.date()),
    }

    _save_fold(fold_dir, lgbm, rf, feat_cols, meta)
    logger.info(
        "trained %s as_of=%s IC=%.4f ICIR=%.3f n_train=%d n_val=%d label_ready_max=%s",
        fold_name,
        as_of.date(),
        ic,
        icir if np.isfinite(icir) else float("nan"),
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
) -> dict:
    """IC / ICIR on the holdout window using realized targets (eval only, not training)."""
    test_start, test_end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    m = master[(master["date"] >= test_start) & (master["date"] <= test_end)][
        ["date", "ticker", "target"]
    ]
    merged = preds.merge(m, on=["date", "ticker"], how="inner")
    merged = merged.dropna(subset=["target", "score"])
    if merged.empty:
        return {"test_ic": float("nan"), "test_icir": float("nan"), "n": 0}

    ic = _ic(merged["target"].to_numpy(), merged["score"].to_numpy())
    icir = _daily_icir(merged["date"], merged["target"].to_numpy(), merged["score"].to_numpy())
    return {
        "test_ic": ic,
        "test_icir": icir,
        "n": int(len(merged)),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
    }


def run_holdout(
    as_of: str | None = None,
    test_start: str | None = None,
    test_end: str | None = None,
    run_bt: bool = True,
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

    master = load_master()
    train_result = train_as_of(
        as_of,
        master=master,
        fold_name=f"holdout_{pd.Timestamp(as_of).strftime('%Y%m%d')}",
    )

    preds = predict_range(
        test_start,
        test_end,
        master_df=master,
        save=True,
        fold_dir=Path(train_result["fold_dir"]),
    )
    ic_metrics = evaluate_holdout_ic(master, preds, test_start, test_end)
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
