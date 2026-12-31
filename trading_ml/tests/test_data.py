"""Phase 1 acceptance tests: labels, features, training cutoff, isolation."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from config.settings import ROOT, feature_allowlist, settings
from scripts.smoke_test import fake_ohlcv, write_fake_inputs
from src import indicators as ta
from src.download import drop_unfinished_bar, qa_clean
from src.features import build_all_features, build_ticker_features
from src.targets import attach_targets_to_features, compute_targets
from src.train import daily_ic, known_by, load_master, split_internal
from src.utils import (
    build_master,
    check_reserved,
    consensus_calendar,
    feature_columns,
    feature_matrix,
    feature_path,
    get_latest_fold,
    monthly_expiry,
    raw_index_path,
    raw_stock_path,
    save_json,
)

IDX = pd.bdate_range("2024-01-01", periods=60, name="date")


def prices(seed=0, idx=IDX):
    return fake_ohlcv(np.random.default_rng(seed), idx, 0.02)


def test_label_is_next_open_to_horizon_close():
    df = prices()
    out = compute_targets(df, IDX)
    assert out["target_return"].iloc[5] == pytest.approx(df["Close"].iloc[19] / df["Open"].iloc[6] - 1)
    assert out["target_mfe"].iloc[5] == pytest.approx(
        df["High"].iloc[6:20].max() / df["Open"].iloc[6] - 1
    )
    assert out["target_mae"].iloc[5] == pytest.approx(
        df["Low"].iloc[6:20].min() / df["Open"].iloc[6] - 1
    )
    assert out["label_ready_date"].iloc[5] == IDX[19]


def test_targets_are_repeatable_and_keep_recent_rows():
    df = prices().assign(target=1.0, fwd_return_21d=1.0, target_max_gain=1.0)  # old labels
    once = compute_targets(df, IDX)
    pd.testing.assert_frame_equal(once, compute_targets(once, IDX))
    assert len(once) == 60
    assert once["target_return"].tail(14).isna().all()
    assert once["target_return"].iloc[:-14].notna().all()
    assert "fwd_return_21d" not in once and "target_max_gain" not in once


def test_horizon_counts_market_sessions_and_gaps_are_not_filled():
    df = prices()
    out = compute_targets(df.drop(IDX[[10, 30]]), IDX)
    # A missing bar inside the window does not stretch it
    assert out.loc[IDX[5], "target_return"] == pytest.approx(
        df["Close"].iloc[19] / df["Open"].iloc[6] - 1
    )
    assert np.isnan(out.loc[IDX[9], "target_return"])  # entry bar missing
    assert np.isnan(out.loc[IDX[16], "target_return"])  # exit bar missing


def test_calendar_ignores_one_stray_date():
    dates = {f"T{i}": IDX for i in range(5)}
    dates["T0"] = IDX.append(pd.DatetimeIndex(["2024-01-06", "2024-03-25"]))
    assert consensus_calendar(dates).equals(IDX)


def test_features_do_not_change_when_future_rows_are_added():
    idx = write_fake_inputs()
    ticker = "FAKE00.NS"
    full = build_ticker_features(ticker)
    cut = idx[600]
    for path in [raw_stock_path(ticker), *map(raw_index_path, settings.INDEXES)]:
        df = pd.read_parquet(path)
        df[df.index <= cut].to_parquet(path)
    pd.testing.assert_frame_equal(full.loc[:cut], build_ticker_features(ticker))


def test_features_ignore_price_scale():
    """A later split rescales all past adjusted prices; features must not move."""
    write_fake_inputs()
    path = raw_stock_path("FAKE00.NS")
    cols = [c for c in feature_allowlist() if not c.endswith("_rank") and c != "sector_rel_21d"]
    before = build_ticker_features("FAKE00.NS")[cols]
    df = pd.read_parquet(path)
    df[["Open", "High", "Low", "Close"]] /= 8
    df.to_parquet(path)
    after = build_ticker_features("FAKE00.NS")[cols]
    pd.testing.assert_frame_equal(before, after, rtol=1e-6, atol=1e-6)


def test_rsi_and_mfi_in_a_steady_rise():
    up = pd.Series(np.arange(1.0, 40))
    assert ta.rsi(up).iloc[-1] == 100
    assert ta.mfi(up, up, up, up * 0 + 1).iloc[-1] == 100
    assert ta.rsi(up * 0 + 5).iloc[-1] == 50
    assert np.isnan(ta.rsi(up).iloc[3])  # warm-up stays empty


def test_master_pipeline_allowlist_and_training_cutoff():
    idx = write_fake_inputs()
    build_all_features()
    attach_targets_to_features()
    first = build_master()
    attach_targets_to_features()
    master = build_master()
    pd.testing.assert_frame_equal(first, master)

    assert master["date"].max() == idx[-1]
    assert master.loc[master["date"] == idx[-1], "target"].isna().all()
    day = master[master["date"] == idx[500]]
    assert day["target"].max() == 1.0
    assert day["target"].corr(day["target_return"], method="spearman") == pytest.approx(1)

    cols = feature_columns(master)
    assert not [c for c in cols if c.startswith(("target", "fwd_", "label")) or c == "vwap_10d"]
    with pytest.raises(ValueError, match="missing"):
        feature_columns(master.drop(columns="rsi_14"))

    # Every training label is complete by the cutoff and before early stopping starts
    known = known_by(master, idx[700])
    assert known["label_ready_date"].max() == idx[700]
    assert known["date"].max() == idx[700 - settings.TARGET_HORIZON]
    train, val = split_internal(known)
    assert train["label_ready_date"].max() < val["date"].min()

    # Partial universe: refuse, and leave the existing master alone
    before = settings.MASTER_PARQUET.read_bytes()
    for i in range(30):
        feature_path(f"FAKE{i:02d}.NS").unlink()
    with pytest.raises(RuntimeError, match="partial master"):
        build_master()
    assert settings.MASTER_PARQUET.read_bytes() == before


def test_thin_dates_get_no_rank_label():
    write_fake_inputs()
    build_all_features()
    attach_targets_to_features()
    settings.MIN_CROSS_SECTION = 41
    assert build_master()["target"].isna().all()


def test_old_master_is_rejected():
    settings.ensure_dirs()
    pd.DataFrame({"date": IDX, "target": 1.0}).to_parquet(settings.MASTER_PARQUET)
    with pytest.raises(ValueError, match="label version"):
        load_master()


def test_model_choice_uses_knowledge_cutoff_and_label_version():
    new = {"label_version": settings.LABEL_VERSION}
    save_json({**new, "knowledge_cutoff": "2024-01-10"}, settings.MODELS_DIR / "fold_a/meta.json")
    save_json({**new, "knowledge_cutoff": "2024-02-10"}, settings.MODELS_DIR / "fold_b/meta.json")
    save_json({"train_end": "2024-01-31"}, settings.MODELS_DIR / "fold_old/meta.json")
    assert get_latest_fold("2024-02-10").name == "fold_a"
    assert get_latest_fold("2024-02-11").name == "fold_b"
    assert get_latest_fold("2024-01-10") is None


def test_infinities_become_nan():
    out = feature_matrix(pd.DataFrame({"a": [1.0, np.inf, -np.inf]}), ["a"])
    assert out["a"].isna().tolist() == [False, True, True]


def test_reserved_holdout_needs_a_flag():
    check_reserved("2026-07-29", "x")
    with pytest.raises(ValueError, match="reserved"):
        check_reserved("2026-07-30", "x")
    check_reserved("2026-07-30", "x", allow=True)


def test_daily_ic_ignores_differences_between_dates():
    """Perfect between dates but reversed within each: pooled looks good, daily is -1."""
    n = settings.MIN_CROSS_SECTION
    dates = pd.Series(np.repeat(IDX[:6], n))
    level = np.repeat(np.arange(6) * 1000.0, n)
    within = np.tile(np.arange(n, dtype=float), 6)
    assert daily_ic(dates, level + within, level - within).tolist() == pytest.approx([-1.0] * 6)


def test_expiry_moved_to_tuesday():
    assert monthly_expiry(pd.Timestamp("2025-08-05")) == pd.Timestamp("2025-08-28")
    assert monthly_expiry(pd.Timestamp("2025-09-05")) == pd.Timestamp("2025-09-30")


def test_unfinished_bar_is_dropped():
    df = prices()
    noon = IDX[-1].tz_localize("Asia/Kolkata") + pd.Timedelta(hours=12)
    assert drop_unfinished_bar(df, noon).index[-1] == IDX[-2]
    assert drop_unfinished_bar(df, noon + pd.Timedelta(hours=5)).index[-1] == IDX[-1]


def test_impossible_bars_are_removed():
    df = prices()
    df.loc[IDX[3], "High"] = df.loc[IDX[3], "Close"] * 0.5
    out, flags = qa_clean(df, "X.NS")
    assert IDX[3] not in out.index and len(out) == len(df) - 1
    assert "bad_ohlc:1" in flags


def test_smoke_run_leaves_the_project_untouched():
    def snapshot():
        return {
            p: (p.stat().st_mtime_ns, p.stat().st_size)
            for d in ("data", "models", "outputs")
            for p in (ROOT / d).rglob("*")
            if p.is_file()
        }

    before = snapshot()
    run = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/smoke_test.py")], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert "SMOKE OK" in run.stdout
    assert snapshot() == before
