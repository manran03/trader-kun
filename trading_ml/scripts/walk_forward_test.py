"""Quarterly walk-forward test: LightGBM versus simple baselines.

Each quarter's model uses only labels completed before the quarter starts. All
settings are fixed in advance; nothing here is tuned. Stops before the reserved
holdout. LightGBM only: the random forest is too slow to refit every quarter.

Results go to outputs/walk_forward_test/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from config.settings import feature_allowlist, settings
from src.backtest import PriceDataError, run_backtest
from src.train import _ic_summary, _sample_weights, daily_ic, known_by, load_master, split_internal
from src.utils import check_reserved, feature_columns, feature_matrix, load_calendar, save_json

N_RANDOM = 20
BLOCK = 20  # sessions per bootstrap block; longer than the 14-session label overlap


def momentum_score(master: pd.DataFrame) -> pd.Series:
    """0.4/0.4/0.2 blend of 3-1, 6-1 and 12-1 month momentum ranks."""
    close = master.pivot(index="date", columns="ticker", values="Close").reindex(load_calendar())
    close = close.ffill(limit=5)  # past prices only
    recent = close.shift(21)
    score = sum(
        w * (recent / close.shift(n) - 1).rank(axis=1, pct=True)
        for n, w in ((63, 0.4), (126, 0.4), (252, 0.2))
    )
    keys = pd.MultiIndex.from_frame(master[["date", "ticker"]])
    return pd.Series(score.stack().reindex(keys).to_numpy(), index=master.index)


def walk_forward(master: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    cols = feature_columns(master)
    X = feature_matrix(master, cols)
    info = master[["date", "label_ready_date", "target"]]
    pred = pd.Series(np.nan, index=master.index)
    folds = []
    for q in pd.period_range(start, end, freq="Q"):
        t0 = time.time()
        q_start = max(q.start_time, start)
        known = known_by(info, q_start - pd.Timedelta(days=1))
        train, stop = split_internal(known)
        assert known["label_ready_date"].max() < q_start
        assert train["label_ready_date"].max() < stop["date"].min()
        model = lgb.LGBMRegressor(**settings.LGBM_PARAMS, random_state=42)
        model.fit(
            X.loc[train.index],
            train["target"],
            sample_weight=_sample_weights(train["date"], train["date"].max()),
            eval_set=[(X.loc[stop.index], stop["target"])],
            callbacks=[lgb.early_stopping(settings.LGBM_EARLY_STOPPING, verbose=False)],
        )
        rows = info.index[info["date"].between(q_start, min(q.end_time, end))]
        pred.loc[rows] = model.predict(X.loc[rows])
        folds.append(
            {
                "quarter": str(q),
                "knowledge_cutoff": str(known["label_ready_date"].max().date()),
                "train_end": str(train["date"].max().date()),
                "n_train": len(train),
                "trees": int(model.best_iteration_),
                "seconds": round(time.time() - t0),
            }
        )
        print(folds[-1], flush=True)
    return pred, folds


def block_ci(x: pd.Series, n: int = 5000) -> list[float]:
    """95% interval for a mean, from a circular block bootstrap over dates."""
    v = x.to_numpy()
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(v), (n, int(np.ceil(len(v) / BLOCK))))
    pos = (starts[:, :, None] + np.arange(BLOCK)).reshape(n, -1)[:, : len(v)] % len(v)
    return [float(q) for q in np.quantile(v[pos].mean(axis=1), [0.025, 0.975])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    last = pd.Timestamp(settings.RESERVED_HOLDOUT_START) - pd.Timedelta(days=1)
    ap.add_argument("--end", default=str(last.date()))
    args = ap.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    check_reserved(end, "walk-forward test")

    out = settings.OUTPUTS_DIR / "walk_forward_test"
    out.mkdir(parents=True, exist_ok=True)

    master = load_master()
    # Prices after `end` are dropped. Labels that needed them are blanked.
    master = master[master["date"] <= end].reset_index(drop=True)
    late = ~(master["label_ready_date"] <= end)
    master.loc[late, ["target", "target_return"]] = np.nan

    master["ml"], folds = walk_forward(master, start, end)
    master["momentum"] = momentum_score(master)
    master["high_vol"] = master["hvol_21d"]
    master["low_vol"] = -master["hvol_21d"]

    test = master[master["date"] >= start].drop(
        columns=[c for c in feature_allowlist() if c != settings.ATR_COL]
    )
    test = test.copy()
    assert test["ml"].notna().all()

    # ---- prediction quality, on identical rows ----
    names = ["ml", "momentum", "high_vol", "low_vol"]
    lab = test.dropna(subset=["target_return", *names])
    ics = pd.DataFrame(
        {
            n: daily_ic(lab["date"], lab["target_return"].to_numpy(), lab[n].to_numpy())
            for n in names
        }
    )
    ics.to_csv(out / "daily_ic.csv")
    ic = {}
    for n in names:
        mean, icir = _ic_summary(ics[n])
        ic[n] = {"mean_ic": mean, "icir": icir, "ci95": block_ci(ics[n])}
    for other in names[1:]:
        diff = ics["ml"] - ics[other]
        ic[f"ml_minus_{other}"] = {"mean_ic": float(diff.mean()), "ci95": block_ci(diff)}
    by_quarter = ics.groupby(ics.index.to_period("Q")).mean()
    # Gross label return of the daily top 10, minus that day's universe mean
    universe = lab.groupby("date")["target_return"].mean()
    top10 = {}
    for n in names:
        picks = lab[lab.groupby("date")[n].rank(ascending=False, method="first") <= 10]
        excess = picks.groupby("date")["target_return"].mean() - universe
        top10[n] = {"mean_excess": float(excess.mean()), "ci95": block_ci(excess)}

    # ---- portfolios ----

    def ranker(col: str):
        def rank(date: pd.Timestamp) -> pd.DataFrame:
            g = by_date[date].dropna(subset=[col]).sort_values(
                [col, "ticker"], ascending=[False, True]
            )
            return pd.DataFrame({"ticker": g["ticker"], "rank": np.arange(1, len(g) + 1)})

        return rank

    rng = np.random.default_rng(42)
    for k in range(N_RANDOM):
        test[f"random_{k:02d}"] = rng.random(len(test))
    by_date = {d: g for d, g in test.groupby("date")}

    runs = [
        (s, mode, cap, 1.0)
        for s in [*names, *(f"random_{k:02d}" for k in range(N_RANDOM))]
        for mode in ("rank_atr", "fixed_hold")
        for cap in (20_000, 1_000_000)
    ]
    runs += [
        ("ml", mode, cap, 2.0) for mode in ("rank_atr", "fixed_hold") for cap in (20_000, 1_000_000)
    ]
    rows = []
    for strategy, mode, cap, mult in runs:
        settings.BACKTEST_DIR = out / "backtests" / strategy
        row = {"strategy": strategy, "exit": mode, "capital": cap, "cost": mult}
        try:
            m = run_backtest(
                start=args.start,
                end=args.end,
                exit_mode=mode,
                capital=cap,
                cost_multiplier=mult,
                ranker=ranker(strategy),
                master=test,
            )["metrics"]
            keys = """total_return cagr sharpe max_drawdown n_trades win_rate avg_exposure
                annual_turnover cost_drag gross_pnl benchmark_return events"""
            row |= {k: m[k] for k in keys.split()}
        except PriceDataError as exc:  # reported in the table, never hidden
            row["error"] = str(exc)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "portfolios.csv", index=False)

    # Gross, rebalanced daily, no costs: a reference line and not a tradable result
    close = test.pivot(index="date", columns="ticker", values="Close")
    equal_weight = float((1 + close.pct_change(fill_method=None).mean(axis=1)).prod() - 1)

    summary = {
        "warning": "SURVIVORSHIP-BIASED universe: engineering check, not evidence of an edge",
        "start": args.start,
        "end": args.end,
        "n_ic_dates": len(ics),
        "last_ic_date": str(ics.index.max().date()),
        "folds": folds,
        "ic": ic,
        "top10_excess_14d_gross": top10,
        "ic_by_quarter": {str(q): r.to_dict() for q, r in by_quarter.iterrows()},
        "equal_weight_universe_gross": equal_weight,
    }
    save_json(summary, out / "summary.json")
    print("DONE")


if __name__ == "__main__":
    main()
