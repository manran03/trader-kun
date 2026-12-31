"""Why does the model rank stocks slightly well but pick no better top 10?

Diagnostics on the already-inspected walk-forward period. These explain the
model; they are not out-of-sample evidence. Never reads reserved outcomes.

  1 deciles / top-K      2 volatility attribution
  3 turnover-matched random portfolios      4 training stability

Results go to outputs/diagnostics/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd

from config.settings import settings
from scripts.walk_forward_test import block_ci, momentum_score
from src.backtest import Simulator, build_panels, rebalance_dates
from src.costs import CostModel
from src.train import _sample_weights, daily_ic, known_by, load_master, split_internal
from src.utils import (
    check_reserved,
    feature_columns,
    feature_matrix,
    load_calendar,
    load_json,
    raw_stock_path,
    save_json,
)

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp(settings.RESERVED_HOLDOUT_START) - pd.Timedelta(days=1)
SEEDS = [42, 43, 44, 45, 46]
TREE_GRID = [25, 50, 100, 200, 400]
TREE_YEARS = range(2018, 2024)  # tree count is chosen before the test period
N_RANDOM = 500
CAPITAL = 1_000_000

# Stock-level volatility inputs. Index volatility is identical for every stock
# on a date. Range features (high_*d, dist_52w_*) and beta still carry some
# volatility information, so "no_vol" does not remove every trace of it.
VOL_FEATURES = (
    [f"hvol_{n}d" for n in settings.HVOL_LOOKBACKS]
    + "atr_14 atr_5 bb_upper bb_lower bb_width kc_upper kc_lower intraday_range".split()
    + ["hvol_21d_rank"]
)


def summarise(x: pd.Series) -> dict:
    x = x.dropna()
    return {"mean": float(x.mean()), "ci95": block_ci(x)}


def ic_of(rows: pd.DataFrame, col: str, label: str = "target_return") -> pd.Series:
    return daily_ic(rows["date"], rows[label].to_numpy(), rows[col].to_numpy())


def params(seed: int, trees: int | None = None) -> dict:
    p = {**settings.LGBM_PARAMS, "random_state": seed}
    return p if trees is None else {**p, "n_estimators": trees}


def weights(rows: pd.DataFrame) -> np.ndarray:
    return _sample_weights(rows["date"], rows["date"].max())


def walk(info, X, cols, *, seed=42, val_days=None, trees=None) -> tuple[pd.Series, list[int]]:
    """Quarterly refits. `trees` = fixed count, trained on every known row."""
    pred = pd.Series(np.nan, index=info.index)
    used = []
    for q in pd.period_range(START, END, freq="Q"):
        known = known_by(info, q.start_time - pd.Timedelta(days=1))
        model = lgb.LGBMRegressor(**params(seed, trees))
        if trees is None:
            train, stop = split_internal(known, val_days)
            model.fit(
                X.loc[train.index, cols],
                train["target"],
                sample_weight=weights(train),
                eval_set=[(X.loc[stop.index, cols], stop["target"])],
                callbacks=[lgb.early_stopping(settings.LGBM_EARLY_STOPPING, verbose=False)],
            )
            used.append(int(model.best_iteration_))
        else:
            model.fit(X.loc[known.index, cols], known["target"], sample_weight=weights(known))
            used.append(trees)
        rows = info.index[info["date"].between(q.start_time, min(q.end_time, END))]
        pred.loc[rows] = model.predict(X.loc[rows, cols])
    return pred, used


def choose_trees(info, X, cols) -> dict:
    """Mean daily IC per tree count on yearly folds that end before START."""
    scores: dict[int, list[pd.Series]] = {n: [] for n in TREE_GRID}
    for year in TREE_YEARS:
        first = pd.Timestamp(f"{year}-01-01")
        known = known_by(info, first - pd.Timedelta(days=1))
        model = lgb.LGBMRegressor(**params(42, max(TREE_GRID)))
        model.fit(X.loc[known.index, cols], known["target"], sample_weight=weights(known))
        test = info[
            (info["date"].dt.year == year)
            & info["target"].notna()
            & (info["label_ready_date"] < START)
        ]
        for n in TREE_GRID:
            p = model.predict(X.loc[test.index, cols], num_iteration=n)
            scores[n].append(daily_ic(test["date"], test["target"].to_numpy(), p))
    mean_ic = {n: float(pd.concat(s).mean()) for n, s in scores.items()}
    return {"ic_by_trees": mean_ic, "chosen": max(mean_ic, key=mean_ic.get)}


def learning_curves(info, X, cols) -> list[dict]:
    """300 trees with no early stopping: how much does validation error move?"""
    out = []
    for q in pd.period_range(START, END, freq="Q"):
        known = known_by(info, q.start_time - pd.Timedelta(days=1))
        train, stop = split_internal(known)
        hist: dict = {}
        model = lgb.LGBMRegressor(**params(42, 300))
        model.fit(
            X.loc[train.index, cols],
            train["target"],
            sample_weight=weights(train),
            eval_set=[(X.loc[stop.index, cols], stop["target"])],
            eval_names=["val"],
            callbacks=[lgb.record_evaluation(hist)],
        )
        curve = np.array(hist["val"]["rmse"])
        constant = float(np.sqrt(((stop["target"] - train["target"].mean()) ** 2).mean()))
        ic = {}
        for n in (1, 5, 25, 50, 100, 300):
            p = model.predict(X.loc[stop.index, cols], num_iteration=n)
            ic[n] = float(daily_ic(stop["date"], stop["target"].to_numpy(), p).mean())
        out.append(
            {
                "quarter": str(q),
                "train_dates": int(train["date"].nunique()),
                "val_dates": int(stop["date"].nunique()),
                "best_tree": int(curve.argmin() + 1),
                "constant_rmse": constant,
                "best_rmse": float(curve.min()),
                "best_improvement_pct": float((1 - curve.min() / constant) * 100),
                "rmse_300": float(curve[-1]),
                "val_ic_by_trees": ic,
            }
        )
    return out


def group_tables(lab: pd.DataFrame, col: str) -> dict:
    """Decile and top-K returns relative to the same date's universe."""
    d = lab[["date", "target_return", "target", col]].copy()
    by = d.groupby("date")
    d["excess"] = d["target_return"] - by["target_return"].transform("mean")
    d["vs_median"] = d["target_return"] - by["target_return"].transform("median")
    pos = by[col].rank(ascending=False, method="first")
    n = by[col].transform("size")
    d["decile"] = np.ceil(pos / n * 10).astype(int)  # 1 = highest score

    daily = d.groupby(["date", "decile"])["excess"].mean().unstack()
    med = d.groupby(["date", "decile"])["vs_median"].median().unstack().mean()
    rank = d.groupby(["date", "decile"])["target"].mean().unstack().mean()
    deciles = [
        {
            "decile": int(k),
            **summarise(daily[k]),
            "median_vs_universe_median": float(med[k]),
            "mean_rank": float(rank[k]),
        }
        for k in daily
    ]
    top = {}
    for k in (5, 10, 20, 50):
        top[f"top_{k}"] = summarise(d[pos <= k].groupby("date")["excess"].mean())
        top[f"bottom_{k}"] = summarise(d[pos > n - k].groupby("date")["excess"].mean())
    means = daily.mean()
    return {
        "deciles": deciles,
        "top_minus_bottom": summarise(daily[1] - daily[10]),
        "top_20pct": summarise(d[d["decile"] <= 2].groupby("date")["excess"].mean()),
        # +1 = returns fall steadily from the best-scored decile to the worst
        "monotonicity": float(-means.corr(pd.Series(means.index, means.index), method="spearman")),
        "by_k": top,
    }


def residual_score(rows: pd.DataFrame, col: str, vol_cols: list[str]) -> pd.Series:
    """Same-date rank of `col`, minus its linear fit on same-date volatility ranks."""
    by = rows.groupby("date")
    y = by[col].rank(pct=True) - 0.5
    V = pd.DataFrame({c: by[c].rank(pct=True) - 0.5 for c in vol_cols}).fillna(0.0)
    out = pd.Series(np.nan, index=rows.index)
    for idx in by.groups.values():
        A = np.column_stack([np.ones(len(idx)), V.loc[idx].to_numpy()])
        b, *_ = np.linalg.lstsq(A, y.loc[idx].to_numpy(), rcond=None)
        out.loc[idx] = y.loc[idx].to_numpy() - A @ b
    return out


def volatility_profile(lab: pd.DataFrame) -> dict:
    out: dict = {"score_vs_vol_daily_rank_corr": {}}
    for c in ("hvol_21d", "hvol_63d", "hvol_126d"):
        out["score_vs_vol_daily_rank_corr"][c] = float(ic_of(lab, "ml", c).mean())
    d = lab.copy()
    by = d.groupby("date")
    d["ml_rank"] = by["ml"].rank(pct=True)
    pos = by["hvol_63d"].rank(method="first")
    d["vol_decile"] = np.ceil(pos / by["hvol_63d"].transform("size") * 10).astype(int)
    rows = []
    for k, g in d.groupby("vol_decile"):
        rows.append(
            {
                "vol_decile": int(k),  # 1 = calmest
                "mean_ml_rank": float(g["ml_rank"].mean()),
                "ml_ic_within": summarise(ic_of(g, "ml")),
            }
        )
    out["by_vol_decile"] = rows
    return out


def audit(lab: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """Recompute labels and check saved fills from raw files, not pipeline code."""
    h = settings.TARGET_HORIZON
    pos = {d: i for i, d in enumerate(calendar)}
    worst, checked = 0.0, 0
    opens = {}
    for t, g in lab.groupby("ticker"):
        raw = pd.read_parquet(raw_stock_path(t))
        opens[t] = raw["Open"]
        i = np.array([pos[d] for d in g["date"]])
        entry = raw["Open"].reindex(calendar[i + 1]).to_numpy()
        exit_ = raw["Close"].reindex(calendar[i + h]).to_numpy()
        diff = np.abs(exit_ / entry - 1 - g["target_return"].to_numpy())
        assert np.isfinite(diff).all(), t
        worst, checked = max(worst, float(diff.max())), checked + len(g)
    out = {"labels_checked": checked, "max_label_difference": worst}

    rebal = rebalance_dates(calendar, "W-FRI")
    fills = settings.OUTPUTS_DIR / "walk_forward_test/backtests/ml"
    slip = 1 + CostModel().slippage
    for mode in ("rank_atr", "fixed_hold"):
        f = fills / f"trades_{mode}_W-FRI_cap{CAPITAL}_cost1x.csv"
        t = pd.read_csv(f, parse_dates=["entry_date"])
        want = np.array([opens[k][d] * slip for k, d in zip(t["ticker"], t["entry_date"])])
        out[f"{mode}_entries"] = len(t)
        out[f"{mode}_max_entry_price_error"] = float(np.abs(t["entry_price"] / want - 1).max())
        out[f"{mode}_entries_not_after_rebalance"] = int(
            sum(calendar[pos[d] - 1] not in rebal for d in t["entry_date"])
        )
    return out


class Portfolios:
    """Many backtests over shared price panels, with no files written."""

    def __init__(self, test: pd.DataFrame, calendar: pd.DatetimeIndex) -> None:
        self.sessions = calendar[(calendar >= START) & (calendar <= END)]
        self.panels = build_panels(test, self.sessions)
        self.rebal = rebalance_dates(calendar, settings.REBALANCE_FREQ)
        self.signal_dates = [d for d in self.sessions[:-1] if d in self.rebal]
        self.eligible = {
            d: g["ticker"].to_numpy()
            for d, g in test[test["date"].isin(self.signal_dates)].groupby("date")
        }
        self.tickers = sorted(test["ticker"].unique())

    def run(self, scores: dict[pd.Timestamp, pd.Series], mode: str) -> dict:
        costs = CostModel()
        sim = Simulator(
            self.panels,
            CAPITAL,
            costs,
            top_n=settings.TOP_N,
            exit_mode=mode,
            hold_sessions=settings.HOLD_SESSIONS,
            max_hold_sessions=settings.MAX_HOLD_SESSIONS,
            exit_rank=settings.EXIT_RANK,
            atr_stop_mult=settings.ATR_STOP_MULT,
            max_stale=settings.MAX_STALE_SESSIONS,
            stale_policy=settings.STALE_POLICY,
        )

        def ranker(date: pd.Timestamp) -> pd.DataFrame:
            s = scores[date].sort_index().sort_values(ascending=False, kind="stable")
            return pd.DataFrame({"ticker": s.index, "rank": np.arange(1, len(s) + 1)})

        eq = sim.run(self.rebal, ranker)
        return {
            "net": sim.cash / CAPITAL - 1,
            "gross_pnl": sum(t["gross_pnl"] for t in sim.trades),
            "cost": sum(t["cost"] for t in sim.trades),
            "turnover": sim.traded_value / 2 / eq["equity"].mean() * 252 / len(eq),
            "exposure": float(eq["exposure"].mean()),
            "trades": len(sim.trades),
        }

    def random_scores(self, seed: int, rho: float) -> dict[pd.Timestamp, pd.Series]:
        """AR(1) noise per stock: rho=0 reshuffles weekly, rho near 1 barely moves."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(len(self.tickers))
        out = {}
        for d in self.signal_dates:
            out[d] = pd.Series(z, index=self.tickers).loc[self.eligible[d]]
            z = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(len(z))
        return out


def matched_random(pf: Portfolios, test: pd.DataFrame, out: Path) -> dict:
    sig = test[test["date"].isin(pf.signal_dates)]
    ml_scores = {d: g.set_index("ticker")["ml"] for d, g in sig.groupby("date")}
    result = {}
    for mode in ("rank_atr", "fixed_hold"):
        ml = pf.run(ml_scores, mode)
        # Calibrate persistence on turnover only, with seeds not used below
        grid = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]
        turn = {
            rho: float(
                np.mean(
                    [pf.run(pf.random_scores(10_000 + k, rho), mode)["turnover"] for k in range(6)]
                )
            )
            for rho in grid
        }
        rho = min(grid, key=lambda r: abs(turn[r] - ml["turnover"]))
        rnd = pd.DataFrame([pf.run(pf.random_scores(k, rho), mode) for k in range(N_RANDOM)])
        rnd.to_csv(out / f"random_{mode}.csv", index=False)
        result[mode] = {
            "ml": ml,
            "rho": rho,
            "turnover_by_rho": turn,
            "random_quantiles": {
                c: rnd[c].quantile([0.05, 0.5, 0.95]).tolist() for c in rnd.columns
            },
            "ml_percentile_net": float((rnd["net"] < ml["net"]).mean() * 100),
            "ml_percentile_gross": float((rnd["gross_pnl"] < ml["gross_pnl"]).mean() * 100),
        }
        print(mode, result[mode], flush=True)
    return result


def main() -> None:
    check_reserved(END, "diagnostics")
    out = settings.OUTPUTS_DIR / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    calendar = load_calendar()

    master = load_master()
    master = master[master["date"] <= END].reset_index(drop=True)
    late = ~(master["label_ready_date"] <= END)
    master.loc[late, ["target", "target_return"]] = np.nan
    cols = feature_columns(master)
    X = feature_matrix(master, cols)
    info = master[["date", "label_ready_date", "target"]]

    close = master.pivot(index="date", columns="ticker", values="Close").reindex(calendar)
    vol126 = close.pct_change(fill_method=None).rolling(126, min_periods=100).std()
    keys = pd.MultiIndex.from_frame(master[["date", "ticker"]])
    extra = pd.DataFrame(
        {
            "hvol_126d": vol126.stack().reindex(keys).to_numpy(),
            "momentum": momentum_score(master),
            "low_vol": -master["hvol_21d"],
        }
    )
    keep = """date ticker Open High Low Close label_ready_date target target_return
        atr_14 hvol_21d hvol_63d""".split()
    base = pd.concat([master[keep], extra], axis=1)
    del master, close, vol126

    no_vol = [c for c in cols if c not in VOL_FEATURES]
    preds, trees = {}, {}
    preds["ml"], trees["ml"] = walk(info, X, cols)
    print("baseline trees", trees["ml"], flush=True)
    preds["no_vol"], trees["no_vol"] = walk(info, X, no_vol)
    preds["vol_only"], trees["vol_only"] = walk(info, X, VOL_FEATURES)
    for s in SEEDS[1:]:
        preds[f"seed_{s}"], trees[f"seed_{s}"] = walk(info, X, cols, seed=s)
    for days in (182, 365):
        name = f"val_{days}d"
        preds[name], trees[name] = walk(info, X, cols, val_days=days)
    choice = choose_trees(info, X, cols)
    print("tree choice", choice, flush=True)
    preds["fixed_trees"], trees["fixed_trees"] = walk(info, X, cols, trees=choice["chosen"])
    curves = learning_curves(info, X, cols)
    del X

    full = pd.concat([base, pd.DataFrame(preds)], axis=1)
    test = full[full["date"] >= START].copy()
    # Seed models differ in scale, so average their same-date ranks
    seed_cols = ["ml", *(f"seed_{s}" for s in SEEDS[1:])]
    ranks = {c: test.groupby("date")[c].rank(pct=True) for c in seed_cols}
    test["seed_avg"] = pd.DataFrame(ranks).mean(axis=1)
    test["ml_resid_vol"] = residual_score(test, "ml", ["hvol_21d", "hvol_63d", "hvol_126d", "atr_14"])
    test.drop(columns=["Open", "High", "Low"]).to_parquet(out / "predictions.parquet", index=False)

    names = [*preds, "seed_avg", "ml_resid_vol", "momentum", "low_vol"]
    # Every score is compared on identical rows
    lab = test.dropna(subset=["target", "target_return", "hvol_126d", *names])

    ics = pd.DataFrame({n: ic_of(lab, n) for n in names})
    ics.to_csv(out / "daily_ic.csv")
    tables = {n: group_tables(lab, n) for n in names}
    compare = {
        n: {
            "ic": summarise(ics[n]),
            "ic_minus_ml": summarise(ics[n] - ics["ml"]),
            "top_10": tables[n]["by_k"]["top_10"],
            "top_decile": {k: tables[n]["deciles"][0][k] for k in ("mean", "ci95")},
            "trees": trees.get(n),
        }
        for n in names
    }
    top = {
        c: lab[lab.groupby("date")[c].rank(ascending=False, method="first") <= 10]
        .groupby("date")["ticker"]
        .agg(set)
        for c in seed_cols
    }
    overlap = {
        c: float(np.mean([len(a & b) for a, b in zip(top["ml"], top[c])]) / 10)
        for c in seed_cols[1:]
    }
    previous = load_json(settings.OUTPUTS_DIR / "walk_forward_test/summary.json")
    prior_rows = test.dropna(subset=["target_return", "ml", "momentum", "hvol_21d"])
    summary = {
        "warning": "Development period, SURVIVORSHIP-BIASED: diagnosis, not evidence of an edge",
        "reproduction": {
            "previous_ml_ic": previous["ic"]["ml"]["mean_ic"],
            "this_run_ml_ic": float(ic_of(prior_rows, "ml").mean()),
        },
        "audit": audit(lab, calendar),
        "n_rows": len(lab),
        "n_dates": int(lab["date"].nunique()),
        "compare": compare,
        "groups": {n: tables[n] for n in ("ml", "fixed_trees", "ml_resid_vol", "momentum", "low_vol")},
        "ic_by_quarter": {
            str(q): r.to_dict() for q, r in ics.groupby(ics.index.to_period("Q")).mean().iterrows()
        },
        "volatility": volatility_profile(lab),
        "tree_choice": choice,
        "learning_curves": curves,
        "top10_overlap_with_seed_42": overlap,
    }
    save_json(summary, out / "summary.json")
    print("predictions done", flush=True)

    summary["matched_random"] = matched_random(Portfolios(test, calendar), test, out)
    save_json(summary, out / "summary.json")
    print("DONE")


if __name__ == "__main__":
    main()
