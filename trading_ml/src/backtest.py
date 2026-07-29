"""Cost-aware weekly top-N backtest vs Nifty 50.

Exit modes (settings.EXIT_MODE):
  rank_atr   — weekly rebalance to current top-N; ATR stop; max hold (default)
  fixed_hold — hold each name for HOLD_DAYS then exit (baseline A/B)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import settings
from src.predict import predict_date
from src.train import load_master
from src.utils import raw_index_path, save_json

logger = logging.getLogger(__name__)


@dataclass
class CostModel:
    brokerage_bps: float = settings.BROKERAGE_BPS
    stt_bps: float = settings.STT_BPS
    slippage_bps: float = settings.SLIPPAGE_BPS

    def round_trip_cost_frac(self) -> float:
        buy = (self.brokerage_bps + self.slippage_bps) / 1e4
        sell = (self.brokerage_bps + self.slippage_bps + self.stt_bps) / 1e4
        return buy + sell


def _rebalance_dates(master: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    dates = pd.DatetimeIndex(
        sorted(master.loc[(master["date"] >= start) & (master["date"] <= end), "date"].unique())
    )
    if len(dates) == 0:
        return []
    s = pd.Series(dates, index=dates)
    weekly = s.resample(settings.REBALANCE_FREQ).max().dropna()
    return [pd.Timestamp(d) for d in weekly]


def _px(panel: pd.DataFrame, dt: pd.Timestamp, ticker: str) -> float | None:
    if ticker not in panel.columns:
        return None
    val = panel.at[dt, ticker]
    if pd.isna(val):
        return None
    return float(val)


def run_backtest(
    start: str | None = None,
    end: str | None = None,
    top_n: int | None = None,
    hold_days: int | None = None,
    capital: float | None = None,
    fold_dir: Path | None = None,
    exit_mode: str | None = None,
    max_hold_days: int | None = None,
    atr_stop_mult: float | None = None,
) -> dict:
    settings.ensure_dirs()
    master = load_master()
    top_n = top_n or settings.TOP_N
    hold_days = hold_days or settings.HOLD_DAYS
    max_hold_days = max_hold_days or settings.MAX_HOLD_DAYS
    atr_stop_mult = atr_stop_mult if atr_stop_mult is not None else settings.ATR_STOP_MULT
    exit_mode = (exit_mode or settings.EXIT_MODE).lower()
    capital = capital or settings.INITIAL_CAPITAL
    costs = CostModel()
    rt_cost = costs.round_trip_cost_frac()

    if exit_mode not in {"rank_atr", "fixed_hold"}:
        raise ValueError(f"Unknown exit_mode={exit_mode!r}; use rank_atr or fixed_hold")

    start_ts = pd.Timestamp(start) if start else master["date"].min()
    end_ts = pd.Timestamp(end) if end else master["date"].max()

    if "Close" not in master.columns:
        raise ValueError("master.parquet must retain Close for backtest")

    close_panel = master.pivot_table(index="date", columns="ticker", values="Close", aggfunc="last").sort_index()
    atr_panel = None
    if exit_mode == "rank_atr":
        if settings.ATR_COL not in master.columns:
            raise ValueError(f"master missing {settings.ATR_COL} required for ATR stop")
        atr_panel = master.pivot_table(
            index="date", columns="ticker", values=settings.ATR_COL, aggfunc="last"
        ).sort_index()

    nifty_path = raw_index_path(settings.NIFTY_TICKER)
    nifty = pd.read_parquet(nifty_path)
    nifty.index = pd.to_datetime(nifty.index)
    nifty_close = nifty["Close"].sort_index()

    rebals = _rebalance_dates(master, start_ts, end_ts)
    rebal_set = set(rebals)
    trades: list[dict] = []
    equity_rows: list[dict] = []
    cash = capital
    positions: dict[str, dict] = {}
    cost_drag = 0.0
    exit_counts = {"atr_stop": 0, "rank_drop": 0, "max_hold": 0, "fixed_hold": 0, "end": 0}

    all_dates = close_panel.index[(close_panel.index >= start_ts) & (close_panel.index <= end_ts)]

    def _close_position(ticker: str, dt: pd.Timestamp, reason: str) -> None:
        nonlocal cash, cost_drag
        px = _px(close_panel, dt, ticker)
        if px is None or ticker not in positions:
            return
        pos = positions.pop(ticker)
        proceeds = pos["shares"] * px
        cost = proceeds * (costs.brokerage_bps + costs.slippage_bps + costs.stt_bps) / 1e4
        cash += proceeds - cost
        pnl = proceeds - pos["shares"] * pos["entry_price"]
        cost_drag += cost + pos["entry_cost"]
        exit_counts[reason] = exit_counts.get(reason, 0) + 1
        trades.append(
            {
                "ticker": ticker,
                "entry_date": pos["entry_date"],
                "exit_date": dt,
                "entry_price": pos["entry_price"],
                "exit_price": px,
                "pnl": pnl - cost - pos["entry_cost"],
                "gross_pnl": pnl,
                "hold_days": (dt - pos["entry_date"]).days,
                "exit_reason": reason,
            }
        )

    def _open_position(ticker: str, dt: pd.Timestamp, alloc: float) -> bool:
        nonlocal cash
        px = _px(close_panel, dt, ticker)
        if px is None or px <= 0 or alloc <= 0:
            return False
        atr_norm = _px(atr_panel, dt, ticker) if atr_panel is not None else None
        if atr_norm is None or not np.isfinite(atr_norm) or atr_norm <= 0:
            atr_norm = 0.02  # fallback ~2% if ATR missing
        shares = alloc / px
        entry_cost = alloc * (costs.brokerage_bps + costs.slippage_bps) / 1e4
        cash -= alloc + entry_cost
        stop_price = px * (1.0 - atr_stop_mult * float(atr_norm))
        positions[ticker] = {
            "shares": shares,
            "entry_date": dt,
            "entry_price": px,
            "entry_cost": entry_cost,
            "stop_price": stop_price,
            "atr_norm": float(atr_norm),
        }
        return True

    for dt in all_dates:
        # ---- daily exits ----
        if exit_mode == "fixed_hold":
            for t in list(positions):
                if (dt - positions[t]["entry_date"]).days >= hold_days:
                    _close_position(t, dt, "fixed_hold")
        else:
            # ATR stop (checked every day)
            for t in list(positions):
                px = _px(close_panel, dt, t)
                if px is None:
                    continue
                if px <= positions[t]["stop_price"]:
                    _close_position(t, dt, "atr_stop")
            # Max hold force-exit
            for t in list(positions):
                if (dt - positions[t]["entry_date"]).days >= max_hold_days:
                    _close_position(t, dt, "max_hold")

        # ---- weekly rebalance ----
        if dt in rebal_set:
            try:
                ranking = predict_date(dt, master_df=master, fold_dir=fold_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("no preds on %s: %s", dt.date(), exc)
                ranking = pd.DataFrame()

            if not ranking.empty:
                wanted = ranking.head(top_n)["ticker"].tolist()
                wanted_set = set(wanted)

                if exit_mode == "rank_atr":
                    # Drop names that fell out of top-N
                    for t in list(positions):
                        if t not in wanted_set:
                            _close_position(t, dt, "rank_drop")

                # Fill up to top_n with highest-ranked names not already held
                open_slots = top_n - len(positions)
                for t in wanted:
                    if open_slots <= 0:
                        break
                    if t in positions:
                        continue
                    # equal-weight remaining cash across open slots
                    alloc = cash / max(open_slots, 1)
                    if _open_position(t, dt, alloc):
                        open_slots -= 1

        # Mark-to-market
        mtm = cash
        for t, p in positions.items():
            px = _px(close_panel, dt, t)
            if px is not None:
                mtm += p["shares"] * px
        equity_rows.append({"date": dt, "equity": mtm, "cash": cash, "n_positions": len(positions)})

    # Flatten remaining positions at last date
    if len(all_dates) and positions:
        last = all_dates[-1]
        for t in list(positions):
            _close_position(t, last, "end")

    equity = pd.DataFrame(equity_rows).set_index("date")
    trades_df = pd.DataFrame(trades)

    n = nifty_close.reindex(equity.index).ffill()
    bench = (n / n.iloc[0]) * capital if len(equity) and n.notna().any() else pd.Series(dtype=float)

    port_ret = equity["equity"].pct_change().fillna(0.0) if len(equity) else pd.Series(dtype=float)
    bench_ret = bench.pct_change().fillna(0.0) if len(bench) else pd.Series(dtype=float)

    def _cagr(series: pd.Series) -> float:
        if len(series) < 2 or series.iloc[0] <= 0:
            return float("nan")
        years = (series.index[-1] - series.index[0]).days / 365.25
        if years <= 0:
            return float("nan")
        return float((series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1)

    excess = port_ret - bench_ret.reindex(port_ret.index).fillna(0.0)
    metrics = {
        "exit_mode": exit_mode,
        "start": str(equity.index[0].date()) if len(equity) else None,
        "end": str(equity.index[-1].date()) if len(equity) else None,
        "final_equity": float(equity["equity"].iloc[-1]) if len(equity) else None,
        "total_return": float(equity["equity"].iloc[-1] / capital - 1) if len(equity) else None,
        "cagr": _cagr(equity["equity"]) if len(equity) else float("nan"),
        "benchmark_cagr": _cagr(bench) if len(bench) else float("nan"),
        "sharpe": float(port_ret.mean() / port_ret.std() * np.sqrt(252)) if len(port_ret) and port_ret.std() > 0 else float("nan"),
        "max_drawdown": float((equity["equity"] / equity["equity"].cummax() - 1).min()) if len(equity) else None,
        "information_ratio": float(excess.mean() / excess.std() * np.sqrt(252)) if len(excess) and excess.std() > 0 else float("nan"),
        "n_trades": int(len(trades_df)),
        "win_rate": float((trades_df["pnl"] > 0).mean()) if len(trades_df) else float("nan"),
        "avg_win": float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].mean()) if len(trades_df) else float("nan"),
        "avg_loss": float(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].mean()) if len(trades_df) else float("nan"),
        "avg_hold_days": float(trades_df["hold_days"].mean()) if len(trades_df) and "hold_days" in trades_df else float("nan"),
        "exit_counts": exit_counts,
        "cost_drag": float(cost_drag),
        "round_trip_cost_frac": rt_cost,
        "top_n": top_n,
        "hold_days": hold_days if exit_mode == "fixed_hold" else None,
        "max_hold_days": max_hold_days if exit_mode == "rank_atr" else None,
        "atr_stop_mult": atr_stop_mult if exit_mode == "rank_atr" else None,
    }

    settings.BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    suffix = exit_mode
    equity.to_csv(settings.BACKTEST_DIR / f"equity_curve_{suffix}.csv")
    equity.to_csv(settings.BACKTEST_DIR / "equity_curve.csv")  # latest convenience copy
    if len(trades_df):
        trades_df.to_csv(settings.BACKTEST_DIR / f"trades_{suffix}.csv", index=False)
        trades_df.to_csv(settings.BACKTEST_DIR / "trades.csv", index=False)
    save_json(metrics, settings.BACKTEST_DIR / f"metrics_{suffix}.json")
    save_json(metrics, settings.BACKTEST_DIR / "metrics.json")
    logger.info("backtest metrics: %s", metrics)
    return {"metrics": metrics, "equity": equity, "trades": trades_df}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_backtest()
