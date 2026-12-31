"""Event-driven daily backtest with next-open execution.

Signal after close[t]; orders fill at the next session's open.

Each session runs in this order:
  1. open      pending sells, then pending buys
  2. intraday  ATR stops (gap below the stop fills at the open)
  3. close     time exits (planned in advance, so a closing order is realistic)
  4. mark      value positions, reconcile cash
  5. signal    on rebalance days, rank and queue orders for the next open

Exit modes:
  rank_atr    sell when rank > exit_rank; ATR stop; optional max hold
  fixed_hold  sell at the close of session `hold_sessions` (matches the label)

Missing bars: a stock without a bar cannot trade. Sells wait for its next bar,
buys are cancelled, and the position is marked at its last close. After
max_stale_sessions the run fails, unless stale_policy="write_off".

Locked bars: High == Low below the previous close blocks sells, and above it
blocks buys. This is a proxy for circuit limits, which daily bars do not show.

Limitation: prices are dividend/split-adjusted, so historical share counts and
whole-share rounding are approximate.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import settings
from src.costs import CostModel
from src.predict import predict_date
from src.train import load_master
from src.utils import check_reserved, load_calendar, raw_index_path, save_json

logger = logging.getLogger(__name__)

Ranker = Callable[[pd.Timestamp], pd.DataFrame]


class AccountingError(RuntimeError):
    """Cash or equity does not reconcile: the results cannot be trusted."""


class PriceDataError(RuntimeError):
    """Price data is missing or invalid in a way the simulator must not guess at."""


def rebalance_dates(calendar: pd.DatetimeIndex, freq: str) -> set[pd.Timestamp]:
    """Last session of each week ("W-FRI") or month ("M"); skips an unfinished last period."""
    if freq not in {"W-FRI", "M"}:
        raise ValueError(f"unknown rebalance frequency {freq!r}; use W-FRI or M")
    s = pd.Series(calendar, index=calendar)
    out = [pd.Timestamp(d) for d in s.groupby(calendar.to_period(freq)).max()]
    last = calendar[-1]
    finished = last.weekday() == 4 if freq == "W-FRI" else last == last + pd.offsets.BMonthEnd(0)
    return set(out if finished else out[:-1])


def check_ranking(ranking: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    if ranking is None or ranking.empty:
        raise ValueError(f"empty ranking on {date.date()}")
    if ranking["ticker"].duplicated().any():
        raise ValueError(f"duplicate tickers in the ranking on {date.date()}")
    if not np.isfinite(ranking["rank"].astype(float)).all():
        raise ValueError(f"non-finite ranks on {date.date()}")
    return ranking.sort_values("rank")


class Simulator:
    """Positions, cash and fills. `panels`: date x ticker Open/High/Low/Close/ATR%."""

    def __init__(
        self,
        panels: dict[str, pd.DataFrame],
        capital: float,
        costs: CostModel,
        *,
        top_n: int,
        exit_mode: str,
        hold_sessions: int,
        max_hold_sessions: int,
        exit_rank: int,
        atr_stop_mult: float,
        max_stale: int,
        stale_policy: str,
    ) -> None:
        if exit_mode not in {"rank_atr", "fixed_hold"}:
            raise ValueError(f"Unknown exit_mode={exit_mode!r}; use rank_atr or fixed_hold")
        if stale_policy not in {"error", "write_off"}:
            raise ValueError(f"Unknown stale_policy={stale_policy!r}; use error or write_off")
        if capital <= 0 or top_n < 1:
            raise ValueError("capital and top_n must be positive")
        if exit_mode == "rank_atr" and exit_rank < top_n:
            raise ValueError("exit_rank must be >= top_n, or new buys are sold at once")
        if exit_mode == "fixed_hold" and hold_sessions < 1:
            raise ValueError("hold_sessions must be at least 1")

        self.sessions = panels["Close"].index
        self.col = {t: j for j, t in enumerate(panels["Close"].columns)}
        self.px = {k: v.to_numpy(dtype=float) for k, v in panels.items()}
        self.last_close = panels["Close"].ffill().to_numpy(dtype=float)
        self._check_prices()

        self.capital = self.cash = float(capital)
        self.costs = costs
        self.top_n = top_n
        self.exit_mode = exit_mode
        self.time_limit = hold_sessions if exit_mode == "fixed_hold" else max_hold_sessions
        self.exit_rank = exit_rank
        self.atr_mult = atr_stop_mult if exit_mode == "rank_atr" else 0.0
        self.max_stale = max_stale
        self.stale_policy = stale_policy

        self.positions: dict[str, dict] = {}
        self.pending_sells: dict[str, str] = {}
        self.pending_buys: list[tuple[str, float]] = []  # ticker, ATR in rupees
        self.trades: list[dict] = []
        self.events: Counter = Counter()
        self.traded_value = 0.0

    # ---- prices ----
    def _check_prices(self) -> None:
        o, h, l, c = (self.px[k] for k in ("Open", "High", "Low", "Close"))
        bar = np.isfinite(c)
        with np.errstate(invalid="ignore"):
            partial = bar & ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l))
            orphan = ~bar & (np.isfinite(o) | np.isfinite(h) | np.isfinite(l))
            tol = 1e-6 * np.abs(c)
            wrong = bar & (
                (l <= 0) | (h + tol < np.maximum(o, c)) | (l - tol > np.minimum(o, c))
            )
        bad = np.argwhere(partial | orphan | wrong)
        if len(bad):
            names = list(self.col)
            shown = [f"{names[j]} {self.sessions[i].date()}" for i, j in bad[:5]]
            raise PriceDataError(f"{len(bad)} invalid OHLC bars, e.g. {shown}")

    def _p(self, field: str, i: int, t: str) -> float:
        return float(self.px[field][i, self.col[t]])

    def _has_bar(self, i: int, t: str) -> bool:
        return math.isfinite(self._p("Close", i, t))

    def _locked(self, i: int, t: str, side: str) -> bool:
        if i == 0 or self._p("High", i, t) != self._p("Low", i, t):
            return False
        prev, now = float(self.last_close[i - 1, self.col[t]]), self._p("Close", i, t)
        return now < prev if side == "sell" else now > prev

    def _can_trade(self, i: int, t: str, side: str) -> bool:
        return self._has_bar(i, t) and not self._locked(i, t, side)

    # ---- fills ----
    def _sell(self, i: int, t: str, price: float, reason: str) -> None:
        pos = self.positions.pop(t)
        self.pending_sells.pop(t, None)
        fill = price * max(0.0, 1 - self.costs.slippage)
        value = fill * pos["shares"]
        # A write-off is not an order, so it carries no charges
        fee = 0.0 if reason == "write_off" else self.costs.charges("sell", value, self.sessions[i])
        self.cash += value - fee
        self.traded_value += value
        gross = (price - pos["raw_entry"]) * pos["shares"]
        net = value - fee - pos["outlay"]
        self.trades.append(
            {
                "ticker": t,
                "entry_date": self.sessions[pos["i"]],
                "exit_date": self.sessions[i],
                "shares": pos["shares"],
                "entry_price": pos["entry_price"],
                "exit_price": fill,
                "gross_pnl": gross,  # before slippage and charges
                "cost": gross - net,
                "pnl": net,
                "hold_days": i - pos["i"] + 1,  # sessions, entry session = 1
                "exit_reason": reason,
            }
        )

    def _buy(self, i: int, t: str, atr: float, budget: float) -> None:
        raw = self._p("Open", i, t)
        fill = raw * (1 + self.costs.slippage)
        date = self.sessions[i]

        def outlay(n: int) -> float:
            return n * fill + self.costs.charges("buy", n * fill, date)

        shares = max(0, math.floor(budget / fill))
        while shares and outlay(shares) > budget:
            shares -= 1
        if shares == 0:
            self.events["buy_unaffordable"] += 1
            return
        cost = outlay(shares)
        self.cash -= cost
        self.traded_value += shares * fill
        self.positions[t] = {
            "shares": shares,
            "i": i,
            "raw_entry": raw,
            "entry_price": fill,
            "outlay": cost,
            "stop": fill - self.atr_mult * atr if self.atr_mult > 0 else -math.inf,
            "stale": 0,
        }

    # ---- session steps ----
    def at_open(self, i: int) -> None:
        for t, reason in list(self.pending_sells.items()):
            if self._can_trade(i, t, "sell"):
                self._sell(i, t, self._p("Open", i, t), reason)
            else:
                self.events["sell_deferred"] += 1

        buys, self.pending_buys = self.pending_buys, []
        if not buys:
            return
        # Known at the open: today's opens, else the last close
        equity = self.cash
        for t, pos in self.positions.items():
            px = self._p("Open", i, t) if self._has_bar(i, t) else self.last_close[i, self.col[t]]
            equity += pos["shares"] * px
        for t, atr in buys:
            if len(self.positions) >= self.top_n:
                self.events["buy_no_slot"] += 1
            elif not self._can_trade(i, t, "buy"):
                self.events["buy_cancelled_untradable"] += 1
            else:
                self._buy(i, t, atr, min(equity / self.top_n, self.cash))

    def stops(self, i: int) -> None:
        for t, pos in list(self.positions.items()):
            if not self._has_bar(i, t) or self._p("Low", i, t) > pos["stop"]:
                continue
            if self._locked(i, t, "sell"):
                self.pending_sells[t] = "atr_stop"
                self.events["sell_deferred"] += 1
            else:
                self._sell(i, t, min(self._p("Open", i, t), pos["stop"]), "atr_stop")

    def time_exits(self, i: int) -> None:
        if self.time_limit <= 0:
            return
        reason = "fixed_hold" if self.exit_mode == "fixed_hold" else "max_hold"
        for t, pos in list(self.positions.items()):
            if i - pos["i"] + 1 < self.time_limit or t in self.pending_sells:
                continue
            if self._can_trade(i, t, "sell"):
                self._sell(i, t, self._p("Close", i, t), reason)
            else:
                self.pending_sells[t] = reason
                self.events["sell_deferred"] += 1

    def mark(self, i: int) -> dict:
        for t, pos in list(self.positions.items()):
            if self._has_bar(i, t):
                pos["stale"] = 0
                continue
            pos["stale"] += 1
            self.events["stale_marks"] += 1
            if pos["stale"] > self.max_stale:
                if self.stale_policy == "error":
                    raise PriceDataError(
                        f"{t} held with no price for {pos['stale']} sessions at "
                        f"{self.sessions[i].date()}. Add its terminal return, or choose "
                        "stale_policy='write_off' explicitly."
                    )
                self._sell(i, t, 0.0, "write_off")

        held = sum(
            p["shares"] * float(self.last_close[i, self.col[t]]) for t, p in self.positions.items()
        )
        equity = self.cash + held
        self.reconcile(i, equity)
        return {
            "date": self.sessions[i],
            "equity": equity,
            "cash": self.cash,
            "n_positions": len(self.positions),
            "exposure": held / equity if equity > 0 else 0.0,
        }

    def reconcile(self, i: int, equity: float) -> None:
        """Cash must equal capital + realised P&L - cost of open positions."""
        expected = (
            self.capital
            + sum(t["pnl"] for t in self.trades)
            - sum(p["outlay"] for p in self.positions.values())
        )
        tol = 1e-6 * max(1.0, self.capital, abs(equity))
        day = self.sessions[i].date()
        if not math.isfinite(equity):
            raise AccountingError(f"{day}: equity is {equity}")
        if self.cash < -tol:
            raise AccountingError(f"{day}: negative cash {self.cash:.4f}")
        if abs(self.cash - expected) > tol:
            raise AccountingError(f"{day}: cash {self.cash:.4f} != expected {expected:.4f}")

    def signal(self, i: int, ranking: pd.DataFrame) -> None:
        ranking = check_ranking(ranking, self.sessions[i])
        ranks = dict(zip(ranking["ticker"], ranking["rank"]))
        if self.exit_mode == "rank_atr":
            for t in self.positions:
                if t not in ranks:
                    self.pending_sells.setdefault(t, "unranked")
                elif ranks[t] > self.exit_rank:
                    self.pending_sells.setdefault(t, "rank_drop")

        slots = self.top_n - len(self.positions) + len(self.pending_sells)
        for t in ranking["ticker"].head(self.top_n):
            if len(self.pending_buys) >= slots:
                break
            if t in self.positions:
                continue
            if t not in self.col or not self._has_bar(i, t):
                raise PriceDataError(f"{t} is ranked on {self.sessions[i].date()} but has no bar")
            atr = self._p("ATR", i, t) * self._p("Close", i, t)
            if self.atr_mult > 0 and not (math.isfinite(atr) and atr > 0):
                raise PriceDataError(f"{t} has no usable ATR on {self.sessions[i].date()}")
            self.pending_buys.append((t, atr))

    def liquidate(self, i: int) -> None:
        """Sell everything at the final (or last known) close, with all exit costs."""
        for t in list(self.positions):
            if not self._can_trade(i, t, "sell"):
                self.events["end_exit_not_tradable"] += 1
            self._sell(i, t, float(self.last_close[i, self.col[t]]), "end")

    def run(self, rebalances: set[pd.Timestamp], ranker: Ranker) -> pd.DataFrame:
        rows = []
        last = len(self.sessions) - 1
        for i, date in enumerate(self.sessions):
            self.at_open(i)
            self.stops(i)
            self.time_exits(i)
            rows.append(self.mark(i))
            if i < last and date in rebalances:
                self.signal(i, ranker(date))
        # The last row's exposure is from before this forced sale
        self.liquidate(last)
        self.reconcile(last, self.cash)
        rows[-1].update(equity=self.cash, cash=self.cash, n_positions=0)
        return pd.DataFrame(rows).set_index("date")


def build_panels(master: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    if master.duplicated(["date", "ticker"]).any():
        raise PriceDataError("master has duplicate (date, ticker) rows")
    fields = {"Open": "Open", "High": "High", "Low": "Low", "Close": "Close", "ATR": settings.ATR_COL}
    rows = master[master["date"].isin(sessions)]
    return {
        name: rows.pivot(index="date", columns="ticker", values=col).reindex(sessions)
        for name, col in fields.items()
    }


def _load_benchmark(sessions: pd.DatetimeIndex) -> pd.Series:
    nifty = pd.read_parquet(raw_index_path(settings.NIFTY_TICKER))["Close"]
    nifty.index = pd.to_datetime(nifty.index)
    bench = nifty.sort_index().reindex(sessions)
    n_missing = int(bench.isna().sum())
    if pd.isna(bench.iloc[0]) or pd.isna(bench.iloc[-1]) or n_missing > 0.05 * len(bench):
        raise PriceDataError(f"benchmark is missing {n_missing} sessions or an endpoint")
    return bench.ffill()


def _stats(equity: pd.Series, start_value: float) -> tuple[pd.Series, float]:
    returns = equity / equity.shift(1).fillna(start_value) - 1
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    growth = equity.iloc[-1] / start_value
    cagr = float(growth ** (1 / years) - 1) if years > 0 and growth > 0 else float("nan")
    return returns, cagr


def _annual_ratio(returns: pd.Series) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan")


def run_backtest(
    start: str | None = None,
    end: str | None = None,
    top_n: int | None = None,
    hold_sessions: int | None = None,
    capital: float | None = None,
    fold_dir: Path | None = None,
    exit_mode: str | None = None,
    max_hold_sessions: int | None = None,
    atr_stop_mult: float | None = None,
    exit_rank: int | None = None,
    rebalance: str | None = None,
    cost_multiplier: float = 1.0,
    cost_mode: str | None = None,
    stale_policy: str | None = None,
    ranker: Ranker | None = None,
    master: pd.DataFrame | None = None,
    allow_reserved: bool = False,
) -> dict:
    """
    Backtest the model, or any `ranker(date) -> DataFrame[ticker, rank]`.

    With no `end`, stops before the reserved holdout. Ranking, price and
    accounting problems raise; they never turn into an empty portfolio.
    """

    def pick(value, default):
        return default if value is None else value

    settings.ensure_dirs()
    master = load_master() if master is None else master
    calendar = load_calendar()
    start_ts = pd.Timestamp(start) if start else master["date"].min()
    if end:
        end_ts = pd.Timestamp(end)
    else:
        end_ts = master["date"].max()
        if not allow_reserved:
            before = pd.Timestamp(settings.RESERVED_HOLDOUT_START) - pd.Timedelta(days=1)
            end_ts = min(end_ts, before)
    sessions = calendar[
        (calendar >= start_ts) & (calendar <= min(end_ts, master["date"].max()))
    ]
    if len(sessions) < 2:
        raise ValueError(f"fewer than 2 sessions between {start_ts.date()} and {end_ts.date()}")
    check_reserved(sessions[-1], "backtest", allow_reserved)

    exit_mode = pick(exit_mode, settings.EXIT_MODE).lower()
    capital = pick(capital, settings.INITIAL_CAPITAL)
    rebalance = pick(rebalance, settings.REBALANCE_FREQ)
    top_n = pick(top_n, settings.TOP_N)
    costs = CostModel(mode=pick(cost_mode, settings.COST_MODE), multiplier=cost_multiplier)
    params = {
        "top_n": top_n,
        "exit_mode": exit_mode,
        "hold_sessions": pick(hold_sessions, settings.HOLD_SESSIONS),
        "max_hold_sessions": pick(max_hold_sessions, settings.MAX_HOLD_SESSIONS),
        "exit_rank": pick(exit_rank, max(settings.EXIT_RANK, top_n)),
        "atr_stop_mult": pick(atr_stop_mult, settings.ATR_STOP_MULT),
        "max_stale": settings.MAX_STALE_SESSIONS,
        "stale_policy": pick(stale_policy, settings.STALE_POLICY),
    }
    bench = _load_benchmark(sessions)
    sim = Simulator(build_panels(master, sessions), capital, costs, **params)

    if ranker is None:

        def ranker(date: pd.Timestamp) -> pd.DataFrame:
            return predict_date(date, master_df=master, fold_dir=fold_dir)

    equity = sim.run(rebalance_dates(calendar, rebalance), ranker)
    trades = pd.DataFrame(sim.trades)

    port_ret, cagr = _stats(equity["equity"], capital)
    bench_ret, bench_cagr = _stats(bench, bench.iloc[0])
    peak = equity["equity"].cummax().clip(lower=capital)
    final = float(equity["equity"].iloc[-1])
    has = len(trades) > 0
    wins = trades.loc[trades["pnl"] > 0, "pnl"] if has else pd.Series(dtype=float)
    losses = trades.loc[trades["pnl"] <= 0, "pnl"] if has else pd.Series(dtype=float)
    counts = Counter(trades["exit_reason"]) if has else Counter()
    reasons = "atr_stop rank_drop unranked max_hold fixed_hold write_off end".split()

    metrics = {
        "warning": "SURVIVORSHIP-BIASED universe: engineering check, not evidence of an edge",
        "start": str(sessions[0].date()),
        "end": str(sessions[-1].date()),
        "capital": float(capital),
        "final_equity": final,
        "total_return": final / capital - 1,
        "cagr": cagr,
        "benchmark": "Nifty 50 price index (excludes dividends; not TRI)",
        "benchmark_return": float(bench.iloc[-1] / bench.iloc[0] - 1),
        "benchmark_cagr": bench_cagr,
        "sharpe": _annual_ratio(port_ret),
        "information_ratio": _annual_ratio(port_ret - bench_ret),
        "max_drawdown": float((equity["equity"] / peak - 1).min()),
        "n_trades": len(trades),
        "win_rate": len(wins) / len(trades) if has else float("nan"),
        "avg_win": float(wins.mean()),
        "avg_loss": float(losses.mean()),
        "avg_hold_days": float(trades["hold_days"].mean()) if has else float("nan"),
        "hold_unit": "sessions",
        "avg_exposure": float(equity["exposure"].mean()),
        # (buys + sells) / 2, per year, relative to average equity
        "annual_turnover": sim.traded_value / 2 / equity["equity"].mean() * 252 / len(sessions),
        "gross_pnl": float(trades["gross_pnl"].sum()) if has else 0.0,
        "cost_drag": float(trades["cost"].sum()) if has else 0.0,
        "exit_counts": {r: counts.get(r, 0) for r in reasons},
        "events": dict(sim.events),
        "rebalance": rebalance,
        "cost_mode": costs.mode,
        "cost_multiplier": cost_multiplier,
        "slippage_bps": costs.slippage_bps,
        "broker": costs.broker,
        **params,
    }

    name = f"{exit_mode}_{rebalance}_cap{capital:.0f}_cost{cost_multiplier:g}x"
    out = settings.BACKTEST_DIR
    for suffix in (f"_{name}", f"_{exit_mode}", ""):  # full name, then latest copies
        equity.to_csv(out / f"equity_curve{suffix}.csv")
        trades.to_csv(out / f"trades{suffix}.csv", index=False)
        save_json(metrics, out / f"metrics{suffix}.json")
    logger.info("backtest metrics: %s", metrics)
    return {"metrics": metrics, "equity": equity, "trades": trades}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_backtest()
