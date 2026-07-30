"""Leakage-safe helpers: PIT Nifty membership, expanding HMM regime, multi-ticker portfolio engine."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Point-in-time universe
# ---------------------------------------------------------------------------

def load_membership_table(path: Path) -> pd.DataFrame:
    """Load ticker membership intervals: [member_from, member_to); NaT end = open-ended."""
    if not path.exists():
        raise FileNotFoundError(f"Membership file missing: {path}")
    m = pd.read_csv(path, comment="#")
    m["ticker"] = m["ticker"].astype(str).str.strip()
    m["member_from"] = pd.to_datetime(m["member_from"])
    m["member_to"] = pd.to_datetime(m["member_to"], errors="coerce")
    return m.dropna(subset=["ticker", "member_from"]).reset_index(drop=True)


def load_point_in_time_universe(
    asof: pd.Timestamp | str,
    membership: pd.DataFrame,
) -> list[str]:
    """Constituents as of `asof` — never apply today's list backward."""
    asof = pd.Timestamp(asof).normalize()
    active = membership[
        (membership["member_from"] <= asof)
        & (membership["member_to"].isna() | (membership["member_to"] > asof))
    ]
    return sorted(active["ticker"].unique().tolist())


def tickers_overlapping_range(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    membership: pd.DataFrame,
) -> list[str]:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    overlap = membership[
        (membership["member_from"] <= end_ts)
        & (membership["member_to"].isna() | (membership["member_to"] > start_ts))
    ]
    return sorted(overlap["ticker"].unique().tolist())


# ---------------------------------------------------------------------------
# Expanding-window 2-state Gaussian HMM (pure numpy — no hmmlearn)
# ---------------------------------------------------------------------------

def _normalize_rows(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = a.sum(axis=1, keepdims=True)
    return a / np.maximum(s, eps)


def _gaussian_logpdf(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """x (T,D), mean/var (K,D) → log lik (T,K)."""
    # broadcast: (T,1,D) vs (1,K,D)
    diff = x[:, None, :] - mean[None, :, :]
    var = np.maximum(var, 1e-6)
    log_det = np.sum(np.log(2 * np.pi * var), axis=1)  # (K,)
    quad = np.sum(diff ** 2 / var[None, :, :], axis=2)  # (T,K)
    return -0.5 * (log_det[None, :] + quad)


def fit_gaussian_hmm(
    x: np.ndarray,
    n_states: int = 2,
    n_iter: int = 20,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Baum–Welch for diagonal-covariance Gaussian HMM.
    Returns start_prob (K,), trans (K,K), means (K,D), vars (K,D).
    """
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    T, D = x.shape
    K = n_states

    # k-means-ish init via quantiles of first feature
    order = np.argsort(x[:, 0])
    cuts = np.array_split(order, K)
    means = np.vstack([x[c].mean(axis=0) if len(c) else x.mean(axis=0) for c in cuts])
    vars_ = np.vstack([x[c].var(axis=0) + 1e-3 if len(c) else np.ones(D) for c in cuts])
    start = np.ones(K) / K
    trans = np.full((K, K), 1.0 / K)

    for _ in range(n_iter):
        log_emit = _gaussian_logpdf(x, means, vars_)  # (T,K)
        # Forward
        log_alpha = np.empty((T, K))
        log_alpha[0] = np.log(start + 1e-12) + log_emit[0]
        for t in range(1, T):
            log_alpha[t] = log_emit[t] + np.logaddexp.reduce(
                log_alpha[t - 1][:, None] + np.log(trans + 1e-12), axis=0
            )
        # Backward
        log_beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            log_beta[t] = np.logaddexp.reduce(
                np.log(trans + 1e-12) + log_emit[t + 1] + log_beta[t + 1], axis=1
            )
        # Gamma / Xi
        log_gamma = log_alpha + log_beta
        log_gamma -= np.logaddexp.reduce(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)

        log_xi = (
            log_alpha[:-1, :, None]
            + np.log(trans + 1e-12)[None, :, :]
            + log_emit[1:][:, None, :]
            + log_beta[1:][:, None, :]
        )
        log_xi -= np.logaddexp.reduce(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
        xi = np.exp(log_xi)

        start = gamma[0] / gamma[0].sum()
        trans = _normalize_rows(xi.sum(axis=0))
        means = (gamma.T @ x) / np.maximum(gamma.sum(axis=0)[:, None], 1e-12)
        vars_ = np.maximum(
            (gamma.T @ (x ** 2)) / np.maximum(gamma.sum(axis=0)[:, None], 1e-12) - means ** 2,
            1e-4,
        )
    return start, trans, means, vars_


def viterbi(
    x: np.ndarray,
    start: np.ndarray,
    trans: np.ndarray,
    means: np.ndarray,
    vars_: np.ndarray,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    T, K = len(x), len(start)
    log_emit = _gaussian_logpdf(x, means, vars_)
    log_delta = np.empty((T, K))
    psi = np.empty((T, K), dtype=int)
    log_delta[0] = np.log(start + 1e-12) + log_emit[0]
    psi[0] = 0
    for t in range(1, T):
        scored = log_delta[t - 1][:, None] + np.log(trans + 1e-12)
        psi[t] = np.argmax(scored, axis=0)
        log_delta[t] = scored.max(axis=0) + log_emit[t]
    states = np.empty(T, dtype=int)
    states[-1] = int(np.argmax(log_delta[-1]))
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]
    return states


def walk_forward_regime(
    df: pd.DataFrame,
    min_train: int = 60,
    refit_every: int = 20,
    n_states: int = 2,
    rng: np.random.Generator | None = None,
) -> pd.Series:
    """
    Expanding-window Gaussian HMM on [return, rolling_vol].
    Refit only on data ≤ t; labels mapped to {-1, +1} by state mean return.
    Never fits on the full series then applies backward.
    """
    rng = rng or np.random.default_rng(42)
    close = df["close"].astype(float)
    ret = close.pct_change()
    vol = ret.rolling(10, min_periods=5).std()
    feat = pd.concat([ret, vol], axis=1).to_numpy(dtype=float)

    labels = np.zeros(len(df), dtype=int)
    model = None
    last_fit = -1

    for i in range(len(df)):
        if i < min_train:
            labels[i] = 0
            continue
        # train window: rows [0, i) — label for bar i uses only past + current emit via predict on [:i+1]
        if model is None or (i - last_fit) >= refit_every:
            train = feat[:i]
            mask = np.isfinite(train).all(axis=1)
            train = train[mask]
            if len(train) < min_train // 2:
                labels[i] = 0
                continue
            start, trans, means, vars_ = fit_gaussian_hmm(
                train, n_states=n_states, n_iter=15, rng=rng
            )
            model = (start, trans, means, vars_)
            last_fit = i

        start, trans, means, vars_ = model
        window = feat[: i + 1]
        ok = np.isfinite(window).all(axis=1)
        if ok.sum() < 10:
            labels[i] = 0
            continue
        # fit finite rows only for viterbi path; map last state
        states = viterbi(window[ok], start, trans, means, vars_)
        # Map state → sign by emission mean of return dimension
        state_sign = {k: (1 if means[k, 0] >= 0 else -1) for k in range(n_states)}
        labels[i] = state_sign[int(states[-1])]

    return pd.Series(labels, index=df.index, name="regime")


# ---------------------------------------------------------------------------
# Multi-ticker event-driven portfolio
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    ticker: str
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    side: str
    exec_price: float
    shares: float
    gross_notional: float
    costs: float
    signal_value: int
    notes: str = ""


def execution_costs(
    notional: float,
    side: str,
    atr: float,
    price: float,
    brokerage_bps: float,
    stt_bps: float,
    slippage_atr_frac: float,
) -> float:
    slip = slippage_atr_frac * atr
    slip_cost = abs(slip) * (notional / price) if price else 0.0
    brokerage = notional * brokerage_bps / 1e4
    stt = notional * stt_bps / 1e4 if side == "sell" else 0.0
    return brokerage + stt + slip_cost


def run_portfolio_event_driven(
    prices: dict[str, pd.DataFrame],
    signaled: dict[str, pd.DataFrame],
    membership: pd.DataFrame,
    *,
    capital: float = 1_000_000.0,
    max_positions: int = 5,
    max_adv_frac: float = 0.01,
    brokerage_bps: float = 2.5,
    stt_bps: float = 10.0,
    slippage_atr_frac: float = 0.05,
    benchmark: str | None = None,
    load_universe: Callable = load_point_in_time_universe,
) -> tuple[pd.DataFrame, list[Trade]]:
    """
    Equal-weight long portfolio among PIT-eligible names with signal==1.
    Signals were precomputed causally; execution at next open.
    Position size = equity / max_positions, capped by ADV * max_adv_frac.
    """
    equity_tickers = [t for t in signaled if t != benchmark and t in prices]
    if not equity_tickers:
        return pd.DataFrame(), []

    # Trading calendar: intersection of dates across loaded names (prefer benchmark)
    if benchmark and benchmark in prices:
        calendar = prices[benchmark].index
    else:
        calendar = prices[equity_tickers[0]].index
        for t in equity_tickers[1:]:
            calendar = calendar.intersection(prices[t].index)
    calendar = calendar.sort_values()

    cash = float(capital)
    positions: dict[str, float] = {t: 0.0 for t in equity_tickers}
    last_target: dict[str, int] = {t: 0 for t in equity_tickers}
    pending: dict[str, tuple[int, pd.Timestamp]] | None = None
    trades: list[Trade] = []
    rows = []

    def mark_equity(date: pd.Timestamp) -> float:
        eq = cash
        for t, sh in positions.items():
            if sh and date in prices[t].index:
                eq += sh * float(prices[t].loc[date, "close"])
        return eq

    for i, T in enumerate(calendar):
        # --- execute pending targets at today's open ---
        if pending is not None and i > 0:
            eq_pre = mark_equity(calendar[i - 1])

            def _desired_shares(t: str, target: int) -> float:
                if target != 1:
                    return 0.0
                px = float(prices[t].loc[T, "open"])
                adv = float(prices[t]["volume"].loc[:T].tail(21).iloc[:-1].mean())
                if not np.isfinite(adv) or adv <= 0:
                    adv = float(prices[t].loc[T, "volume"])
                slot = eq_pre / max(max_positions, 1)
                return max(min(slot / px, max_adv_frac * adv), 0.0)

            def _fill(t: str, target: int, sig_date: pd.Timestamp) -> None:
                nonlocal cash
                if T not in prices[t].index:
                    return
                px = float(prices[t].loc[T, "open"])
                atr = float(signaled[t]["atr"].asof(sig_date)) if "atr" in signaled[t] else px * 0.01
                if not np.isfinite(atr) or atr <= 0:
                    atr = px * 0.01
                desired = _desired_shares(t, target)
                delta = desired - positions[t]
                if abs(delta) * px < 1.0:
                    last_target[t] = target
                    return
                side = "buy" if delta > 0 else "sell"
                if side == "buy":
                    delta = min(delta, cash * 0.98 / px)
                    if delta * px < 1.0:
                        return
                notional = abs(delta) * px
                cost = execution_costs(
                    notional, side, atr, px, brokerage_bps, stt_bps, slippage_atr_frac
                )
                if side == "buy":
                    cash -= notional + cost
                else:
                    cash += notional - cost
                positions[t] += delta
                last_target[t] = target
                trades.append(
                    Trade(
                        ticker=t,
                        signal_date=sig_date,
                        execution_date=T,
                        side=side,
                        exec_price=px,
                        shares=abs(delta),
                        gross_notional=notional,
                        costs=cost,
                        signal_value=target,
                    )
                )

            items = list(pending.items())
            for t, (target, sig_date) in items:
                if target == 0:
                    _fill(t, target, sig_date)
            for t, (target, sig_date) in items:
                if target == 1:
                    _fill(t, target, sig_date)
            pending = None

        eq = mark_equity(T)
        rows.append({"date": T, "cash": cash, "equity": eq})

        # --- form next targets only when signal / universe membership changes ---
        universe = set(load_universe(T, membership)) & set(equity_tickers)
        desired_sig: dict[str, int] = {t: 0 for t in equity_tickers}
        longs: list[str] = []
        for t in equity_tickers:
            if t not in universe or T not in signaled[t].index:
                desired_sig[t] = 0
                continue
            sig = int(signaled[t].loc[T, "raw_signal"])
            desired_sig[t] = sig
            if sig == 1:
                longs.append(t)

        if len(longs) > max_positions:
            held = [t for t in longs if last_target[t] == 1 or positions[t] > 0]
            fresh = [t for t in longs if t not in held]
            if fresh and "adx" in signaled[fresh[0]].columns:
                fresh = sorted(
                    fresh,
                    key=lambda t: float(signaled[t].loc[T, "adx"])
                    if np.isfinite(signaled[t].loc[T, "adx"])
                    else 0.0,
                    reverse=True,
                )
            keep = set((held + fresh)[:max_positions])
            for t in longs:
                if t not in keep:
                    desired_sig[t] = 0

        changes = {
            t: (desired_sig[t], T)
            for t in equity_tickers
            if desired_sig[t] != last_target[t]
        }
        pending = changes if changes else None

    return pd.DataFrame(rows).set_index("date"), trades


def generate_ema_adx_signals(
    df: pd.DataFrame,
    *,
    adx_threshold: float = 25.0,
    use_regime: bool = True,
    consecutive_days: int = 1,
) -> pd.DataFrame:
    """
    EMA fast/slow + ADX trend signal at T close.
    use_regime=False isolates the raw EMA/ADX edge from the HMM gate.
    consecutive_days>1 requires the long condition to hold for N days before entry.
    """
    out = df.copy()
    trend_up = out["ema_fast"] > out["ema_slow"]
    strong = out["adx"] > adx_threshold
    long_cond = trend_up & strong
    if use_regime:
        if "regime" not in out.columns:
            raise KeyError("regime column required when use_regime=True")
        long_cond = long_cond & (out["regime"] >= 0)
    if consecutive_days > 1:
        long_cond = long_cond.rolling(consecutive_days, min_periods=consecutive_days).sum() >= consecutive_days
    flat_cond = out["ema_fast"] < out["ema_slow"]
    out["raw_signal"] = 0
    out.loc[long_cond.fillna(False), "raw_signal"] = 1
    out.loc[flat_cond.fillna(False), "raw_signal"] = 0
    return out


def round_trip_pnls(trades: list[Trade]) -> list[dict]:
    """Pair buy→sell per ticker into round-trips with holding days and PnL."""
    open_pos: dict[str, Trade] = {}
    trips: list[dict] = []
    for t in trades:
        if t.side == "buy":
            open_pos[t.ticker] = t
        elif t.side == "sell" and t.ticker in open_pos:
            entry = open_pos.pop(t.ticker)
            hold_days = (pd.Timestamp(t.execution_date) - pd.Timestamp(entry.execution_date)).days
            pnl = (t.exec_price - entry.exec_price) * entry.shares - t.costs - entry.costs
            trips.append({
                "ticker": t.ticker,
                "entry_date": entry.execution_date,
                "exit_date": t.execution_date,
                "hold_days": hold_days,
                "pnl": pnl,
                "entry_px": entry.exec_price,
                "exit_px": t.exec_price,
            })
    return trips


def payoff_and_hold_stats(trades: list[Trade]) -> dict:
    trips = round_trip_pnls(trades)
    if not trips:
        return {
            "n_round_trips": 0,
            "hit_rate": np.nan,
            "avg_win": np.nan,
            "avg_loss": np.nan,
            "payoff_ratio": np.nan,
            "expectancy": np.nan,
            "median_hold_days": np.nan,
            "mean_hold_days": np.nan,
            "pct_hold_lt_10d": np.nan,
            "hold_days": [],
        }
    pnls = [r["pnl"] for r in trips]
    holds = [r["hold_days"] for r in trips]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    avg_win = float(np.mean(wins)) if wins else np.nan
    avg_loss = float(np.mean(losses)) if losses else np.nan
    hit = len(wins) / len(pnls)
    payoff = (avg_win / abs(avg_loss)) if wins and losses and avg_loss != 0 else np.nan
    exp = hit * (avg_win if wins else 0) + (1 - hit) * (avg_loss if losses else 0)
    return {
        "n_round_trips": len(trips),
        "hit_rate": hit,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": float(payoff) if payoff == payoff else np.nan,
        "expectancy": float(exp),
        "median_hold_days": float(np.median(holds)),
        "mean_hold_days": float(np.mean(holds)),
        "pct_hold_lt_10d": float(np.mean([h < 10 for h in holds])),
        "hold_days": holds,
    }


def summarize(
    equity: pd.DataFrame,
    trades: list[Trade],
    initial_capital: float = 1_000_000.0,
) -> dict:
    if equity.empty:
        return {k: np.nan for k in [
            "gross_return", "cost_drag", "net_return", "hit_rate",
            "avg_win", "avg_loss", "num_trades", "max_drawdown", "sharpe_net",
        ]}

    net_return = float(equity["equity"].iloc[-1] / initial_capital - 1.0)
    total_costs = sum(t.costs for t in trades)
    cost_drag = total_costs / initial_capital
    gross_return = net_return + cost_drag

    pay = payoff_and_hold_stats(trades)
    rets = equity["equity"].pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) and rets.std() > 0 else np.nan
    dd = float((equity["equity"] / equity["equity"].cummax() - 1.0).min())

    return {
        "gross_return": gross_return,
        "cost_drag": cost_drag,
        "net_return": net_return,
        "hit_rate": pay["hit_rate"],
        "avg_win": pay["avg_win"],
        "avg_loss": pay["avg_loss"],
        "payoff_ratio": pay["payoff_ratio"],
        "expectancy": pay["expectancy"],
        "median_hold_days": pay["median_hold_days"],
        "pct_hold_lt_10d": pay["pct_hold_lt_10d"],
        "num_trades": len(trades),
        "max_drawdown": dd,
        "sharpe_net": sharpe,
    }


def trace_trades(
    trades: list[Trade],
    signaled: dict[str, pd.DataFrame],
    n: int = 8,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Sample fills and attach indicator values at signal_date; assert exec > signal."""
    rng = rng or np.random.default_rng(42)
    if not trades:
        return pd.DataFrame()
    sample = trades if len(trades) <= n else [trades[i] for i in rng.choice(len(trades), size=n, replace=False)]
    rows = []
    for t in sample:
        assert t.execution_date > t.signal_date, f"Execution not after signal: {t}"
        row = {
            "ticker": t.ticker,
            "signal_date": t.signal_date,
            "execution_date": t.execution_date,
            "side": t.side,
            "exec_price": t.exec_price,
            "shares": t.shares,
            "costs": t.costs,
            "signal_value": t.signal_value,
        }
        feat = signaled.get(t.ticker)
        if feat is not None and t.signal_date in feat.index:
            s = feat.loc[t.signal_date]
            row.update({
                "ema_fast": s.get("ema_fast"),
                "ema_slow": s.get("ema_slow"),
                "adx": s.get("adx"),
                "regime": s.get("regime"),
                "close_at_signal": s.get("close"),
            })
        rows.append(row)
    return pd.DataFrame(rows)
