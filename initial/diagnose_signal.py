"""
Diagnostic: isolate EMA/ADX from HMM regime; payoff + holding-period analysis;
simple confirmation tightenings (ADX / consecutive days).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib
import leakage_safe

importlib.reload(leakage_safe)
from leakage_safe import (
    generate_ema_adx_signals,
    load_membership_table,
    load_point_in_time_universe,
    payoff_and_hold_stats,
    run_portfolio_event_driven,
    summarize,
    walk_forward_regime,
)

CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
MEMBERSHIP = load_membership_table(ROOT / "data" / "nifty50_membership.csv")
START, END = "2025-01-01", "2026-06-30"
CAPITAL = 1_000_000.0
MAX_POS = 5
RNG = np.random.default_rng(42)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1)


def add_features(df: pd.DataFrame, ema_fast=20, ema_slow=50, adx_period=14, atr_period=14) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=ema_slow, adjust=False).mean()
    tr = true_range(out)
    out["atr"] = tr.ewm(alpha=1 / atr_period, adjust=False, min_periods=atr_period).mean()
    up, down = out["high"].diff(), -out["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = out["atr"]
    plus_di = 100 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / adx_period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / adx_period, adjust=False).mean() / atr
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    out["adx"] = dx.ewm(alpha=1 / adx_period, adjust=False, min_periods=adx_period).mean()
    out["adv"] = out["volume"].rolling(20, min_periods=1).mean()
    return out


def load_prices() -> dict[str, pd.DataFrame]:
    prices = {}
    for p in sorted(CACHE.glob(f"*_{START}_{END}.parquet")):
        t = p.name.replace(f"_{START}_{END}.parquet", "").replace("_NSEI", "^NSEI")
        if t.startswith("^") or t == "NSEI":
            continue
        # cache names use _NSEI for benchmark; equity tickers keep .NS
        ticker = t if t.endswith(".NS") else t
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index)
        if len(df) > 60:
            prices[ticker] = df
    return prices


def build_featured(prices: dict[str, pd.DataFrame], with_hmm: bool) -> dict[str, pd.DataFrame]:
    featured = {}
    regime_cache = OUT / "regimes"
    regime_cache.mkdir(exist_ok=True)
    for t, raw in prices.items():
        feats = add_features(raw)
        if with_hmm:
            rp = regime_cache / f"{t}.parquet"
            if rp.exists():
                reg = pd.read_parquet(rp)["regime"]
                reg.index = pd.to_datetime(reg.index)
                feats["regime"] = reg.reindex(feats.index).fillna(0).astype(int)
            else:
                print(f"  HMM {t} ...", flush=True)
                feats["regime"] = walk_forward_regime(
                    feats, min_train=60, refit_every=20, n_states=2, rng=RNG
                )
                feats[["regime"]].to_parquet(rp)
        else:
            feats["regime"] = 1  # unused when use_regime=False
        featured[t] = feats
    return featured


def run_variant(
    featured: dict[str, pd.DataFrame],
    prices: dict[str, pd.DataFrame],
    *,
    name: str,
    use_regime: bool,
    adx_threshold: float,
    consecutive_days: int,
) -> tuple[dict, list, list]:
    signaled = {
        t: generate_ema_adx_signals(
            df,
            adx_threshold=adx_threshold,
            use_regime=use_regime,
            consecutive_days=consecutive_days,
        )
        for t, df in featured.items()
    }
    eq, trades = run_portfolio_event_driven(
        prices,
        signaled,
        MEMBERSHIP,
        capital=CAPITAL,
        max_positions=MAX_POS,
        max_adv_frac=0.01,
        brokerage_bps=2.5,
        stt_bps=10.0,
        slippage_atr_frac=0.05,
        benchmark=None,
        load_universe=load_point_in_time_universe,
    )
    stats = summarize(eq, trades, initial_capital=CAPITAL)
    hold = payoff_and_hold_stats(trades)
    stats["label"] = name
    return stats, trades, hold["hold_days"]


def main() -> None:
    print("Loading cached prices...")
    prices = load_prices()
    print(f"  {len(prices)} tickers")

    print("Features + HMM regimes (cached after first run)...")
    featured_hmm = build_featured(prices, with_hmm=True)
    featured_plain = {t: df.assign(regime=1) for t, df in featured_hmm.items()}

    variants = [
        ("gated_hmm_adx25", True, 25.0, 1, featured_hmm),
        ("ungated_adx25", False, 25.0, 1, featured_plain),
        ("ungated_adx30", False, 30.0, 1, featured_plain),
        ("ungated_adx25_conf3", False, 25.0, 3, featured_plain),
        ("ungated_adx30_conf3", False, 30.0, 3, featured_plain),
    ]

    rows = []
    hold_map = {}
    trade_map = {}
    for name, use_reg, adx, conf, feat in variants:
        print(f"\n=== {name} ===")
        stats, trades, holds = run_variant(
            feat, prices, name=name, use_regime=use_reg, adx_threshold=adx, consecutive_days=conf
        )
        rows.append(stats)
        hold_map[name] = holds
        trade_map[name] = trades
        print(
            f"  gross={stats['gross_return']:.2%}  net={stats['net_return']:.2%}  "
            f"cost={stats['cost_drag']:.2%}  fills={stats['num_trades']}  "
            f"hit={stats['hit_rate']:.1%}  win={stats['avg_win']:.0f}  loss={stats['avg_loss']:.0f}  "
            f"payoff={stats['payoff_ratio']:.2f}  med_hold={stats['median_hold_days']:.0f}d  "
            f"<10d={stats['pct_hold_lt_10d']:.0%}"
        )

    comparison = pd.DataFrame(rows).set_index("label")
    comparison.to_csv(OUT / "variant_comparison.csv")
    print("\n===== COMPARISON =====")
    cols = [
        "gross_return", "net_return", "cost_drag", "num_trades", "hit_rate",
        "avg_win", "avg_loss", "payoff_ratio", "expectancy",
        "median_hold_days", "pct_hold_lt_10d", "max_drawdown", "sharpe_net",
    ]
    print(comparison[cols].to_string(float_format=lambda x: f"{x: .4f}"))

    # Holding-period histograms for gated vs ungated
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, key, title in zip(
        axes,
        ["gated_hmm_adx25", "ungated_adx25"],
        ["Gated (HMM)", "Ungated EMA/ADX"],
    ):
        holds = hold_map.get(key, [])
        if holds:
            ax.hist(holds, bins=range(0, max(holds) + 5, 5), color="#2c5f6e", edgecolor="white")
            ax.axvline(10, color="#c44", linestyle="--", label="<10d threshold")
            ax.axvline(np.median(holds), color="#e6a817", linestyle="-", label=f"median={np.median(holds):.0f}d")
        ax.set_title(title)
        ax.set_xlabel("Holding period (days)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("# round-trips")
    fig.suptitle("Trade duration distribution")
    fig.tight_layout()
    fig_path = OUT / "holding_period_hist.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved {fig_path}")

    # Verdict
    gated = comparison.loc["gated_hmm_adx25", "gross_return"]
    ungated = comparison.loc["ungated_adx25", "gross_return"]
    delta = ungated - gated
    print("\n===== VERDICT =====")
    print(f"Gated gross:   {gated:.2%}")
    print(f"Ungated gross: {ungated:.2%}")
    print(f"Delta (ungated - gated): {delta:+.2%}")
    if ungated > gated + 0.03:
        print(">> Regime filter is HURTING: ungated gross improved meaningfully.")
    elif ungated < -0.02:
        print(">> EMA/ADX itself has NO EDGE in this window (ungated gross still negative).")
        print("  Regime filter is not the primary problem.")
    else:
        print(">> Mixed: ungated not clearly better; inspect costs and hold times.")

    u_pay = comparison.loc["ungated_adx25"]
    print(
        f"\nPayoff (ungated): hit={u_pay['hit_rate']:.1%}  "
        f"avg_win={u_pay['avg_win']:.0f}  avg_loss={u_pay['avg_loss']:.0f}  "
        f"ratio={u_pay['payoff_ratio']:.2f}  expectancy={u_pay['expectancy']:.0f}"
    )
    if u_pay["payoff_ratio"] < 1.0:
        print(">> Losers outsize winners (payoff < 1) — late entry / weak exits / whipsaw.")
    else:
        print(">> Payoff > 1: winners larger than losers (trend-like asymmetry).")

    if u_pay["pct_hold_lt_10d"] > 0.4:
        print(
            f">> Whipsaw signal: {u_pay['pct_hold_lt_10d']:.0%} of holds <10 days "
            f"(median {u_pay['median_hold_days']:.0f}d). Tighten confirmation, don't add ML."
        )
    else:
        print(
            f">> Hold times look trend-like: median {u_pay['median_hold_days']:.0f}d, "
            f"{u_pay['pct_hold_lt_10d']:.0%} <10d."
        )

    best_simple = comparison.loc[
        ["ungated_adx30", "ungated_adx25_conf3", "ungated_adx30_conf3"], "gross_return"
    ].idxmax()
    print(
        f"\nBest simple tightening by gross: {best_simple} "
        f"({comparison.loc[best_simple, 'gross_return']:.2%})"
    )
    if comparison.loc[best_simple, "gross_return"] <= ungated:
        print(">> Tightenings did NOT beat plain ungated ADX>25 — keep the simple ungated signal.")


if __name__ == "__main__":
    main()
