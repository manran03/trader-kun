"""Phase 2 acceptance tests: hand-calculated trades and accounting."""

import numpy as np
import pandas as pd
import pytest

import main as cli
from config.settings import settings
from src.backtest import (
    AccountingError,
    PriceDataError,
    Simulator,
    rebalance_dates,
    run_backtest,
)
from src.costs import CostModel
from src.utils import raw_index_path, write_parquet

DAYS = pd.bdate_range("2025-01-06", periods=8)  # Monday

SCHEDULE = pd.DataFrame(
    {
        "effective_from": [pd.Timestamp("2025-01-01")],
        "stt_buy": [0.001],
        "stt_sell": [0.001],
        "stamp_buy": [0.0002],
        "exchange": [0.0],
        "sebi": [0.0],
        "gst": [0.0],
    }
)


def free():
    zero = SCHEDULE.assign(stt_buy=0.0, stt_sell=0.0, stamp_buy=0.0)
    return CostModel("current", {"brokerage_bps": 0, "dp_fee": 0}, 0, 1, zero)


def charged(mult=1.0):
    return CostModel("current", {"brokerage_bps": 0, "dp_fee": 15}, 100, mult, SCHEDULE)


def panels(**bars):
    """bars: ticker -> list of (open, high, low, close), or None for no bar. ATR is 2%."""
    out = {}
    for k, name in enumerate(("Open", "High", "Low", "Close")):
        out[name] = pd.DataFrame(
            {t: [np.nan if b is None else float(b[k]) for b in rows] for t, rows in bars.items()},
            index=DAYS[: len(next(iter(bars.values())))],
        )
    out["ATR"] = out["Close"].notna().astype(float).where(out["Close"].notna()) * 0.02
    return out


def sim(p, costs=None, capital=1000, **kw):
    args = dict(
        top_n=1, exit_mode="rank_atr", hold_sessions=3, max_hold_sessions=0,
        exit_rank=1, atr_stop_mult=2.0, max_stale=3, stale_policy="error",
    )  # fmt: skip
    return Simulator(p, capital, costs or free(), **{**args, **kw})


def rank(*tickers):
    return lambda date: pd.DataFrame({"ticker": tickers, "rank": range(1, len(tickers) + 1)})


FLAT = (100, 101, 99, 100)
FIRST = {DAYS[0]}


def test_hand_calculated_trade_with_all_costs():
    # Signal day 0. Buy day 1 at open 100 +1% slippage = 101.
    # 9 shares = 909; charges 909 * 0.12% = 1.0908; outlay 910.0908.
    # Sold at the final close 110 -1% = 108.9: 980.1; charges 0.9801 + 15 = 15.9801.
    p = panels(A=[FLAT, (100, 106, 99, 105), (105, 111, 104, 110)])
    s = sim(p, charged())
    eq = s.run(FIRST, rank("A"))
    (t,) = s.trades
    assert (t["shares"], t["entry_date"], t["exit_reason"]) == (9, DAYS[1], "end")
    assert isinstance(t["shares"], int)
    assert eq["equity"].iloc[1] == pytest.approx(1000 - 910.0908 + 9 * 105)
    net = 980.1 - 15.9801 - 910.0908
    assert t["pnl"] == pytest.approx(net)
    assert t["gross_pnl"] == pytest.approx(90)
    assert t["gross_pnl"] - t["cost"] == pytest.approx(net)
    assert eq["equity"].iloc[-1] == pytest.approx(1000 + net) == s.cash


def test_fixed_hold_matches_the_label():
    # Hold 3: buy open day 1, sell close day 3, i.e. close[t+3] / open[t+1]
    rows = [FLAT, (50, 52, 49, 51), (51, 53, 50, 52), (52, 56, 51, 55), FLAT]
    s = sim(panels(A=rows), exit_mode="fixed_hold")
    s.run(FIRST, rank("A"))
    (t,) = s.trades
    assert (t["exit_date"], t["hold_days"], t["exit_reason"]) == (DAYS[3], 3, "fixed_hold")
    assert t["exit_price"] / t["entry_price"] == pytest.approx(55 / 50)


@pytest.mark.parametrize(
    "bar, price",
    [((90, 92, 88, 91), 90), ((99, 100, 95, 97), 96)],  # gap through the stop; touched intraday
)
def test_stop_fill_price(bar, price):
    # Entry 100, ATR 2% of 100, 2x -> stop 96
    s = sim(panels(A=[FLAT, FLAT, bar, FLAT]))
    s.run(FIRST, rank("A"))
    assert s.trades[0]["exit_reason"] == "atr_stop"
    assert s.trades[0]["exit_price"] == pytest.approx(price)


def test_stop_works_on_the_entry_day():
    s = sim(panels(A=[FLAT, (100, 101, 90, 92), FLAT]))
    s.run(FIRST, rank("A"))
    assert s.trades[0]["exit_date"] == DAYS[1]
    assert s.trades[0]["exit_price"] == pytest.approx(96)


def test_locked_down_bar_blocks_the_stop_until_the_next_open():
    s = sim(panels(A=[FLAT, FLAT, (90, 90, 90, 90), (85, 88, 84, 86), FLAT]))
    s.run(FIRST, rank("A"))
    assert s.trades[0]["exit_date"] == DAYS[3]
    assert s.trades[0]["exit_price"] == pytest.approx(85)
    assert s.events["sell_deferred"] == 1


def test_locked_up_bar_blocks_the_buy():
    s = sim(panels(A=[FLAT, (110, 110, 110, 110), FLAT]))
    s.run(FIRST, rank("A"))
    assert not s.trades and s.events["buy_cancelled_untradable"] == 1


def test_missing_price_is_marked_at_last_close():
    s = sim(panels(A=[FLAT, FLAT, None, FLAT]))
    eq = s.run(FIRST, rank("A"))
    assert eq["equity"].tolist() == pytest.approx([1000] * 4)
    assert s.events["stale_marks"] == 1


def test_long_missing_price_fails_or_is_written_off_explicitly():
    rows = [FLAT, FLAT] + [None] * 5
    with pytest.raises(PriceDataError, match="terminal return"):
        sim(panels(A=rows)).run(FIRST, rank("A"))
    s = sim(panels(A=rows), stale_policy="write_off")
    eq = s.run(FIRST, rank("A"))
    assert s.trades[0]["exit_reason"] == "write_off"
    assert eq["equity"].iloc[-1] == pytest.approx(0)


def test_missing_bar_on_entry_cancels_the_buy():
    s = sim(panels(A=[FLAT, None, FLAT]))
    s.run(FIRST, rank("A"))
    assert not s.trades and s.events["buy_cancelled_untradable"] == 1


def test_bad_bars_are_rejected():
    with pytest.raises(PriceDataError):
        sim(panels(A=[(100, 99, 98, 100)]))  # High below Open
    p = panels(A=[FLAT])
    p["Open"].iloc[0, 0] = np.nan
    with pytest.raises(PriceDataError):
        sim(p)


def test_rank_buffer_holds_then_sells_at_the_next_open():
    p = panels(A=[FLAT] * 5, B=[FLAT] * 5, C=[FLAT] * 5)
    order = {DAYS[0]: "ABC", DAYS[1]: "BAC", DAYS[2]: "BCA"}
    s = sim(p, exit_rank=2)
    s.run(set(order), lambda d: rank(*order[d])(d))
    assert [(t["ticker"], t["exit_date"], t["exit_reason"]) for t in s.trades] == [
        ("A", DAYS[3], "rank_drop"),
        ("B", DAYS[4], "end"),
    ]


def test_no_forced_time_exit_by_default():
    assert settings.MAX_HOLD_SESSIONS == 0
    s = sim(panels(A=[FLAT] * 8))
    s.run(FIRST, rank("A"))
    assert s.trades[0]["hold_days"] == 7
    s = sim(panels(A=[FLAT] * 8), max_hold_sessions=2)
    s.run(FIRST, rank("A"))
    assert (s.trades[0]["hold_days"], s.trades[0]["exit_reason"]) == (2, "max_hold")


def test_unaffordable_share_is_skipped_and_cash_stays_positive():
    s = sim(panels(A=[FLAT] * 3), capital=50)
    eq = s.run(FIRST, rank("A"))
    assert not s.trades and s.events["buy_unaffordable"] == 1
    assert eq["equity"].tolist() == [50] * 3


def test_random_runs_reconcile():
    rng = np.random.default_rng(1)
    for costs in (charged(), charged(2)):
        bars = {}
        for t in "ABCDEF":
            c = 100 * np.exp(np.cumsum(rng.normal(0, 0.04, 8)))
            bars[t] = [(x, x * 1.03, x * 0.97, x * 1.01) for x in c]
            bars[t][int(rng.integers(2, 7))] = None

        def ranker(date, bars=bars):
            i = DAYS.get_loc(date)
            return rank(*rng.permutation([t for t in bars if bars[t][i]]))(date)

        s = sim(panels(**bars), costs, capital=5000, top_n=3, exit_rank=3)
        eq = s.run(set(DAYS), ranker)
        assert s.trades and (eq["cash"] >= -1e-6).all()
        assert eq["equity"].iloc[-1] == pytest.approx(5000 + sum(t["pnl"] for t in s.trades))


def test_reconciliation_catches_tampering():
    s = sim(panels(A=[FLAT] * 3))
    s.cash += 1
    with pytest.raises(AccountingError):
        s.run(FIRST, rank("A"))


def test_ranking_failures_stop_the_run():
    def broken(date):
        raise RuntimeError("model broke")

    with pytest.raises(RuntimeError, match="model broke"):
        sim(panels(A=[FLAT] * 3)).run(FIRST, broken)
    with pytest.raises(ValueError, match="empty ranking"):
        sim(panels(A=[FLAT] * 3)).run(FIRST, lambda d: pd.DataFrame())


def test_cost_schedule_modes():
    model = CostModel("dated", {"brokerage_bps": 0, "dp_fee": 0}, 0, 1, SCHEDULE)
    assert model.charges("buy", 1000, DAYS[0]) == pytest.approx(1.2)
    with pytest.raises(ValueError, match="no cost rates"):
        model.charges("buy", 1000, pd.Timestamp("2024-12-31"))
    assert charged(2).charges("sell", 1000, DAYS[0]) == pytest.approx(32)
    assert CostModel().charges("sell", 2000, DAYS[0]) > 17  # shipped schedule loads


def test_rebalance_dates_use_the_last_session_and_skip_unfinished_periods():
    cal = DAYS.drop("2025-01-10")  # Friday holiday; data ends on Wednesday
    assert rebalance_dates(cal, "W-FRI") == {pd.Timestamp("2025-01-09")}
    assert rebalance_dates(cal, "M") == set()


def test_run_backtest_end_to_end_and_holdout_guard():
    days = pd.bdate_range("2026-07-01", "2026-08-07", name="date")
    master = pd.DataFrame(
        [(d, t, 100.0, 101.0, 99.0, 100.0, 0.02) for d in days for t in "AB"],
        columns=["date", "ticker", "Open", "High", "Low", "Close", "atr_14"],
    )
    write_parquet(pd.DataFrame({"date": days}), settings.CALENDAR_PARQUET)
    write_parquet(pd.DataFrame({"Close": 100.0}, index=days), raw_index_path("^NSEI"))
    kw = dict(ranker=rank("A", "B"), master=master, top_n=2)
    small = run_backtest(capital=20000, **kw)["metrics"]
    big = run_backtest(capital=1_000_000, **kw)["metrics"]
    assert small["end"] == "2026-07-29"  # stops before the reserved holdout
    assert small["total_return"] < big["total_return"] < 0  # fixed fees hurt small accounts
    assert "SURVIVORSHIP" in small["warning"]
    with pytest.raises(ValueError, match="reserved"):
        run_backtest(end="2026-08-07", **kw)


def test_cli_all_reaches_the_backtest(monkeypatch):
    import src.backtest
    import src.train

    for name in ("download", "features", "targets", "master", "train"):
        monkeypatch.setattr(cli, f"cmd_{name}", lambda args: None)
    frame = pd.DataFrame({"date": [pd.Timestamp("2026-11-30")]})
    monkeypatch.setattr(src.train, "load_master", lambda: frame)
    calls = []
    monkeypatch.setattr(
        src.backtest, "run_backtest", lambda **kw: calls.append(kw) or {"metrics": {}}
    )
    cli.main(["all"])
    assert calls[0]["end"] == "2026-07-29" and calls[0]["allow_reserved"] is False
