"""Delivery-equity charges for NSE: dated statutory rates + a broker tariff."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config.settings import settings

_RATES = ["stt_buy", "stt_sell", "stamp_buy", "exchange", "sebi", "gst"]


def load_schedule() -> pd.DataFrame:
    df = pd.read_csv(settings.COST_SCHEDULE_CSV, parse_dates=["effective_from"])
    df = df.sort_values("effective_from").reset_index(drop=True)
    if df.empty or df[_RATES].isna().any().any() or (df[_RATES] < 0).any().any():
        raise ValueError("cost_schedule.csv is empty or has missing/negative rates")
    return df


@dataclass
class CostModel:
    """`multiplier` scales every charge and slippage (1.5x / 2x stress tests)."""

    mode: str = field(default_factory=lambda: settings.COST_MODE)
    broker: dict = field(default_factory=lambda: dict(settings.BROKER))
    slippage_bps: float = field(default_factory=lambda: settings.SLIPPAGE_BPS)
    multiplier: float = 1.0
    schedule: pd.DataFrame = field(default_factory=load_schedule)

    def __post_init__(self) -> None:
        if self.mode not in {"current", "dated"}:
            raise ValueError(f"unknown cost mode {self.mode!r}; use current or dated")
        if self.multiplier < 0:
            raise ValueError("cost multiplier cannot be negative")

    def _rates(self, date: pd.Timestamp) -> pd.Series:
        if self.mode == "current":
            return self.schedule.iloc[-1]
        rows = self.schedule[self.schedule["effective_from"] <= date]
        if rows.empty:
            first = self.schedule["effective_from"].iloc[0].date()
            raise ValueError(f"no cost rates for {date.date()}; schedule starts {first}")
        return rows.iloc[-1]

    @property
    def slippage(self) -> float:
        return self.slippage_bps / 1e4 * self.multiplier

    def charges(self, side: str, value: float, date: pd.Timestamp) -> float:
        """Rupee charges on one order (slippage is in the fill price instead)."""
        r = self._rates(date)
        brokerage = value * self.broker["brokerage_bps"] / 1e4
        levies = value * (r["exchange"] + r["sebi"])
        total = brokerage + levies + r["gst"] * (brokerage + levies)
        if side == "buy":
            total += value * (r["stt_buy"] + r["stamp_buy"])
        elif side == "sell":
            total += value * r["stt_sell"] + self.broker["dp_fee"]
        else:
            raise ValueError(f"unknown side {side!r}")
        return float(total * self.multiplier)
