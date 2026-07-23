"""
trading_bot/order_blocks.py
============================
Order Block (OB) detection across all 6 timeframes.

What is an Order Block?
-----------------------
An Order Block is the last opposing candle immediately BEFORE a BOS.
It marks the zone where institutional orders were placed that caused the move.

  Bullish OB — the last BEARISH (red) candle before a Bullish BOS
               → entry zone: OB low → OB high
               → price is expected to react bullishly on pullback into this zone

  Bearish OB — the last BULLISH (green) candle before a Bearish BOS
               → entry zone: OB low → OB high
               → price is expected to react bearishly on pullback into this zone

Mitigation
----------
An OB is "mitigated" (used up) when price trades back through the 50% level
of the OB candle (the midpoint).  Mitigated OBs are shown but deprioritised.

Premium / Discount zones
------------------------
  Bullish OB in a Bullish trend at or below the 50% of the last swing = Discount
  Bearish OB in a Bearish trend at or above the 50% of the last swing = Premium
  These are the highest-probability setups.

Usage:
    from trading_bot.order_blocks import OrderBlockDetector
    ob = OrderBlockDetector("BTCUSD", ta.results, bos_events)
    ob.detect_all()
    ob.print_summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TIERS
from trading_bot.trend_analysis import TimeframeTrend
from trading_bot.bos_detector import BOSEvent


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OrderBlock:
    """A single Order Block zone."""
    role:          str
    label:         str           # "15M", "1H", etc.
    tier:          str
    kind:          str           # "Bullish" or "Bearish"
    ob_high:       float
    ob_low:        float
    ob_open:       float
    ob_close:      float
    ob_timestamp:  pd.Timestamp  # the OB candle itself
    bos_timestamp: pd.Timestamp  # the BOS that validated it
    bos_level:     float
    mitigated:     bool = False
    mitigation_ts: Optional[pd.Timestamp] = None
    in_discount:   bool = False  # Bullish OB below 50% swing range
    in_premium:    bool = False  # Bearish OB above 50% swing range

    @property
    def midpoint(self) -> float:
        return (self.ob_high + self.ob_low) / 2

    @property
    def zone_str(self) -> str:
        return f"{self.ob_low:.2f} — {self.ob_high:.2f}"

    @property
    def status(self) -> str:
        if self.mitigated:
            return "Mitigated"
        if self.in_discount or self.in_premium:
            return "★ Premium/Discount"
        return "Active"

    def price_in_zone(self, price: float) -> bool:
        return self.ob_low <= price <= self.ob_high

    def is_near_zone(self, price: float, pct: float = 0.005) -> bool:
        """True if price is within pct % above the OB zone (approaching)."""
        buffer = self.ob_high * pct
        if self.kind == "Bullish":
            return self.ob_low - buffer <= price <= self.ob_high + buffer
        else:
            return self.ob_low - buffer <= price <= self.ob_high + buffer


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class OrderBlockDetector:
    """
    Identifies Order Block zones from confirmed BOS events across all timeframes.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]
    bos_events    : dict[str, list[BOSEvent]]  — from BOSDetector.detect_all()
    """

    def __init__(
        self,
        symbol:        str,
        trend_results: dict[str, TimeframeTrend],
        bos_events:    dict[str, list[BOSEvent]],
    ):
        self.symbol        = symbol
        self.trend_results = trend_results
        self.bos_events    = bos_events
        self.blocks:       dict[str, list[OrderBlock]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[OrderBlock]]:
        """Find OBs on every timeframe, then check mitigation."""
        self.blocks = {}
        for role in TIMEFRAME_ORDER:
            tr   = self.trend_results.get(role)
            evts = self.bos_events.get(role, [])
            if tr is None or tr.df is None:
                continue
            self.blocks[role] = self._detect_one(role, tr, evts)
        return self.blocks

    def active_blocks(self, role: str) -> list[OrderBlock]:
        """Return only unmitigated OBs for a timeframe."""
        return [b for b in self.blocks.get(role, []) if not b.mitigated]

    def nearest_block(self, role: str, price: float) -> Optional[OrderBlock]:
        """Return the closest active OB to the current price."""
        active = self.active_blocks(role)
        if not active:
            return None
        return min(active, key=lambda b: abs(b.midpoint - price))

    def entry_zones(self, price: float) -> list[OrderBlock]:
        """
        Return all active OBs across all timeframes where the current price
        is inside or approaching (within 0.5 %) the zone.
        """
        result = []
        for role in TIMEFRAME_ORDER:
            for b in self.active_blocks(role):
                if b.is_near_zone(price, pct=0.005):
                    result.append(b)
        return result

    def print_summary(self, current_price: Optional[float] = None) -> None:
        """Print a full OB report across all timeframes."""
        _header(f"ORDER BLOCKS — {self.symbol}")

        if current_price:
            zones = self.entry_zones(current_price)
            if zones:
                print(f"  🎯 Price {current_price:.2f} is AT / NEAR {len(zones)} Order Block(s)!")
                for z in zones:
                    print(f"     {z.label} {z.kind} OB  {z.zone_str}  [{z.status}]")
                print()

        for tier_name, roles in TIERS.items():
            print(f"  ╔══ {tier_name.upper()} TIER")
            for role in roles:
                blocks = self.blocks.get(role, [])
                active = self.active_blocks(role)
                cfg    = TIMEFRAMES[role]
                print(f"  ║")
                print(f"  ╠─ {cfg['label']}  total={len(blocks)}  active={len(active)}")

                # Show last 4 blocks, active first
                shown = sorted(blocks[-6:], key=lambda b: (b.mitigated, -b.ob_timestamp.value))
                for b in shown[:4]:
                    kind_c  = _col_kind(b.kind)
                    status  = f"[{b.status}]"
                    marker  = " ← NEAR" if current_price and b.is_near_zone(current_price) else ""
                    print(
                        f"  ║     [{kind_c}] {b.ob_timestamp.strftime('%Y-%m-%d %H:%M')} "
                        f"zone={b.zone_str}  mid={b.midpoint:.2f}  "
                        f"{status}{marker}"
                    )
                if not blocks:
                    print("  ║     (no order blocks detected)")

            print(f"  ╚{'═' * 52}")
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe OB detection
    # ------------------------------------------------------------------

    def _detect_one(
        self,
        role:  str,
        tr:    TimeframeTrend,
        evts:  list[BOSEvent],
    ) -> list[OrderBlock]:
        """
        For each BOS event, find the last candle of the opposing colour
        that occurred just before the BOS move began, then check mitigation.
        """
        df  = tr.df
        cfg = TIMEFRAMES[role]
        blocks: list[OrderBlock] = []

        # Pre-compute candle colour
        df = df.copy()
        df["bullish"] = df["close"] > df["open"]

        # Compute swing range for premium/discount classification
        recent_high = df["high"].rolling(50, min_periods=10).max()
        recent_low  = df["low"].rolling(50, min_periods=10).min()
        df["swing_50pct"] = (recent_high + recent_low) / 2

        for bos in evts:
            # Find all candles strictly before the BOS timestamp
            pre_bos = df[df.index < bos.timestamp]
            if len(pre_bos) < 2:
                continue

            if bos.direction == "Bullish":
                # Bullish OB = last bearish candle before the bullish BOS
                bearish_candles = pre_bos[~pre_bos["bullish"]]
                if bearish_candles.empty:
                    continue
                ob_candle = bearish_candles.iloc[-1]
                ob_ts     = bearish_candles.index[-1]

                # OB zone: high and low of the bearish candle
                ob_high = float(ob_candle["high"])
                ob_low  = float(ob_candle["low"])

                # Premium/discount: bullish OB below the 50% swing level = discount
                swing_mid = float(df.loc[ob_ts, "swing_50pct"] if ob_ts in df.index else df["swing_50pct"].iloc[-1])
                in_discount = ob_low < swing_mid

                ob = OrderBlock(
                    role=role, label=cfg["label"], tier=cfg["tier"],
                    kind="Bullish",
                    ob_high=ob_high, ob_low=ob_low,
                    ob_open=float(ob_candle["open"]),
                    ob_close=float(ob_candle["close"]),
                    ob_timestamp=ob_ts,
                    bos_timestamp=bos.timestamp,
                    bos_level=bos.broken_level,
                    in_discount=in_discount,
                )

            else:  # Bearish BOS → Bearish OB
                bullish_candles = pre_bos[pre_bos["bullish"]]
                if bullish_candles.empty:
                    continue
                ob_candle = bullish_candles.iloc[-1]
                ob_ts     = bullish_candles.index[-1]

                ob_high = float(ob_candle["high"])
                ob_low  = float(ob_candle["low"])

                swing_mid = float(df.loc[ob_ts, "swing_50pct"] if ob_ts in df.index else df["swing_50pct"].iloc[-1])
                in_premium = ob_high > swing_mid

                ob = OrderBlock(
                    role=role, label=cfg["label"], tier=cfg["tier"],
                    kind="Bearish",
                    ob_high=ob_high, ob_low=ob_low,
                    ob_open=float(ob_candle["open"]),
                    ob_close=float(ob_candle["close"]),
                    ob_timestamp=ob_ts,
                    bos_timestamp=bos.timestamp,
                    bos_level=bos.broken_level,
                    in_premium=in_premium,
                )

            # Check mitigation (has price traded through the OB midpoint since?)
            post_bos = df[df.index > bos.timestamp]
            ob = self._check_mitigation(ob, post_bos)
            blocks.append(ob)

        return blocks

    @staticmethod
    def _check_mitigation(ob: OrderBlock, post_df: pd.DataFrame) -> OrderBlock:
        """Mark OB as mitigated if price has traded through its midpoint."""
        mid = ob.midpoint
        for ts, row in post_df.iterrows():
            if ob.kind == "Bullish" and float(row["low"]) <= mid:
                ob.mitigated     = True
                ob.mitigation_ts = ts
                break
            if ob.kind == "Bearish" and float(row["high"]) >= mid:
                ob.mitigated     = True
                ob.mitigation_ts = ts
                break
        return ob


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CODES = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
_RESET = "\033[0m"


def _col_kind(kind: str) -> str:
    c = _CODES["green"] if kind == "Bullish" else _CODES["red"]
    return f"{c}{kind}{_RESET}"


def _header(title: str) -> None:
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    from trading_bot.trend_analysis import TrendAnalyzer
    from trading_bot.bos_detector import BOSDetector

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 62}\n  {sym}\n{'#' * 62}")
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data)
        ta.analyze_all()
        det  = BOSDetector(sym, ta.results)
        det.detect_all()
        ob   = OrderBlockDetector(sym, ta.results, det.events)
        ob.detect_all()
        price = ta.results["m15"].df["close"].iloc[-1] if "m15" in ta.results else None
        ob.print_summary(current_price=price)
