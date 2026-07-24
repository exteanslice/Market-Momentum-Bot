"""
trading_bot/fvg_detector.py
============================
Fair Value Gap (FVG) / Imbalance detection across all 6 timeframes.

What is a Fair Value Gap?
--------------------------
An FVG is a 3-candle imbalance where the market moved so aggressively
that a gap was left between candle 1 and candle 3.  Price tends to
return to "fill" (re-test) these gaps before continuing.

  Bullish FVG:
    candle[i-2].high  <  candle[i].low
    gap zone = (candle[i-2].high, candle[i].low)
    → price left a gap going UP → expect a bullish reaction on pullback
    → entry: buy when price retraces INTO the FVG zone

  Bearish FVG:
    candle[i-2].low   >  candle[i].high
    gap zone = (candle[i].high, candle[i-2].low)
    → price left a gap going DOWN → expect a bearish reaction on rally
    → entry: sell when price retraces INTO the FVG zone

Filled vs Unfilled
------------------
An FVG is "filled" when a subsequent candle CLOSES inside the gap zone.
Partially filled FVGs (price entered but didn't close through) are still valid.

FVG Quality Filters
-------------------
  Size filter  — minimum gap size = 0.10 % of price (micro gaps are noise)
  Momentum     — the middle candle (candle[i-1]) should be a strong candle
                 (body ≥ 60 % of its range) to confirm real imbalance
  Freshness    — unfilled FVGs closer to current price rank higher

Premium / Discount alignment
-----------------------------
  Bullish FVG in Discount zone (< 50 % of swing range) = highest quality
  Bearish FVG in Premium zone  (> 50 % of swing range) = highest quality

Usage:
    from trading_bot.fvg_detector import FVGDetector
    fvg = FVGDetector("BTCUSD", ta.results)
    fvg.detect_all()
    fvg.print_summary()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TIERS
from trading_bot.trend_analysis import TimeframeTrend

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_GAP_PCT      = 0.0010   # 0.10 % minimum gap size
MOMENTUM_RATIO   = 0.50     # middle candle body must be ≥ 50 % of its range
RECENT_BARS      = 20       # bars within which an FVG is "recent"
PROXIMITY_PCT    = 0.005    # 0.5 % — price "near" FVG threshold


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FVG:
    """A single Fair Value Gap zone."""
    role:         str
    label:        str           # "15M", "1H", etc.
    tier:         str
    kind:         str           # "Bullish" | "Bearish"
    gap_low:      float
    gap_high:     float
    timestamp:    pd.Timestamp  # candle[i] that created the gap
    c1_ts:        pd.Timestamp  # candle[i-2]
    filled:       bool = False
    fill_ts:      Optional[pd.Timestamp] = None
    partial_fill: bool = False
    momentum_ok:  bool = True   # middle candle was strong
    in_premium:   bool = False  # bearish FVG in premium zone
    in_discount:  bool = False  # bullish FVG in discount zone
    bars_ago:     int  = 0

    @property
    def midpoint(self) -> float:
        return (self.gap_high + self.gap_low) / 2

    @property
    def size_pts(self) -> float:
        return self.gap_high - self.gap_low

    @property
    def zone_str(self) -> str:
        return f"{self.gap_low:.2f} — {self.gap_high:.2f}"

    @property
    def quality(self) -> str:
        stars = 0
        if not self.filled:         stars += 1
        if self.momentum_ok:        stars += 1
        if self.in_discount or self.in_premium: stars += 1
        if self.bars_ago <= RECENT_BARS:        stars += 1
        return "★" * stars + "☆" * (4 - stars)

    def price_in_zone(self, price: float) -> bool:
        return self.gap_low <= price <= self.gap_high

    def price_near_zone(self, price: float) -> bool:
        buf = self.midpoint * PROXIMITY_PCT
        return (self.gap_low - buf) <= price <= (self.gap_high + buf)

    @property
    def is_recent(self) -> bool:
        return self.bars_ago <= RECENT_BARS


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class FVGDetector:
    """
    Identifies Fair Value Gaps on every configured timeframe.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]
    """

    def __init__(self, symbol: str, trend_results: dict[str, TimeframeTrend]):
        self.symbol        = symbol
        self.trend_results = trend_results
        self.gaps: dict[str, list[FVG]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[FVG]]:
        """Detect FVGs on every timeframe."""
        self.gaps = {}
        for role in TIMEFRAME_ORDER:
            tr = self.trend_results.get(role)
            if tr is None or tr.df is None:
                continue
            self.gaps[role] = self._detect_one(role, tr)
        return self.gaps

    def unfilled(self, role: str) -> list[FVG]:
        return [g for g in self.gaps.get(role, []) if not g.filled]

    def fresh(self, role: str) -> list[FVG]:
        """Unfilled FVGs within RECENT_BARS."""
        return [g for g in self.unfilled(role) if g.is_recent]

    def nearest(self, role: str, price: float, kind: Optional[str] = None) -> Optional[FVG]:
        """Closest unfilled FVG to current price, optionally filtered by kind."""
        candidates = [g for g in self.unfilled(role) if kind is None or g.kind == kind]
        if not candidates:
            return None
        return min(candidates, key=lambda g: abs(g.midpoint - price))

    def at_price(self, price: float, kind: Optional[str] = None) -> list[FVG]:
        """All unfilled FVGs across all timeframes where price is inside/near the zone."""
        result = []
        for role in TIMEFRAME_ORDER:
            for g in self.unfilled(role):
                if kind and g.kind != kind:
                    continue
                if g.price_near_zone(price):
                    result.append(g)
        return result

    def has_bullish_fvg_near(self, price: float, roles: Optional[list[str]] = None) -> bool:
        targets = roles or ["m15", "m30", "h1"]
        return any(
            g for role in targets
            for g in self.unfilled(role)
            if g.kind == "Bullish" and g.price_near_zone(price)
        )

    def has_bearish_fvg_near(self, price: float, roles: Optional[list[str]] = None) -> bool:
        targets = roles or ["m15", "m30", "h1"]
        return any(
            g for role in targets
            for g in self.unfilled(role)
            if g.kind == "Bearish" and g.price_near_zone(price)
        )

    def print_summary(self, current_price: Optional[float] = None) -> None:
        """Print full FVG report."""
        _header(f"FAIR VALUE GAPS (FVG) — {self.symbol}")

        if current_price:
            at_price = self.at_price(current_price)
            if at_price:
                print(f"  🎯 Price {current_price:.2f} is AT / NEAR {len(at_price)} FVG(s)!")
                for g in at_price:
                    print(f"     {g.label} {g.kind} FVG  {g.zone_str}  {g.quality}")
                print()

        for tier_name, roles in TIERS.items():
            print(f"  ╔══ {tier_name.upper()} TIER")
            for role in roles:
                gaps   = self.gaps.get(role, [])
                fresh  = self.fresh(role)
                cfg    = TIMEFRAMES[role]
                print(f"  ║")
                print(
                    f"  ╠─ {cfg['label']}  total={len(gaps)}  "
                    f"unfilled={len(self.unfilled(role))}  "
                    f"fresh={len(fresh)}"
                )

                # Show last 5, unfilled first
                shown = sorted(gaps[-8:], key=lambda g: (g.filled, -g.timestamp.value))
                for g in shown[:4]:
                    kind_c  = _col_kind(g.kind)
                    filled  = "[FILLED]" if g.filled else ""
                    near    = " ← NEAR" if current_price and g.price_near_zone(current_price) else ""
                    pd_flag = " [D]" if g.in_discount else (" [P]" if g.in_premium else "")
                    print(
                        f"  ║     [{kind_c}] {g.timestamp.strftime('%m-%d %H:%M')} "
                        f"zone={g.zone_str}  {g.quality}{pd_flag}  "
                        f"{filled}{near}"
                    )
                if not gaps:
                    print("  ║     (no FVGs detected)")

            print(f"  ╚{'═' * 52}")
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe detection
    # ------------------------------------------------------------------

    def _detect_one(self, role: str, tr: TimeframeTrend) -> list[FVG]:
        """
        Scan every 3-candle window for imbalances.
        Walk forward after each gap to check for fill.
        """
        df  = tr.df.copy()
        cfg = TIMEFRAMES[role]
        n   = len(df)

        highs      = df["high"].values
        lows       = df["low"].values
        opens      = df["open"].values
        closes     = df["close"].values
        timestamps = list(df.index)

        # Compute swing range for premium/discount
        roll_high = df["high"].rolling(50, min_periods=10).max().values
        roll_low  = df["low"].rolling(50, min_periods=10).min().values

        fvgs: list[FVG] = []

        for i in range(2, n):
            h0, l0 = float(highs[i-2]), float(lows[i-2])
            h1, l1 = float(highs[i-1]), float(lows[i-1])
            h2, l2 = float(highs[i]),   float(lows[i])
            o1, c1 = float(opens[i-1]),  float(closes[i-1])
            mid_c  = float(closes[i])

            # Bullish FVG: gap between c0.high and c2.low
            if h0 < l2:
                gap_low  = h0
                gap_high = l2
                gap_size = gap_high - gap_low
                if gap_size / mid_c < MIN_GAP_PCT:
                    continue
                body1      = abs(c1 - o1)
                range1     = h1 - l1 or 1e-9
                momentum_ok = body1 / range1 >= MOMENTUM_RATIO

                rh = float(roll_high[i]) if not np.isnan(roll_high[i]) else gap_high
                rl = float(roll_low[i])  if not np.isnan(roll_low[i])  else gap_low
                swing_mid  = (rh + rl) / 2
                in_discount = gap_low < swing_mid

                fvg = FVG(
                    role=role, label=cfg["label"], tier=cfg["tier"],
                    kind="Bullish",
                    gap_low=gap_low, gap_high=gap_high,
                    timestamp=timestamps[i], c1_ts=timestamps[i-2],
                    momentum_ok=momentum_ok,
                    in_discount=in_discount,
                    bars_ago=0,
                )
                fvg = self._check_fill(fvg, df, i + 1)
                fvgs.append(fvg)

            # Bearish FVG: gap between c0.low and c2.high
            elif l0 > h2:
                gap_high = l0
                gap_low  = h2
                gap_size = gap_high - gap_low
                if gap_size / float(closes[i]) < MIN_GAP_PCT:
                    continue
                body1      = abs(c1 - o1)
                range1     = h1 - l1 or 1e-9
                momentum_ok = body1 / range1 >= MOMENTUM_RATIO

                rh = float(roll_high[i]) if not np.isnan(roll_high[i]) else gap_high
                rl = float(roll_low[i])  if not np.isnan(roll_low[i])  else gap_low
                swing_mid  = (rh + rl) / 2
                in_premium  = gap_high > swing_mid

                fvg = FVG(
                    role=role, label=cfg["label"], tier=cfg["tier"],
                    kind="Bearish",
                    gap_low=gap_low, gap_high=gap_high,
                    timestamp=timestamps[i], c1_ts=timestamps[i-2],
                    momentum_ok=momentum_ok,
                    in_premium=in_premium,
                    bars_ago=0,
                )
                fvg = self._check_fill(fvg, df, i + 1)
                fvgs.append(fvg)

        # Compute bars_ago for all gaps
        last_bar = n - 1
        for fvg in fvgs:
            try:
                bar_idx     = timestamps.index(fvg.timestamp)
                fvg.bars_ago = last_bar - bar_idx
            except ValueError:
                fvg.bars_ago = 999

        return fvgs

    @staticmethod
    def _check_fill(fvg: FVG, df: pd.DataFrame, start_idx: int) -> FVG:
        """Check whether the FVG was filled by subsequent price action."""
        for i in range(start_idx, len(df)):
            row   = df.iloc[i]
            close = float(row["close"])
            low   = float(row["low"])
            high  = float(row["high"])

            if fvg.kind == "Bullish":
                if close <= fvg.gap_low:
                    fvg.filled  = True
                    fvg.fill_ts = df.index[i]
                    break
                if low < fvg.gap_high:
                    fvg.partial_fill = True
            else:  # Bearish
                if close >= fvg.gap_high:
                    fvg.filled  = True
                    fvg.fill_ts = df.index[i]
                    break
                if high > fvg.gap_low:
                    fvg.partial_fill = True
        return fvg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CODES = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
_RESET = "\033[0m"


def _col_kind(kind: str) -> str:
    c = _CODES["green"] if kind == "Bullish" else _CODES["red"]
    return f"{c}{kind}{_RESET}"


def _header(t: str) -> None:
    print("=" * 60)
    print(f"  {t}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    from trading_bot.trend_analysis import TrendAnalyzer

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 62}\n  {sym}\n{'#' * 62}")
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data)
        ta.analyze_all()
        fvg  = FVGDetector(sym, ta.results)
        fvg.detect_all()
        price = ta.results["m15"].df["close"].iloc[-1] if "m15" in ta.results else None
        fvg.print_summary(current_price=price)
