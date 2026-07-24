"""
trading_bot/order_blocks.py
============================
High-quality Order Block (OB) detection across all 6 timeframes.

What is an Order Block?
-----------------------
An Order Block is the last opposing candle immediately BEFORE a BOS.
It marks the zone where institutional orders were placed.

  Bullish OB — last BEARISH candle before a Bullish BOS
  Bearish OB — last BULLISH candle before a Bearish BOS

High-Quality Filter (5 criteria, scored 0–5)
--------------------------------------------
  1. Strong body    — candle body ≥ 50 % of its range (not a doji/shadow)
  2. Meaningful size— OB range ≥ 0.5 × ATR(14) at that point
  3. Near a swing   — OB formed within 5 bars of a swing high/low
  4. Zone alignment — Bullish OB in Discount zone; Bearish OB in Premium zone
  5. Strong BOS     — BOS candle closed ≥ 0.3 % beyond the broken level

Only OBs with quality score ≥ 3 are retained as high-quality.

Premium / Discount Zones (Fibonacci-based)
-------------------------------------------
Uses the last significant swing range (50-bar high → 50-bar low):
  Extreme Discount  < 38.2 %   of range
  Discount          38.2 – 50 %
  Equilibrium       50 %
  Premium           50 – 61.8 %
  Extreme Premium   > 61.8 %

Mitigation
----------
An OB is mitigated when price trades through its 50 % midpoint.

Usage:
    from trading_bot.order_blocks import OrderBlockDetector
    ob = OrderBlockDetector("BTCUSD", ta.results, bos_events)
    ob.detect_all()
    ob.print_summary()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TIERS
from trading_bot.trend_analysis import TimeframeTrend
from trading_bot.bos_detector import BOSEvent

# ---------------------------------------------------------------------------
# Quality threshold
# ---------------------------------------------------------------------------
MIN_QUALITY_SCORE = 3   # 0–5; only OBs at or above this are high-quality
ATR_PERIOD        = 14
SWING_PROXIMITY   = 5   # bars — OB must be within this many bars of a swing

# Fibonacci zone thresholds (as fraction of range from low)
FIB_38  = 0.382
FIB_50  = 0.500
FIB_618 = 0.618


# ---------------------------------------------------------------------------
# Premium / Discount helper
# ---------------------------------------------------------------------------

def zone_position(price: float, range_high: float, range_low: float) -> str:
    """
    Return the Fibonacci zone label for a price within [range_low, range_high].
    Used both here and by main.py's signal gate.
    """
    span = range_high - range_low
    if span <= 0:
        return "Equilibrium"
    frac = (price - range_low) / span
    if frac >= FIB_618:
        return "Extreme Premium"
    if frac >= FIB_50:
        return "Premium"
    if frac >= FIB_38:
        return "Equilibrium"
    if frac >= 0:
        return "Discount"
    return "Extreme Discount"


def market_range(df: pd.DataFrame, lookback: int = 50) -> tuple[float, float]:
    """Return (high, low) of the last `lookback` bars — the current swing range."""
    recent = df.tail(lookback)
    return float(recent["high"].max()), float(recent["low"].min())


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OrderBlock:
    """A single Order Block zone with quality scoring."""
    role:          str
    label:         str
    tier:          str
    kind:          str           # "Bullish" | "Bearish"
    ob_high:       float
    ob_low:        float
    ob_open:       float
    ob_close:      float
    ob_timestamp:  pd.Timestamp
    bos_timestamp: pd.Timestamp
    bos_level:     float
    quality_score: int  = 0      # 0–5
    score_detail:  dict = field(default_factory=dict)
    mitigated:     bool = False
    mitigation_ts: Optional[pd.Timestamp] = None
    in_discount:   bool = False
    in_premium:    bool = False
    zone_label:    str  = "Equilibrium"

    @property
    def midpoint(self) -> float:
        return (self.ob_high + self.ob_low) / 2

    @property
    def zone_str(self) -> str:
        return f"{self.ob_low:.2f} — {self.ob_high:.2f}"

    @property
    def quality_stars(self) -> str:
        return "★" * self.quality_score + "☆" * (5 - self.quality_score)

    @property
    def is_high_quality(self) -> bool:
        return self.quality_score >= MIN_QUALITY_SCORE and not self.mitigated

    @property
    def status(self) -> str:
        if self.mitigated:
            return "Mitigated"
        q = f"HQ [{self.quality_stars}]" if self.is_high_quality else f"LQ [{self.quality_stars}]"
        zone = ""
        if self.in_discount:
            zone = " Discount"
        elif self.in_premium:
            zone = " Premium"
        return q + zone

    def price_in_zone(self, price: float) -> bool:
        return self.ob_low <= price <= self.ob_high

    def is_near_zone(self, price: float, pct: float = 0.005) -> bool:
        buffer = self.ob_high * pct
        return (self.ob_low - buffer) <= price <= (self.ob_high + buffer)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class OrderBlockDetector:
    """
    Identifies high-quality Order Block zones from confirmed BOS events.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]
    bos_events    : dict[str, list[BOSEvent]]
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
        """Find OBs on every timeframe, score quality, check mitigation."""
        self.blocks = {}
        for role in TIMEFRAME_ORDER:
            tr   = self.trend_results.get(role)
            evts = self.bos_events.get(role, [])
            if tr is None or tr.df is None:
                continue
            self.blocks[role] = self._detect_one(role, tr, evts)
        return self.blocks

    def active(self, role: str, high_quality_only: bool = False) -> list[OrderBlock]:
        blocks = [b for b in self.blocks.get(role, []) if not b.mitigated]
        if high_quality_only:
            blocks = [b for b in blocks if b.is_high_quality]
        return blocks

    def hq_bullish(self, price: float) -> list[OrderBlock]:
        """All active high-quality Bullish OBs near current price."""
        result = []
        for role in TIMEFRAME_ORDER:
            for b in self.active(role, high_quality_only=True):
                if b.kind == "Bullish" and b.is_near_zone(price):
                    result.append(b)
        return result

    def hq_bearish(self, price: float) -> list[OrderBlock]:
        """All active high-quality Bearish OBs near current price."""
        result = []
        for role in TIMEFRAME_ORDER:
            for b in self.active(role, high_quality_only=True):
                if b.kind == "Bearish" and b.is_near_zone(price):
                    result.append(b)
        return result

    def nearest(self, role: str, price: float) -> Optional[OrderBlock]:
        active = self.active(role)
        if not active:
            return None
        return min(active, key=lambda b: abs(b.midpoint - price))

    def entry_zones(self, price: float, high_quality_only: bool = True) -> list[OrderBlock]:
        result = []
        for role in TIMEFRAME_ORDER:
            for b in self.active(role, high_quality_only=high_quality_only):
                if b.is_near_zone(price):
                    result.append(b)
        return result

    def market_zone(self, role: str = "h4") -> tuple[str, float, float]:
        """
        Return (zone_label, range_high, range_low) for the given timeframe.
        Used by the signal gate to determine premium/discount.
        """
        tr = self.trend_results.get(role)
        if tr is None or tr.df is None:
            return ("Equilibrium", 0.0, 0.0)
        rh, rl = market_range(tr.df, lookback=50)
        return (zone_position(0.0, rh, rl), rh, rl)   # label at price=0 is placeholder

    def print_summary(self, current_price: Optional[float] = None) -> None:
        _header(f"ORDER BLOCKS (High-Quality Filter) — {self.symbol}")

        if current_price:
            hq_bull = self.hq_bullish(current_price)
            hq_bear = self.hq_bearish(current_price)
            if hq_bull or hq_bear:
                print(f"  🎯 Price {current_price:.2f} is near {len(hq_bull)+len(hq_bear)} HQ Order Block(s)!")
                for b in hq_bull:
                    print(f"     ✅ {b.label} BULLISH OB  {b.zone_str}  {b.quality_stars}  {b.zone_label}")
                for b in hq_bear:
                    print(f"     🔴 {b.label} BEARISH OB  {b.zone_str}  {b.quality_stars}  {b.zone_label}")
                print()

            # Print current market zone
            try:
                tr_h4 = self.trend_results.get("h4")
                if tr_h4 and tr_h4.df is not None:
                    rh, rl = market_range(tr_h4.df)
                    zlabel = zone_position(current_price, rh, rl)
                    frac   = (current_price - rl) / (rh - rl) * 100 if rh > rl else 50
                    print(f"  📊 Market Zone (4H): {zlabel}  ({frac:.1f}% of range {rl:.2f}–{rh:.2f})")
                    print()
            except Exception:
                pass

        for tier_name, roles in TIERS.items():
            print(f"  ╔══ {tier_name.upper()} TIER")
            for role in roles:
                blocks = self.blocks.get(role, [])
                hq     = [b for b in blocks if b.is_high_quality]
                cfg    = TIMEFRAMES[role]
                print(f"  ║")
                print(f"  ╠─ {cfg['label']}  total={len(blocks)}  high-quality={len(hq)}  active={len(self.active(role))}")

                shown = sorted(blocks[-6:], key=lambda b: (b.mitigated, b.quality_score < MIN_QUALITY_SCORE, -b.ob_timestamp.value))
                for b in shown[:4]:
                    kind_c = _col_kind(b.kind)
                    near   = " ← NEAR" if current_price and b.is_near_zone(current_price) else ""
                    print(
                        f"  ║     [{kind_c}] {b.ob_timestamp.strftime('%m-%d %H:%M')} "
                        f"zone={b.zone_str}  {b.quality_stars}  [{b.status}]{near}"
                    )
                if not blocks:
                    print("  ║     (no order blocks detected)")

            print(f"  ╚{'═' * 52}")
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe detection
    # ------------------------------------------------------------------

    def _detect_one(
        self,
        role:  str,
        tr:    TimeframeTrend,
        evts:  list[BOSEvent],
    ) -> list[OrderBlock]:
        df  = tr.df.copy()
        cfg = TIMEFRAMES[role]

        df["bullish"] = df["close"] > df["open"]

        # Compute ATR(14)
        prev_c  = df["close"].shift(1)
        tr_vals = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_c).abs(),
            (df["low"]  - prev_c).abs(),
        ], axis=1).max(axis=1)
        df["atr"] = tr_vals.ewm(span=ATR_PERIOD, adjust=False).mean()

        # Swing markers for proximity check
        is_sh = df.get("is_swing_high", pd.Series(False, index=df.index))
        is_sl = df.get("is_swing_low",  pd.Series(False, index=df.index))

        blocks: list[OrderBlock] = []

        for bos in evts:
            pre_bos = df[df.index < bos.timestamp]
            if len(pre_bos) < 3:
                continue

            atr_val = float(pre_bos["atr"].iloc[-1]) if not np.isnan(pre_bos["atr"].iloc[-1]) else 0.0

            if bos.direction == "Bullish":
                bearish_c = pre_bos[~pre_bos["bullish"]]
                if bearish_c.empty:
                    continue
                ob_candle = bearish_c.iloc[-1]
                ob_ts     = bearish_c.index[-1]
                ob_high   = float(ob_candle["high"])
                ob_low    = float(ob_candle["low"])
                kind      = "Bullish"
            else:
                bullish_c = pre_bos[pre_bos["bullish"]]
                if bullish_c.empty:
                    continue
                ob_candle = bullish_c.iloc[-1]
                ob_ts     = bullish_c.index[-1]
                ob_high   = float(ob_candle["high"])
                ob_low    = float(ob_candle["low"])
                kind      = "Bearish"

            # --- Quality scoring ---
            score   = 0
            detail  = {}

            # 1. Strong body
            body  = abs(float(ob_candle["close"]) - float(ob_candle["open"]))
            rng   = ob_high - ob_low or 1e-9
            body_ratio = body / rng
            detail["body_ratio"] = round(body_ratio, 2)
            if body_ratio >= 0.50:
                score += 1; detail["strong_body"] = True
            else:
                detail["strong_body"] = False

            # 2. Meaningful size (≥ 0.5 × ATR)
            detail["ob_range"] = round(ob_high - ob_low, 4)
            detail["atr"]      = round(atr_val, 4)
            if atr_val > 0 and (ob_high - ob_low) >= 0.5 * atr_val:
                score += 1; detail["size_ok"] = True
            else:
                detail["size_ok"] = False

            # 3. Near a swing point
            ob_pos = list(pre_bos.index).index(ob_ts) if ob_ts in list(pre_bos.index) else -1
            near_swing = False
            if ob_pos >= 0:
                window = pre_bos.iloc[max(0, ob_pos - SWING_PROXIMITY): ob_pos + SWING_PROXIMITY + 1]
                near_swing = bool(is_sh[window.index].any() or is_sl[window.index].any())
            detail["near_swing"] = near_swing
            if near_swing:
                score += 1

            # 4. Zone alignment (discount for bullish, premium for bearish)
            rh, rl = market_range(pre_bos)
            zlabel = zone_position(ob_low, rh, rl)
            detail["zone"] = zlabel
            in_discount = zlabel in ("Discount", "Extreme Discount")
            in_premium  = zlabel in ("Premium", "Extreme Premium")
            if (kind == "Bullish" and in_discount) or (kind == "Bearish" and in_premium):
                score += 1; detail["zone_aligned"] = True
            else:
                detail["zone_aligned"] = False

            # 5. Strong BOS (close ≥ 0.3 % beyond broken level)
            bos_strength = abs(bos.close_at_break - bos.broken_level) / bos.broken_level if hasattr(bos, "close_at_break") else 0.0
            detail["bos_strength"] = round(bos_strength, 4)
            if bos_strength >= 0.003 or (bos.strength == "Strong"):
                score += 1; detail["strong_bos"] = True
            else:
                detail["strong_bos"] = False

            ob = OrderBlock(
                role=role, label=cfg["label"], tier=cfg["tier"],
                kind=kind,
                ob_high=ob_high, ob_low=ob_low,
                ob_open=float(ob_candle["open"]),
                ob_close=float(ob_candle["close"]),
                ob_timestamp=ob_ts,
                bos_timestamp=bos.timestamp,
                bos_level=bos.broken_level,
                quality_score=score,
                score_detail=detail,
                in_discount=in_discount,
                in_premium=in_premium,
                zone_label=zlabel,
            )

            post_bos = df[df.index > bos.timestamp]
            ob = self._check_mitigation(ob, post_bos)
            blocks.append(ob)

        return blocks

    @staticmethod
    def _check_mitigation(ob: OrderBlock, post_df: pd.DataFrame) -> OrderBlock:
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
