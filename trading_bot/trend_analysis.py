"""
trading_bot/trend_analysis.py
==============================
6-level multi-timeframe trend analysis.

Cascade: Weekly → Daily → 4H → 1H → 30M → 15M

Per timeframe:
  - EMA fast / slow alignment
  - Swing High / Swing Low detection
  - Market structure labels: HH, HL, LH, LL
  - Trend direction: Uptrend / Downtrend / Ranging

Cross-timeframe:
  - Per-tier bias  (macro / intermediate / entry)
  - Overall weighted bias
  - HTF confirmation gate

Usage:
    from trading_bot.trend_analysis import TrendAnalyzer
    ta = TrendAnalyzer("BTCUSD", data)   # data = DataFetcher output
    ta.analyze_all()
    ta.print_summary()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import (
    TIMEFRAME_ORDER,
    TIMEFRAMES,
    TIERS,
    TREND_PARAMS,
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SwingPoint:
    """A confirmed swing high or swing low."""
    timestamp: pd.Timestamp
    price: float
    kind: str    # "high" or "low"
    label: str   # "HH" | "HL" | "LH" | "LL" | "SH" | "SL"


@dataclass
class TimeframeTrend:
    """Full trend analysis result for a single timeframe."""
    role: str            # config key e.g. "weekly"
    label: str           # human label e.g. "Weekly"
    tier: str            # "macro" | "intermediate" | "entry"
    direction: str       # "Uptrend" | "Downtrend" | "Ranging"
    ema_fast: float
    ema_slow: float
    ema_signal: str      # "Bullish" | "Bearish" | "Neutral"
    swing_highs: list[SwingPoint] = field(default_factory=list)
    swing_lows:  list[SwingPoint] = field(default_factory=list)
    last_hh: Optional[SwingPoint] = None
    last_hl: Optional[SwingPoint] = None
    last_lh: Optional[SwingPoint] = None
    last_ll: Optional[SwingPoint] = None
    df: Optional[pd.DataFrame] = None   # enriched OHLCV


@dataclass
class TierBias:
    """Aggregated bias across the two timeframes within one tier."""
    tier: str            # "macro" | "intermediate" | "entry"
    bias: str            # "Bullish" | "Bearish" | "Neutral"
    uptrend_count: int   # how many TFs in this tier are Uptrend
    downtrend_count: int
    details: list[str] = field(default_factory=list)  # per-TF one-liners


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TrendAnalyzer:
    """
    Runs trend analysis on all 6 timeframes for one symbol.

    Parameters
    ----------
    symbol : str
    data   : dict[str, pd.DataFrame]  — output of DataFetcher.fetch_all_timeframes()
    """

    def __init__(self, symbol: str, data: dict[str, pd.DataFrame]):
        self.symbol = symbol
        self.data = {role: df.copy() for role, df in data.items()}
        self.results: dict[str, TimeframeTrend] = {}
        self.tier_biases: dict[str, TierBias] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_all(self) -> dict[str, TimeframeTrend]:
        """Run analysis on every timeframe. Call before anything else."""
        for role in TIMEFRAME_ORDER:
            if role in self.data:
                self.results[role] = self._analyze_one(role, self.data[role])
        self.tier_biases = self._compute_tier_biases()
        return self.results

    def overall_bias(self) -> str:
        """
        Weighted overall bias across all tiers.
        Tier weights: macro=3, intermediate=2, entry=1.
        Returns "Bullish", "Bearish", or "Neutral".
        """
        weights = {"macro": 3, "intermediate": 2, "entry": 1}
        score = 0
        total = 0
        for role, r in self.results.items():
            w = weights.get(r.tier, 1)
            total += w
            if r.direction == "Uptrend":
                score += w
            elif r.direction == "Downtrend":
                score -= w
        if total == 0:
            return "Neutral"
        ratio = score / total
        if ratio > 0.2:
            return "Bullish"
        if ratio < -0.2:
            return "Bearish"
        return "Neutral"

    def tier_bias(self, tier: str) -> str:
        """Return bias for a specific tier: "Bullish", "Bearish", or "Neutral"."""
        return self.tier_biases.get(tier, TierBias(tier, "Neutral", 0, 0)).bias

    def macro_confirmed(self) -> bool:
        """True when both Weekly AND Daily are NOT Ranging."""
        for role in TIERS["macro"]:
            if role in self.results and self.results[role].direction == "Ranging":
                return False
        return bool(self.results)

    def htf_aligned(self) -> bool:
        """True when macro tier bias matches intermediate tier bias (and neither is Neutral)."""
        mb = self.tier_bias("macro")
        ib = self.tier_bias("intermediate")
        return mb == ib and mb != "Neutral"

    def print_summary(self) -> None:
        """Print a structured 6-level trend report."""
        bias = self.overall_bias()
        _header(f"TREND ANALYSIS — {self.symbol}")
        print(f"  Overall Bias     : {_colorize(bias, BIAS_COLORS)}")
        print(f"  Macro Confirmed  : {'✓ Yes' if self.macro_confirmed() else '✗ No — macro is Ranging'}")
        print(f"  HTF Aligned      : {'✓ Yes (macro = intermediate)' if self.htf_aligned() else '✗ No mismatch'}")
        print()

        for tier_name, roles in TIERS.items():
            tb = self.tier_biases.get(tier_name)
            tier_bias_str = _colorize(tb.bias if tb else "Neutral", BIAS_COLORS)
            print(f"  ╔══ {tier_name.upper()} TIER  (bias: {tier_bias_str})")

            for role in roles:
                if role not in self.results:
                    continue
                r = self.results[role]
                dir_str = _colorize(r.direction, DIR_COLORS)
                last_close = r.df["close"].iloc[-1] if r.df is not None else 0.0
                ts = r.df.index[-1] if r.df is not None else "?"

                print(f"  ║")
                print(f"  ╠─ {r.label}  ({ts.strftime('%Y-%m-%d %H:%M') if hasattr(ts, 'strftime') else ts})")
                print(f"  ║   Direction : {dir_str}")
                print(f"  ║   Close     : {last_close:.2f}   EMA{TREND_PARAMS[role]['fast_ema']}: {r.ema_fast:.2f}  EMA{TREND_PARAMS[role]['slow_ema']}: {r.ema_slow:.2f}  ({r.ema_signal})")
                _print_swings(r.swing_highs[-3:], r.swing_lows[-3:])
            print(f"  ╚{'═' * 52}")
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — per-timeframe
    # ------------------------------------------------------------------

    def _analyze_one(self, role: str, df: pd.DataFrame) -> TimeframeTrend:
        p   = TREND_PARAMS[role]
        df  = df.copy()
        cfg = TIMEFRAMES[role]

        # EMAs
        df["ema_fast"] = df["close"].ewm(span=p["fast_ema"], adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=p["slow_ema"], adjust=False).mean()

        last       = df.iloc[-1]
        ema_fast   = float(last["ema_fast"])
        ema_slow   = float(last["ema_slow"])
        ema_signal = "Bullish" if ema_fast > ema_slow else ("Bearish" if ema_fast < ema_slow else "Neutral")

        # Swing detection
        n = p["swing_lookback"]
        df["is_swing_high"] = _mark_swing_highs(df["high"], n)
        df["is_swing_low"]  = _mark_swing_lows(df["low"],  n)
        df["swing_label"]   = pd.array([None] * len(df), dtype=object)

        swing_highs, swing_lows = _label_structure(df)
        direction = _classify_direction(ema_signal, swing_highs, swing_lows)

        def _last(pts: list[SwingPoint], lbl: str) -> Optional[SwingPoint]:
            hits = [p for p in pts if p.label == lbl]
            return hits[-1] if hits else None

        return TimeframeTrend(
            role=role,
            label=cfg["label"],
            tier=cfg["tier"],
            direction=direction,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            ema_signal=ema_signal,
            swing_highs=swing_highs,
            swing_lows=swing_lows,
            last_hh=_last(swing_highs, "HH"),
            last_hl=_last(swing_lows,  "HL"),
            last_lh=_last(swing_highs, "LH"),
            last_ll=_last(swing_lows,  "LL"),
            df=df,
        )

    def _compute_tier_biases(self) -> dict[str, TierBias]:
        biases: dict[str, TierBias] = {}
        for tier_name, roles in TIERS.items():
            up = dn = 0
            details: list[str] = []
            for role in roles:
                if role not in self.results:
                    continue
                d = self.results[role].direction
                lbl = self.results[role].label
                details.append(f"{lbl}: {d}")
                if d == "Uptrend":
                    up += 1
                elif d == "Downtrend":
                    dn += 1

            if up > dn:
                bias = "Bullish"
            elif dn > up:
                bias = "Bearish"
            elif up == dn and up > 0:
                bias = "Neutral"   # tied — needs more confluence
            else:
                bias = "Neutral"

            biases[tier_name] = TierBias(
                tier=tier_name,
                bias=bias,
                uptrend_count=up,
                downtrend_count=dn,
                details=details,
            )
        return biases


# ---------------------------------------------------------------------------
# Pure swing / structure functions
# ---------------------------------------------------------------------------

def _mark_swing_highs(highs: pd.Series, n: int) -> pd.Series:
    result = pd.Series(False, index=highs.index)
    arr = highs.values
    for i in range(n, len(arr) - n):
        window = arr[i - n: i + n + 1]
        if arr[i] == window.max() and arr[i] > arr[i - 1]:
            result.iloc[i] = True
    return result


def _mark_swing_lows(lows: pd.Series, n: int) -> pd.Series:
    result = pd.Series(False, index=lows.index)
    arr = lows.values
    for i in range(n, len(arr) - n):
        window = arr[i - n: i + n + 1]
        if arr[i] == window.min() and arr[i] < arr[i - 1]:
            result.iloc[i] = True
    return result


def _label_structure(
    df: pd.DataFrame,
) -> tuple[list[SwingPoint], list[SwingPoint]]:
    """Label each swing point HH/LH or HL/LL."""
    highs: list[SwingPoint] = []
    lows:  list[SwingPoint] = []
    prev_sh: Optional[float] = None
    prev_sl: Optional[float] = None

    for ts, row in df.iterrows():
        if row["is_swing_high"]:
            label = ("SH" if prev_sh is None else
                     "HH" if float(row["high"]) > prev_sh else "LH")
            highs.append(SwingPoint(ts, float(row["high"]), "high", label))
            df.at[ts, "swing_label"] = label
            prev_sh = float(row["high"])

        if row["is_swing_low"]:
            label = ("SL" if prev_sl is None else
                     "HL" if float(row["low"]) > prev_sl else "LL")
            lows.append(SwingPoint(ts, float(row["low"]), "low", label))
            df.at[ts, "swing_label"] = label
            prev_sl = float(row["low"])

    return highs, lows


def _classify_direction(
    ema_signal: str,
    swing_highs: list[SwingPoint],
    swing_lows:  list[SwingPoint],
) -> str:
    recent_h = {p.label for p in swing_highs[-4:]}
    recent_l = {p.label for p in swing_lows[-4:]}
    has_bull = bool(recent_h & {"HH"} and recent_l & {"HL"})
    has_bear = bool(recent_h & {"LH"} and recent_l & {"LL"})

    if ema_signal == "Bullish" and has_bull:
        return "Uptrend"
    if ema_signal == "Bearish" and has_bear:
        return "Downtrend"
    return "Ranging"


# ---------------------------------------------------------------------------
# Print / colour helpers
# ---------------------------------------------------------------------------

BIAS_COLORS = {"Bullish": "green", "Bearish": "red", "Neutral": "yellow"}
DIR_COLORS  = {"Uptrend": "green", "Downtrend": "red", "Ranging": "yellow"}
_CODES = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
_RESET = "\033[0m"


def _colorize(text: str, mapping: dict) -> str:
    return _CODES.get(mapping.get(text, ""), "") + text + _RESET


def _header(title: str) -> None:
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


def _print_swings(
    highs: list[SwingPoint],
    lows:  list[SwingPoint],
) -> None:
    def fmt(pts: list[SwingPoint]) -> str:
        if not pts:
            return "—"
        return "  ".join(
            f"{p.label}={p.price:.2f}({p.timestamp.strftime('%m-%d')})"
            for p in pts
        )
    print(f"  ║   Highs     : {fmt(highs)}")
    print(f"  ║   Lows      : {fmt(lows)}")


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    for sym in ["BTCUSD", "XAUUSD"]:
        data = fetch_symbol(sym)
        ta = TrendAnalyzer(sym, data)
        ta.analyze_all()
        ta.print_summary()
