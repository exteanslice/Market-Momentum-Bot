"""
trading_bot/trend_analysis.py
==============================
Multi-timeframe trend analysis:
  - Exponential Moving Averages (EMA)
  - Swing High / Swing Low detection
  - Market structure labelling: HH, HL, LH, LL
  - Trend direction classification per timeframe
  - Cross-timeframe trend summary

Usage:
    from trading_bot.trend_analysis import TrendAnalyzer
    ta = TrendAnalyzer("BTCUSD", data)   # data = dict from DataFetcher
    results = ta.analyze_all()
    ta.print_summary()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TREND_PARAMS


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SwingPoint:
    """A confirmed swing high or swing low."""
    timestamp: pd.Timestamp
    price: float
    kind: str          # "high" or "low"
    label: str         # "HH", "HL", "LH", "LL", or "SH"/"SL" (first point)


@dataclass
class TimeframeTrend:
    """Trend analysis result for a single timeframe."""
    role: str                          # "trend", "intermediate", "entry"
    label: str                         # human label e.g. "4H Trend"
    direction: str                     # "Uptrend", "Downtrend", "Ranging"
    ema_fast: float
    ema_slow: float
    ema_signal: str                    # "Bullish", "Bearish", "Neutral"
    swing_highs: list[SwingPoint] = field(default_factory=list)
    swing_lows: list[SwingPoint] = field(default_factory=list)
    last_hh: Optional[SwingPoint] = None
    last_ll: Optional[SwingPoint] = None
    last_hl: Optional[SwingPoint] = None
    last_lh: Optional[SwingPoint] = None
    df: Optional[pd.DataFrame] = None  # enriched OHLCV


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class TrendAnalyzer:
    """
    Runs trend analysis on all timeframes for one symbol.

    Parameters
    ----------
    symbol : str                          — e.g. "BTCUSD"
    data   : dict[str, pd.DataFrame]      — output of DataFetcher.fetch_all_timeframes()
    """

    def __init__(self, symbol: str, data: dict[str, pd.DataFrame]):
        self.symbol = symbol
        self.data = {role: df.copy() for role, df in data.items()}
        self.results: dict[str, TimeframeTrend] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_all(self) -> dict[str, TimeframeTrend]:
        """Run analysis on every timeframe. Returns results dict."""
        for role in TIMEFRAME_ORDER:
            if role not in self.data:
                continue
            self.results[role] = self._analyze_one(role, self.data[role])
        return self.results

    def overall_bias(self) -> str:
        """
        Aggregate bias across all analyzed timeframes.

        Returns "Bullish", "Bearish", or "Neutral" based on majority vote
        weighted by timeframe importance (trend counts double).
        """
        weights = {"trend": 2, "intermediate": 1, "entry": 1}
        score = 0
        total_weight = 0
        for role, result in self.results.items():
            w = weights.get(role, 1)
            total_weight += w
            if result.direction == "Uptrend":
                score += w
            elif result.direction == "Downtrend":
                score -= w

        if total_weight == 0:
            return "Neutral"
        ratio = score / total_weight
        if ratio > 0.3:
            return "Bullish"
        if ratio < -0.3:
            return "Bearish"
        return "Neutral"

    def htf_confirmed(self) -> bool:
        """
        True when the highest timeframe (trend) is NOT ranging.
        This is the primary filter — only trade when the macro trend is clear.
        """
        if "trend" not in self.results:
            return False
        return self.results["trend"].direction != "Ranging"

    def print_summary(self) -> None:
        """Print a structured multi-timeframe trend report."""
        bias = self.overall_bias()
        bias_color = _color(bias, {"Bullish": "green", "Bearish": "red", "Neutral": "yellow"})

        _header(f"TREND ANALYSIS — {self.symbol}")
        print(f"  Overall Bias : {bias_color}")
        print(f"  HTF Confirmed: {'✓ Yes' if self.htf_confirmed() else '✗ No (Ranging)'}")
        print()

        for role in TIMEFRAME_ORDER:
            if role not in self.results:
                continue
            r = self.results[role]
            dir_color = _color(
                r.direction,
                {"Uptrend": "green", "Downtrend": "red", "Ranging": "yellow"},
            )
            last_close = r.df["close"].iloc[-1] if r.df is not None else 0.0
            print(f"  ┌─ {r.label} ({'HTF' if role == 'trend' else 'MTF' if role == 'intermediate' else 'LTF'}) ")
            print(f"  │  Direction  : {dir_color}")
            print(f"  │  Close      : {last_close:.2f}")
            print(f"  │  EMA Fast   : {r.ema_fast:.2f}  ({r.ema_signal})")
            print(f"  │  EMA Slow   : {r.ema_slow:.2f}")
            _print_swings("  │  Last Highs ", r.swing_highs[-3:])
            _print_swings("  │  Last Lows  ", r.swing_lows[-3:])
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — per-timeframe analysis
    # ------------------------------------------------------------------

    def _analyze_one(self, role: str, df: pd.DataFrame) -> TimeframeTrend:
        params = TREND_PARAMS[role]
        df = df.copy()

        # EMAs
        df["ema_fast"] = df["close"].ewm(span=params["fast_ema"], adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=params["slow_ema"], adjust=False).mean()

        last = df.iloc[-1]
        ema_fast = float(last["ema_fast"])
        ema_slow = float(last["ema_slow"])
        ema_signal = "Bullish" if ema_fast > ema_slow else "Bearish" if ema_fast < ema_slow else "Neutral"

        # Swing detection
        n = params["swing_lookback"]
        df["is_swing_high"] = _mark_swing_highs(df["high"], n)
        df["is_swing_low"] = _mark_swing_lows(df["low"], n)

        # Structure labelling
        df["swing_label"] = pd.array([None] * len(df), dtype=object)
        swing_highs, swing_lows = _label_structure(df)

        # Trend direction
        direction = _classify_direction(ema_signal, swing_highs, swing_lows)

        # Bucket labelled points
        def _last(points: list[SwingPoint], lbl: str) -> Optional[SwingPoint]:
            hits = [p for p in points if p.label == lbl]
            return hits[-1] if hits else None

        result = TimeframeTrend(
            role=role,
            label=TIMEFRAMES[role]["label"],
            direction=direction,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            ema_signal=ema_signal,
            swing_highs=swing_highs,
            swing_lows=swing_lows,
            last_hh=_last(swing_highs, "HH"),
            last_ll=_last(swing_lows, "LL"),
            last_hl=_last(swing_lows, "HL"),
            last_lh=_last(swing_highs, "LH"),
            df=df,
        )
        return result


# ---------------------------------------------------------------------------
# Pure functions (stateless helpers)
# ---------------------------------------------------------------------------

def _mark_swing_highs(highs: pd.Series, n: int) -> pd.Series:
    """True where the high is the maximum over a [n, n] window."""
    result = pd.Series(False, index=highs.index)
    arr = highs.values
    for i in range(n, len(arr) - n):
        window = arr[i - n: i + n + 1]
        if arr[i] == window.max() and arr[i] > arr[i - 1]:
            result.iloc[i] = True
    return result


def _mark_swing_lows(lows: pd.Series, n: int) -> pd.Series:
    """True where the low is the minimum over a [n, n] window."""
    result = pd.Series(False, index=lows.index)
    arr = lows.values
    for i in range(n, len(arr) - n):
        window = arr[i - n: i + n + 1]
        if arr[i] == window.min() and arr[i] < arr[i - 1]:
            result.iloc[i] = True
    return result


def _label_structure(df: pd.DataFrame) -> tuple[list[SwingPoint], list[SwingPoint]]:
    """
    Walk the DataFrame chronologically and label each swing point as
    HH / LH (swing highs) or HL / LL (swing lows).
    Returns two lists: swing_highs, swing_lows.
    """
    swing_highs: list[SwingPoint] = []
    swing_lows: list[SwingPoint] = []
    prev_sh_price: Optional[float] = None
    prev_sl_price: Optional[float] = None

    for ts, row in df.iterrows():
        if row["is_swing_high"]:
            if prev_sh_price is None:
                label = "SH"  # first swing high — no comparison yet
            else:
                label = "HH" if row["high"] > prev_sh_price else "LH"
            sp = SwingPoint(timestamp=ts, price=float(row["high"]), kind="high", label=label)
            swing_highs.append(sp)
            df.at[ts, "swing_label"] = label
            prev_sh_price = float(row["high"])

        if row["is_swing_low"]:
            if prev_sl_price is None:
                label = "SL"
            else:
                label = "HL" if row["low"] > prev_sl_price else "LL"
            sp = SwingPoint(timestamp=ts, price=float(row["low"]), kind="low", label=label)
            swing_lows.append(sp)
            df.at[ts, "swing_label"] = label
            prev_sl_price = float(row["low"])

    return swing_highs, swing_lows


def _classify_direction(
    ema_signal: str,
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
) -> str:
    """
    Combine EMA alignment with market structure labels to classify direction.

    Uptrend   : EMA bullish AND recent structure shows HH + HL
    Downtrend : EMA bearish AND recent structure shows LH + LL
    Ranging   : conflicting or insufficient signals
    """
    recent_high_labels = {p.label for p in swing_highs[-4:]}
    recent_low_labels = {p.label for p in swing_lows[-4:]}

    has_bullish_structure = bool(
        recent_high_labels & {"HH"} and recent_low_labels & {"HL"}
    )
    has_bearish_structure = bool(
        recent_high_labels & {"LH"} and recent_low_labels & {"LL"}
    )

    if ema_signal == "Bullish" and has_bullish_structure:
        return "Uptrend"
    if ema_signal == "Bearish" and has_bearish_structure:
        return "Downtrend"
    return "Ranging"


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _header(title: str) -> None:
    w = 58
    print("=" * w)
    print(f"  {title}")
    print("=" * w)


def _divider() -> None:
    print("=" * 58)


def _color(text: str, mapping: dict[str, str]) -> str:
    codes = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
    reset = "\033[0m"
    c = codes.get(mapping.get(text, ""), "")
    return f"{c}{text}{reset}"


def _print_swings(label: str, points: list[SwingPoint]) -> None:
    if not points:
        print(f"{label}: —")
        return
    parts = []
    for p in points:
        parts.append(
            f"{p.label}={p.price:.2f} "
            f"({p.timestamp.strftime('%m-%d %H:%M')})"
        )
    print(f"{label}: {',  '.join(parts)}")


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
