"""
trading_bot/bos_detector.py
============================
Multi-timeframe Break of Structure (BOS) detection.

What is a BOS?
--------------
A Break of Structure occurs when price decisively closes beyond a confirmed
swing point, signalling that the market has shifted structure:

  Bullish BOS — close breaks ABOVE a previous Swing High
                → buyers took control; uptrend continuation or reversal signal

  Bearish BOS — close breaks BELOW a previous Swing Low
                → sellers took control; downtrend continuation or reversal signal

Multi-timeframe cascade:
  A BOS on the entry timeframe gains extra confluence weight when a BOS
  (or trend alignment) on the intermediate or trend timeframe agrees.

Usage:
    from trading_bot.bos_detector import BOSDetector
    detector = BOSDetector("BTCUSD", trend_results)
    all_events = detector.detect_all()
    detector.print_summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, BOS_PARAMS
from trading_bot.trend_analysis import TimeframeTrend, SwingPoint


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BOSEvent:
    """A single confirmed Break of Structure on one timeframe."""
    timeframe_role: str            # "trend", "intermediate", "entry"
    timeframe_label: str           # human label
    timestamp: pd.Timestamp        # candle that confirmed the break
    direction: str                 # "Bullish" or "Bearish"
    broken_level: float            # price of the swing point that was broken
    broken_swing_label: str        # HH / LH / HL / LL of the broken point
    broken_at: pd.Timestamp        # when that swing point was formed
    close_price: float             # confirming close price
    strength: str = "Normal"       # "Strong" if breaks a HH/LL, "Normal" otherwise

    def __str__(self) -> str:
        dir_sym = "▲" if self.direction == "Bullish" else "▼"
        return (
            f"[{dir_sym} BOS {self.direction:<8}] "
            f"{self.timeframe_label:<22} "
            f"@ {self.timestamp.strftime('%Y-%m-%d %H:%M')} | "
            f"broke {self.broken_swing_label} {self.broken_level:.2f} "
            f"(formed {self.broken_at.strftime('%m-%d %H:%M')}) | "
            f"close={self.close_price:.2f}  [{self.strength}]"
        )


@dataclass
class BOSCascade:
    """
    A cross-timeframe BOS alignment result.
    Groups BOS events across timeframes that share the same direction.
    """
    direction: str                           # "Bullish" or "Bearish"
    events: list[BOSEvent] = field(default_factory=list)
    timeframes_aligned: list[str] = field(default_factory=list)
    confluence_score: int = 0

    @property
    def is_high_confluence(self) -> bool:
        return self.confluence_score >= 2

    @property
    def has_htf_confirmation(self) -> bool:
        return "trend" in self.timeframes_aligned

    def __str__(self) -> str:
        tfs = " + ".join(self.timeframes_aligned)
        c = "★ HIGH" if self.is_high_confluence else "  LOW"
        htf = "✓ HTF" if self.has_htf_confirmation else "✗ LTF only"
        return (
            f"[CASCADE {self.direction}] "
            f"confluence={self.confluence_score} {c} | "
            f"{htf} | timeframes: {tfs}"
        )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class BOSDetector:
    """
    Detects BOS events on every timeframe and evaluates cross-timeframe
    confluence (cascade alignment).

    Parameters
    ----------
    symbol         : str
    trend_results  : dict[str, TimeframeTrend]  — output of TrendAnalyzer.analyze_all()
    """

    def __init__(self, symbol: str, trend_results: dict[str, TimeframeTrend]):
        self.symbol = symbol
        self.trend_results = trend_results
        self.events_by_tf: dict[str, list[BOSEvent]] = {}
        self.cascade: Optional[BOSCascade] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[BOSEvent]]:
        """
        Run BOS detection on every available timeframe.
        Automatically evaluates cascade confluence afterward.

        Returns
        -------
        dict  role → list[BOSEvent]
        """
        self.events_by_tf = {}
        for role in TIMEFRAME_ORDER:
            if role not in self.trend_results:
                continue
            tr = self.trend_results[role]
            if tr.df is None:
                continue
            events = self._detect_one(role, tr)
            self.events_by_tf[role] = events

        self.cascade = self._evaluate_cascade()
        return self.events_by_tf

    def latest_events(self, role: str, n: int = 5) -> list[BOSEvent]:
        """Return the n most recent BOS events for a timeframe role."""
        return self.events_by_tf.get(role, [])[-n:]

    def last_direction(self, role: str) -> Optional[str]:
        """Direction of the most recent BOS on the given timeframe, or None."""
        events = self.events_by_tf.get(role, [])
        return events[-1].direction if events else None

    def all_events_as_dataframe(self) -> pd.DataFrame:
        """Flatten all events across timeframes into a single DataFrame."""
        rows = []
        for role, events in self.events_by_tf.items():
            for e in events:
                rows.append({
                    "timeframe": e.timeframe_label,
                    "timestamp": e.timestamp,
                    "direction": e.direction,
                    "broken_level": e.broken_level,
                    "broken_swing_label": e.broken_swing_label,
                    "close_price": e.close_price,
                    "strength": e.strength,
                })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("timestamp").sort_index()

    def print_summary(self) -> None:
        """Print a full BOS report across all timeframes."""
        _header(f"BREAK OF STRUCTURE — {self.symbol}")

        for role in TIMEFRAME_ORDER:
            events = self.events_by_tf.get(role, [])
            tf_label = TIMEFRAMES[role]["label"]
            bull = sum(1 for e in events if e.direction == "Bullish")
            bear = len(events) - bull

            print(f"  ┌─ {tf_label}")
            print(f"  │  Total: {len(events)}  (▲ Bullish: {bull}  ▼ Bearish: {bear})")

            recent = events[-4:]
            if recent:
                print(f"  │  Recent:")
                for e in recent:
                    dir_c = _color(e.direction, {"Bullish": "green", "Bearish": "red"})
                    print(
                        f"  │    [{dir_c}] "
                        f"{e.timestamp.strftime('%Y-%m-%d %H:%M')} | "
                        f"broke {e.broken_swing_label} {e.broken_level:.2f} | "
                        f"close={e.close_price:.2f} [{e.strength}]"
                    )
            else:
                print("  │  No BOS events detected.")
            print()

        # Cascade summary
        if self.cascade:
            c = self.cascade
            c_color = _color(c.direction, {"Bullish": "green", "Bearish": "red"})
            hl = "★ HIGH CONFLUENCE" if c.is_high_confluence else "  Low confluence"
            htf = "✓ HTF confirmed" if c.has_htf_confirmation else "✗ LTF only (no HTF confirmation)"
            print(f"  CASCADE ALIGNMENT:")
            print(f"  Direction    : {c_color}")
            print(f"  Confluence   : {c.confluence_score}/3  {hl}")
            print(f"  HTF Status   : {htf}")
            print(f"  Timeframes   : {', '.join(c.timeframes_aligned) or 'None'}")
        else:
            print("  CASCADE: No consistent BOS direction across timeframes.")

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe detection
    # ------------------------------------------------------------------

    def _detect_one(self, role: str, tr: TimeframeTrend) -> list[BOSEvent]:
        """
        Scan a single timeframe's enriched DataFrame for BOS events.

        Strategy
        --------
        Walk candles chronologically. Maintain a live register of confirmed
        swing highs and lows seen so far. At each candle:
          • If close > any unbroken swing high → Bullish BOS
          • If close < any unbroken swing low  → Bearish BOS
        Each swing level fires at most once.
        """
        df = tr.df
        events: list[BOSEvent] = []

        # Pending levels: (timestamp, price, swing_label)
        pending_highs: list[tuple[pd.Timestamp, float, str]] = []
        pending_lows: list[tuple[pd.Timestamp, float, str]] = []
        broken_high_ts: set[pd.Timestamp] = set()
        broken_low_ts: set[pd.Timestamp] = set()

        for ts, row in df.iterrows():
            # Register newly confirmed swing points
            if row.get("is_swing_high", False):
                lbl = row.get("swing_label") or "SH"
                pending_highs.append((ts, float(row["high"]), str(lbl)))

            if row.get("is_swing_low", False):
                lbl = row.get("swing_label") or "SL"
                pending_lows.append((ts, float(row["low"]), str(lbl)))

            close = float(row["close"])

            # Bullish BOS — close breaks above a prior swing high
            for sh_ts, sh_price, sh_lbl in reversed(pending_highs):
                if sh_ts >= ts or sh_ts in broken_high_ts:
                    continue
                if close > sh_price:
                    strength = "Strong" if sh_lbl == "HH" else "Normal"
                    events.append(BOSEvent(
                        timeframe_role=role,
                        timeframe_label=TIMEFRAMES[role]["label"],
                        timestamp=ts,
                        direction="Bullish",
                        broken_level=sh_price,
                        broken_swing_label=sh_lbl,
                        broken_at=sh_ts,
                        close_price=close,
                        strength=strength,
                    ))
                    broken_high_ts.add(sh_ts)
                    break  # one Bullish BOS per candle

            # Bearish BOS — close breaks below a prior swing low
            for sl_ts, sl_price, sl_lbl in reversed(pending_lows):
                if sl_ts >= ts or sl_ts in broken_low_ts:
                    continue
                if close < sl_price:
                    strength = "Strong" if sl_lbl == "LL" else "Normal"
                    events.append(BOSEvent(
                        timeframe_role=role,
                        timeframe_label=TIMEFRAMES[role]["label"],
                        timestamp=ts,
                        direction="Bearish",
                        broken_level=sl_price,
                        broken_swing_label=sl_lbl,
                        broken_at=sl_ts,
                        close_price=close,
                        strength=strength,
                    ))
                    broken_low_ts.add(sl_ts)
                    break  # one Bearish BOS per candle

        return events

    # ------------------------------------------------------------------
    # Private — cascade / confluence evaluation
    # ------------------------------------------------------------------

    def _evaluate_cascade(self) -> Optional[BOSCascade]:
        """
        Check whether the most recent BOS direction on each timeframe agrees.
        Returns a BOSCascade summarising the alignment.
        """
        direction_votes: dict[str, list[str]] = {"Bullish": [], "Bearish": []}

        for role in TIMEFRAME_ORDER:
            last = self.last_direction(role)
            if last in direction_votes:
                direction_votes[last].append(role)

        # Pick the direction with more agreeing timeframes
        bull_tfs = direction_votes["Bullish"]
        bear_tfs = direction_votes["Bearish"]

        if not bull_tfs and not bear_tfs:
            return None

        if len(bull_tfs) >= len(bear_tfs):
            winning_dir = "Bullish"
            winning_tfs = bull_tfs
        else:
            winning_dir = "Bearish"
            winning_tfs = bear_tfs

        events = []
        for role in winning_tfs:
            events.extend(self.events_by_tf.get(role, []))

        return BOSCascade(
            direction=winning_dir,
            events=events,
            timeframes_aligned=winning_tfs,
            confluence_score=len(winning_tfs),
        )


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


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    from trading_bot.trend_analysis import TrendAnalyzer

    for sym in ["BTCUSD", "XAUUSD"]:
        data = fetch_symbol(sym)
        ta = TrendAnalyzer(sym, data)
        ta.analyze_all()

        detector = BOSDetector(sym, ta.results)
        detector.detect_all()
        detector.print_summary()
