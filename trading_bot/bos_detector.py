"""
trading_bot/bos_detector.py
============================
Break of Structure (BOS) detection.

What is a BOS?
--------------
A Break of Structure occurs when price decisively closes beyond a previous
swing point, signalling that the current market structure has shifted:

  Bullish BOS — price closes ABOVE a previous confirmed Swing High
                → buyers have taken control / uptrend continuation signal

  Bearish BOS — price closes BELOW a previous confirmed Swing Low
                → sellers have taken control / downtrend continuation signal

Usage:
    from trading_bot.bos_detector import BOSDetector
    detector = BOSDetector(df_with_swings)   # df must have run TrendAnalyzer.analyze()
    events = detector.detect()
    detector.summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from trading_bot.config import BOS as BOS_CONFIG


@dataclass
class BOSEvent:
    """Represents a single confirmed Break of Structure event."""

    timestamp: pd.Timestamp       # Candle where the BOS was confirmed
    direction: str                 # "Bullish" or "Bearish"
    broken_level: float            # Price of the swing point that was broken
    broken_at: pd.Timestamp        # When that swing point was formed
    close_price: float             # Close price that confirmed the break
    swing_label: str               # e.g. "HH", "HL", "LH", "LL"

    def __str__(self) -> str:
        return (
            f"[BOS {self.direction}] "
            f"confirmed @ {self.timestamp.strftime('%Y-%m-%d %H:%M')} "
            f"| broke {self.swing_label} level {self.broken_level:.2f} "
            f"(formed {self.broken_at.strftime('%Y-%m-%d %H:%M')}) "
            f"| close={self.close_price:.2f}"
        )


class BOSDetector:
    """
    Scans a TrendAnalyzer-enriched DataFrame for Break of Structure events.

    Parameters
    ----------
    df              : pd.DataFrame  — must contain columns added by TrendAnalyzer:
                                      is_swing_high, is_swing_low, swing_label
    swing_lookback  : int           — used to skip BOS checks near the edge
    confirmation    : int           — number of closes needed to confirm a break
                                      (currently 1 is standard)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        swing_lookback: int = BOS_CONFIG["swing_lookback"],
        confirmation: int = BOS_CONFIG["confirmation_closes"],
    ):
        required = {"is_swing_high", "is_swing_low", "swing_label"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"DataFrame is missing columns: {missing}. "
                "Run TrendAnalyzer.analyze() first."
            )
        self.df = df.copy()
        self.swing_lookback = swing_lookback
        self.confirmation = confirmation
        self.events: list[BOSEvent] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self) -> list[BOSEvent]:
        """
        Scan the DataFrame and return all detected BOS events.

        Algorithm
        ---------
        1. Walk candles left-to-right.
        2. Maintain a rolling list of the most recent confirmed swing highs
           and swing lows seen so far.
        3. At each candle, check if the close breaks above the latest swing
           high (bullish BOS) or below the latest swing low (bearish BOS).
        4. Record the event and optionally invalidate the level so it only
           fires once per swing point.
        """
        self.events = []
        pending_highs: list[tuple[pd.Timestamp, float, str]] = []  # (ts, price, label)
        pending_lows: list[tuple[pd.Timestamp, float, str]] = []

        # Track which levels already triggered a BOS to avoid double-counting
        used_highs: set[pd.Timestamp] = set()
        used_lows: set[pd.Timestamp] = set()

        for i, (ts, row) in enumerate(self.df.iterrows()):

            # ---- register new swing points --------------------------------
            if row["is_swing_high"]:
                label = row["swing_label"] if pd.notna(row["swing_label"]) else "SH"
                pending_highs.append((ts, row["high"], label))

            if row["is_swing_low"]:
                label = row["swing_label"] if pd.notna(row["swing_label"]) else "SL"
                pending_lows.append((ts, row["low"], label))

            # ---- check for bullish BOS (close > swing high) ---------------
            for sh_ts, sh_price, sh_label in reversed(pending_highs):
                if sh_ts >= ts:
                    continue   # can't break a future level
                if sh_ts in used_highs:
                    continue   # already fired
                if row["close"] > sh_price:
                    event = BOSEvent(
                        timestamp=ts,
                        direction="Bullish",
                        broken_level=sh_price,
                        broken_at=sh_ts,
                        close_price=row["close"],
                        swing_label=sh_label,
                    )
                    self.events.append(event)
                    used_highs.add(sh_ts)
                    break   # one BOS per candle per direction is enough

            # ---- check for bearish BOS (close < swing low) ----------------
            for sl_ts, sl_price, sl_label in reversed(pending_lows):
                if sl_ts >= ts:
                    continue
                if sl_ts in used_lows:
                    continue
                if row["close"] < sl_price:
                    event = BOSEvent(
                        timestamp=ts,
                        direction="Bearish",
                        broken_level=sl_price,
                        broken_at=sl_ts,
                        close_price=row["close"],
                        swing_label=sl_label,
                    )
                    self.events.append(event)
                    used_lows.add(sl_ts)
                    break

        return self.events

    def latest(self, n: int = 5) -> list[BOSEvent]:
        """Return the most recent n BOS events."""
        return self.events[-n:]

    def last_direction(self) -> str | None:
        """
        Return the direction of the most recent BOS event, or None if
        no events have been detected yet.
        """
        if not self.events:
            return None
        return self.events[-1].direction

    def as_dataframe(self) -> pd.DataFrame:
        """Convert detected events to a tidy DataFrame for analysis."""
        if not self.events:
            return pd.DataFrame()

        records = [
            {
                "timestamp": e.timestamp,
                "direction": e.direction,
                "broken_level": e.broken_level,
                "broken_at": e.broken_at,
                "close_price": e.close_price,
                "swing_label": e.swing_label,
            }
            for e in self.events
        ]
        return pd.DataFrame(records).set_index("timestamp")

    def summary(self) -> None:
        """Print a human-readable BOS summary."""
        total = len(self.events)
        bull = sum(1 for e in self.events if e.direction == "Bullish")
        bear = total - bull

        print("=" * 55)
        print("  BREAK OF STRUCTURE SUMMARY")
        print("=" * 55)
        print(f"  Total BOS events : {total}")
        print(f"  Bullish BOS      : {bull}")
        print(f"  Bearish BOS      : {bear}")
        print()

        if not self.events:
            print("  No BOS events detected.")
        else:
            print("  Last 5 events:")
            for e in self.latest(5):
                print(f"  {e}")
        print("=" * 55)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_ohlcv
    from trading_bot.trend_analysis import TrendAnalyzer

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 58}")
        print(f"  {sym}")
        print(f"{'#' * 58}")
        df = fetch_ohlcv(sym)
        ta = TrendAnalyzer(df)
        ta.analyze()

        detector = BOSDetector(ta.df)
        detector.detect()
        detector.summary()
