"""
trading_bot/trend_analysis.py
==============================
Trend analysis tools:
  - Exponential Moving Averages (EMA)
  - Swing Highs and Swing Lows detection
  - Trend direction classification (Uptrend / Downtrend / Ranging)
  - Higher Highs / Higher Lows / Lower Highs / Lower Lows labelling

Usage:
    from trading_bot.trend_analysis import TrendAnalyzer
    ta = TrendAnalyzer(df)
    ta.analyze()
    print(ta.trend_direction())
"""

import pandas as pd
import numpy as np
from trading_bot.config import TREND


class TrendAnalyzer:
    """
    Attaches trend-related columns to a price DataFrame and exposes
    helper methods for querying the current market structure.

    Parameters
    ----------
    df            : pd.DataFrame  — OHLCV data (output of data_fetcher)
    fast_period   : int           — EMA fast period (default from config)
    slow_period   : int           — EMA slow period (default from config)
    swing_lookback: int           — bars each side to confirm a swing pivot
    """

    def __init__(
        self,
        df: pd.DataFrame,
        fast_period: int = TREND["fast_ma"],
        slow_period: int = TREND["slow_ma"],
        swing_lookback: int = TREND["swing_lookback"],
    ):
        self.df = df.copy()
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.swing_lookback = swing_lookback
        self._analyzed = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self) -> pd.DataFrame:
        """
        Run all calculations and return the enriched DataFrame.
        Call this once before using any other method.
        """
        self._add_emas()
        self._detect_swing_highs()
        self._detect_swing_lows()
        self._label_market_structure()
        self._analyzed = True
        return self.df

    def trend_direction(self) -> str:
        """
        Return the current trend direction as a string:
          "Uptrend"   — fast EMA above slow EMA AND last swing structure is HH/HL
          "Downtrend" — fast EMA below slow EMA AND last swing structure is LH/LL
          "Ranging"   — EMAs flat or conflicting signals
        """
        self._require_analysis()
        last = self.df.iloc[-1]

        ema_bull = last["ema_fast"] > last["ema_slow"]
        ema_bear = last["ema_fast"] < last["ema_slow"]

        # Look at the last few confirmed swing labels
        recent = self.df.dropna(subset=["swing_label"]).tail(4)
        labels = recent["swing_label"].tolist()

        has_hh_hl = any(l in ("HH", "HL") for l in labels)
        has_ll_lh = any(l in ("LL", "LH") for l in labels)

        if ema_bull and has_hh_hl and not has_ll_lh:
            return "Uptrend"
        if ema_bear and has_ll_lh and not has_hh_hl:
            return "Downtrend"
        return "Ranging"

    def latest_swing_highs(self, n: int = 3) -> pd.DataFrame:
        """Return the last n confirmed swing highs."""
        self._require_analysis()
        return self.df[self.df["is_swing_high"]].tail(n)

    def latest_swing_lows(self, n: int = 3) -> pd.DataFrame:
        """Return the last n confirmed swing lows."""
        self._require_analysis()
        return self.df[self.df["is_swing_low"]].tail(n)

    def summary(self) -> None:
        """Print a human-readable summary of the current trend state."""
        self._require_analysis()
        direction = self.trend_direction()
        last = self.df.iloc[-1]
        last_date = self.df.index[-1]

        print("=" * 50)
        print(f"  TREND SUMMARY  ({last_date.strftime('%Y-%m-%d %H:%M')})")
        print("=" * 50)
        print(f"  Direction  : {direction}")
        print(f"  Close      : {last['close']:.2f}")
        print(f"  EMA {self.fast_period:>3}    : {last['ema_fast']:.2f}")
        print(f"  EMA {self.slow_period:>3}    : {last['ema_slow']:.2f}")
        print()
        print("  Last swing highs:")
        for ts, row in self.latest_swing_highs(3).iterrows():
            print(f"    {ts.strftime('%Y-%m-%d %H:%M')}  high={row['high']:.2f}  [{row.get('swing_label', '')}]")
        print("  Last swing lows:")
        for ts, row in self.latest_swing_lows(3).iterrows():
            print(f"    {ts.strftime('%Y-%m-%d %H:%M')}  low={row['low']:.2f}  [{row.get('swing_label', '')}]")
        print("=" * 50)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _require_analysis(self):
        if not self._analyzed:
            raise RuntimeError("Call analyze() first.")

    def _add_emas(self):
        self.df["ema_fast"] = self.df["close"].ewm(span=self.fast_period, adjust=False).mean()
        self.df["ema_slow"] = self.df["close"].ewm(span=self.slow_period, adjust=False).mean()

    def _detect_swing_highs(self):
        """
        A candle is a swing high if its 'high' is the highest among
        (swing_lookback) candles on each side.
        """
        n = self.swing_lookback
        highs = self.df["high"]
        is_swing = pd.Series(False, index=self.df.index)

        for i in range(n, len(self.df) - n):
            window = highs.iloc[i - n : i + n + 1]
            if highs.iloc[i] == window.max():
                is_swing.iloc[i] = True

        self.df["is_swing_high"] = is_swing

    def _detect_swing_lows(self):
        """
        A candle is a swing low if its 'low' is the lowest among
        (swing_lookback) candles on each side.
        """
        n = self.swing_lookback
        lows = self.df["low"]
        is_swing = pd.Series(False, index=self.df.index)

        for i in range(n, len(self.df) - n):
            window = lows.iloc[i - n : i + n + 1]
            if lows.iloc[i] == window.min():
                is_swing.iloc[i] = True

        self.df["is_swing_low"] = is_swing

    def _label_market_structure(self):
        """
        Walk through confirmed swing points in chronological order and
        label each one:
          HH — Higher High   (new swing high above the previous swing high)
          HL — Higher Low    (new swing low above the previous swing low)
          LH — Lower High    (new swing high below the previous swing high)
          LL — Lower Low     (new swing low below the previous swing low)
        """
        self.df["swing_label"] = pd.array([None] * len(self.df), dtype=object)

        prev_sh = None   # previous swing high price
        prev_sl = None   # previous swing low price

        for idx, row in self.df.iterrows():
            if row["is_swing_high"]:
                if prev_sh is not None:
                    label = "HH" if row["high"] > prev_sh else "LH"
                    self.df.at[idx, "swing_label"] = label
                prev_sh = row["high"]

            if row["is_swing_low"]:
                if prev_sl is not None:
                    label = "HL" if row["low"] > prev_sl else "LL"
                    self.df.at[idx, "swing_label"] = label
                prev_sl = row["low"]


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_ohlcv

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 55}")
        print(f"  {sym}")
        print(f"{'#' * 55}")
        df = fetch_ohlcv(sym)
        ta = TrendAnalyzer(df)
        ta.analyze()
        ta.summary()
