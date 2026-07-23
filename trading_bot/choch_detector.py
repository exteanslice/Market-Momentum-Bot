"""
trading_bot/choch_detector.py
==============================
Change of Character (ChoCH) detection across all 6 timeframes.

What is a ChoCH?
----------------
A ChoCH is the FIRST break of structure AGAINST the current trend.
It fires earlier than a full BOS confirmation and warns of a potential reversal:

  In an Uptrend  → a ChoCH occurs when price closes BELOW the most recent
                   swing LOW (the first LL in a bullish structure)
                   → warns: "Character changing — bulls losing control"

  In a Downtrend → a ChoCH occurs when price closes ABOVE the most recent
                   swing HIGH (the first HH in a bearish structure)
                   → warns: "Character changing — bears losing control"

ChoCH vs BOS
------------
  BOS   = structure break IN THE DIRECTION of the current trend (continuation)
  ChoCH = structure break AGAINST the current trend (potential reversal)

  A full reversal typically goes:
    ChoCH (warning) → BOS in new direction (confirmation) → new trend

Cross-timeframe ChoCH alert
-----------------------------
  Most actionable when a LOWER timeframe shows a ChoCH while a HIGHER
  timeframe is still in the original trend direction.
  Example: HTF (4H) is Uptrend but 15M shows a ChoCH → early reversal warning.

Usage:
    from trading_bot.choch_detector import ChoCHDetector
    detector = ChoCHDetector("BTCUSD", ta.results)
    detector.detect_all()
    detector.print_summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TIERS
from trading_bot.trend_analysis import TimeframeTrend, SwingPoint


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ChoCHEvent:
    """A single Change of Character event on one timeframe."""
    role:          str           # config key e.g. "m15"
    label:         str           # human label e.g. "15M"
    tier:          str           # "macro" | "intermediate" | "entry"
    timestamp:     pd.Timestamp  # candle that confirmed the ChoCH
    direction:     str           # "Bullish ChoCH" or "Bearish ChoCH"
    broken_level:  float         # price of the swing point that was broken
    broken_label:  str           # label of the broken swing (e.g. "HL", "LH")
    broken_at:     pd.Timestamp  # when that swing was formed
    close_price:   float
    prior_trend:   str           # "Uptrend" or "Downtrend"

    @property
    def alert_text(self) -> str:
        arrow = "↓" if self.direction == "Bearish ChoCH" else "↑"
        return (
            f"[{arrow} ChoCH] {self.label} "
            f"@ {self.timestamp.strftime('%Y-%m-%d %H:%M')} — "
            f"prior trend was {self.prior_trend}, "
            f"broke {self.broken_label} {self.broken_level:.2f} "
            f"(formed {self.broken_at.strftime('%m-%d %H:%M')}) | "
            f"close={self.close_price:.2f}"
        )


@dataclass
class ChoCHAlert:
    """
    Cross-timeframe ChoCH conflict: a lower TF is showing a ChoCH
    against the higher TF's established trend — potential reversal warning.
    """
    htf_role:       str
    htf_label:      str
    htf_trend:      str          # e.g. "Uptrend"
    ltf_role:       str
    ltf_label:      str
    ltf_choch:      ChoCHEvent
    severity:       str          # "HIGH" | "MEDIUM" | "LOW"

    @property
    def message(self) -> str:
        return (
            f"⚠  ChoCH ALERT [{self.severity}]: "
            f"{self.htf_label} is {self.htf_trend} but "
            f"{self.ltf_label} shows {self.ltf_choch.direction} — "
            f"possible reversal developing"
        )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ChoCHDetector:
    """
    Detects ChoCH events on every timeframe and raises cross-timeframe
    conflict alerts when lower TFs contradict higher TF trends.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]  — from TrendAnalyzer.analyze_all()
    """

    def __init__(self, symbol: str, trend_results: dict[str, TimeframeTrend]):
        self.symbol        = symbol
        self.trend_results = trend_results
        self.events:  dict[str, list[ChoCHEvent]] = {}
        self.alerts:  list[ChoCHAlert]            = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[ChoCHEvent]]:
        """Detect ChoCH on every timeframe, then evaluate cross-TF conflicts."""
        self.events = {}
        for role in TIMEFRAME_ORDER:
            tr = self.trend_results.get(role)
            if tr is None or tr.df is None:
                continue
            self.events[role] = self._detect_one(role, tr)

        self.alerts = self._cross_tf_alerts()
        return self.events

    def latest(self, role: str, n: int = 3) -> list[ChoCHEvent]:
        return self.events.get(role, [])[-n:]

    def last_event(self, role: str) -> Optional[ChoCHEvent]:
        evts = self.events.get(role, [])
        return evts[-1] if evts else None

    def has_active_choch(self, role: str) -> bool:
        """
        True if the most recent ChoCH on this timeframe was fired AFTER the
        most recent swing point — meaning the character change is still fresh.
        """
        evt = self.last_event(role)
        if not evt:
            return False
        tr = self.trend_results.get(role)
        if tr is None:
            return False
        # Check if price has recovered back through the broken level
        df = tr.df
        recent = df[df.index > evt.timestamp]["close"]
        if recent.empty:
            return True
        if evt.direction == "Bearish ChoCH":
            # Bearish ChoCH is "active" while price stays below broken level
            return bool(recent.iloc[-1] < evt.broken_level)
        else:
            return bool(recent.iloc[-1] > evt.broken_level)

    def print_summary(self) -> None:
        """Print a complete ChoCH report."""
        _header(f"CHANGE OF CHARACTER (ChoCH) — {self.symbol}")

        for tier_name, roles in TIERS.items():
            print(f"  ╔══ {tier_name.upper()} TIER")
            for role in roles:
                evts = self.events.get(role, [])
                cfg  = TIMEFRAMES[role]
                tr   = self.trend_results.get(role)
                trend_dir = tr.direction if tr else "—"

                print(f"  ║")
                print(f"  ╠─ {cfg['label']}  (current trend: {_colorize(trend_dir, DIR_COLORS)})  │  ChoCH events: {len(evts)}")
                for e in self.latest(role, 3):
                    dir_c  = _colorize(e.direction, CHOCH_COLORS)
                    active = " [ACTIVE]" if self.has_active_choch(role) and e == self.last_event(role) else ""
                    print(
                        f"  ║     [{dir_c}]{active} "
                        f"{e.timestamp.strftime('%Y-%m-%d %H:%M')} │ "
                        f"broke {e.broken_label} {e.broken_level:.2f} "
                        f"(prior: {e.prior_trend}) │ "
                        f"close={e.close_price:.2f}"
                    )
                if not evts:
                    print(f"  ║     (no ChoCH events detected)")

            print(f"  ╚{'═' * 52}")
            print()

        # Cross-TF alerts
        if self.alerts:
            print(f"  ⚠  CROSS-TIMEFRAME ALERTS ({len(self.alerts)}):")
            for a in self.alerts:
                sev_c = _colorize(a.severity, {"HIGH": "red", "MEDIUM": "yellow", "LOW": "yellow"})
                print(f"     [{sev_c}] {a.message}")
        else:
            print("  ✓  No cross-timeframe ChoCH conflicts detected.")

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe ChoCH scan
    # ------------------------------------------------------------------

    def _detect_one(self, role: str, tr: TimeframeTrend) -> list[ChoCHEvent]:
        """
        Walk the DataFrame and detect the FIRST break against the running trend.

        Algorithm
        ---------
        Track a rolling "current trend" based on EMA alignment (updated per candle).
        Maintain the most recent swing high and swing low as the levels to watch.
        When the close crosses the opposing level, fire a ChoCH.
        Invalidate the old level and start tracking new ones.
        """
        df   = tr.df
        cfg  = TIMEFRAMES[role]
        evts: list[ChoCHEvent] = []

        # Build lists of confirmed swing points in chronological order
        all_highs: list[tuple[pd.Timestamp, float, str]] = []
        all_lows:  list[tuple[pd.Timestamp, float, str]] = []

        for ts, row in df.iterrows():
            if row.get("is_swing_high", False):
                lbl = row.get("swing_label") or "SH"
                all_highs.append((ts, float(row["high"]), str(lbl)))
            if row.get("is_swing_low", False):
                lbl = row.get("swing_label") or "SL"
                all_lows.append((ts, float(row["low"]), str(lbl)))

        # Determine running trend per candle (EMA signal is global — use it)
        ema_fast = df["ema_fast"].values
        ema_slow = df["ema_slow"].values
        timestamps = list(df.index)
        closes     = df["close"].values

        # Track active levels
        active_sh: Optional[tuple[pd.Timestamp, float, str]] = None
        active_sl: Optional[tuple[pd.Timestamp, float, str]] = None
        sh_idx = sl_idx = 0
        used_choch_ts: set[pd.Timestamp] = set()

        for i, ts in enumerate(timestamps):
            close  = float(closes[i])
            ef, es = float(ema_fast[i]), float(ema_slow[i])
            trend  = "Uptrend" if ef > es else ("Downtrend" if ef < es else "Ranging")

            # Advance active swing pointers up to (but not including) ts
            while sh_idx < len(all_highs) and all_highs[sh_idx][0] < ts:
                active_sh = all_highs[sh_idx]
                sh_idx += 1
            while sl_idx < len(all_lows) and all_lows[sl_idx][0] < ts:
                active_sl = all_lows[sl_idx]
                sl_idx += 1

            if trend == "Uptrend" and active_sl is not None:
                sl_ts, sl_price, sl_lbl = active_sl
                if close < sl_price and ts not in used_choch_ts:
                    evts.append(ChoCHEvent(
                        role=role, label=cfg["label"], tier=cfg["tier"],
                        timestamp=ts, direction="Bearish ChoCH",
                        broken_level=sl_price, broken_label=sl_lbl,
                        broken_at=sl_ts, close_price=close,
                        prior_trend="Uptrend",
                    ))
                    used_choch_ts.add(ts)

            elif trend == "Downtrend" and active_sh is not None:
                sh_ts, sh_price, sh_lbl = active_sh
                if close > sh_price and ts not in used_choch_ts:
                    evts.append(ChoCHEvent(
                        role=role, label=cfg["label"], tier=cfg["tier"],
                        timestamp=ts, direction="Bullish ChoCH",
                        broken_level=sh_price, broken_label=sh_lbl,
                        broken_at=sh_ts, close_price=close,
                        prior_trend="Downtrend",
                    ))
                    used_choch_ts.add(ts)

        return evts

    # ------------------------------------------------------------------
    # Private — cross-timeframe conflict alerts
    # ------------------------------------------------------------------

    def _cross_tf_alerts(self) -> list[ChoCHAlert]:
        """
        Compare each timeframe's latest ChoCH against the trend of timeframes
        above it. Alert when an active ChoCH contradicts a higher TF trend.

        Severity logic:
          HIGH   — ChoCH on entry TF contradicts macro TF trend
          MEDIUM — ChoCH on intermediate TF contradicts macro TF trend
          LOW    — ChoCH on entry TF contradicts intermediate TF trend
        """
        alerts: list[ChoCHAlert] = []

        checks = [
            # (ltf_role, htf_role, severity)
            ("m15", "weekly", "HIGH"),
            ("m15", "daily",  "HIGH"),
            ("m15", "h4",     "MEDIUM"),
            ("m30", "weekly", "HIGH"),
            ("m30", "daily",  "HIGH"),
            ("h1",  "weekly", "MEDIUM"),
            ("h4",  "weekly", "LOW"),
        ]

        for ltf_role, htf_role, severity in checks:
            ltf_tr   = self.trend_results.get(ltf_role)
            htf_tr   = self.trend_results.get(htf_role)
            ltf_evts = self.events.get(ltf_role, [])
            if not ltf_tr or not htf_tr or not ltf_evts:
                continue

            last_choch = ltf_evts[-1]
            htf_trend  = htf_tr.direction

            if htf_trend == "Ranging":
                continue

            conflict = (
                (htf_trend == "Uptrend"   and last_choch.direction == "Bearish ChoCH") or
                (htf_trend == "Downtrend" and last_choch.direction == "Bullish ChoCH")
            )

            if conflict and self.has_active_choch(ltf_role):
                alerts.append(ChoCHAlert(
                    htf_role=htf_role,
                    htf_label=TIMEFRAMES[htf_role]["label"],
                    htf_trend=htf_trend,
                    ltf_role=ltf_role,
                    ltf_label=TIMEFRAMES[ltf_role]["label"],
                    ltf_choch=last_choch,
                    severity=severity,
                ))

        # Deduplicate — keep highest severity per LTF role
        seen: dict[str, ChoCHAlert] = {}
        sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
        for a in alerts:
            key = a.ltf_role
            if key not in seen or sev_rank[a.severity] > sev_rank[seen[key].severity]:
                seen[key] = a

        return sorted(seen.values(), key=lambda a: sev_rank[a.severity], reverse=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CHOCH_COLORS = {"Bullish ChoCH": "green", "Bearish ChoCH": "red"}
DIR_COLORS   = {"Uptrend": "green", "Downtrend": "red", "Ranging": "yellow"}
_CODES       = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
_RESET       = "\033[0m"


def _colorize(text: str, mapping: dict) -> str:
    return _CODES.get(mapping.get(text, ""), "") + text + _RESET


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

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 62}\n  {sym}\n{'#' * 62}")
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data)
        ta.analyze_all()
        det  = ChoCHDetector(sym, ta.results)
        det.detect_all()
        det.print_summary()
