"""
trading_bot/bos_detector.py
============================
6-level multi-timeframe Break of Structure (BOS) detection.

Cascade: Weekly → Daily → 4H → 1H → 30M → 15M

What is a BOS?
--------------
  Bullish BOS — close breaks ABOVE a prior confirmed swing high
  Bearish BOS — close breaks BELOW a prior confirmed swing low

Tier evaluation:
  Each tier (macro / intermediate / entry) has its own BOS alignment.
  A full-cascade signal requires all 3 tiers pointing the same direction.

BOS strength:
  Strong — the broken swing was a HH (bullish) or LL (bearish)
  Normal — the broken swing was a LH (bullish) or HL (bearish)

Usage:
    from trading_bot.bos_detector import BOSDetector
    detector = BOSDetector("BTCUSD", ta.results)
    detector.detect_all()
    detector.print_summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import (
    TIMEFRAME_ORDER,
    TIMEFRAMES,
    TIERS,
    BOS_PARAMS,
)
from trading_bot.trend_analysis import TimeframeTrend


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BOSEvent:
    """A single confirmed Break of Structure on one timeframe."""
    role:              str            # config key e.g. "h4"
    label:             str            # human label e.g. "4H"
    tier:              str            # "macro" | "intermediate" | "entry"
    timestamp:         pd.Timestamp
    direction:         str            # "Bullish" | "Bearish"
    broken_level:      float
    broken_label:      str            # HH / LH / HL / LL of the broken point
    broken_at:         pd.Timestamp
    close_price:       float
    strength:          str            # "Strong" | "Normal"

    def one_line(self) -> str:
        sym = "▲" if self.direction == "Bullish" else "▼"
        return (
            f"[{sym} {self.direction:<8}] "
            f"{self.label:<6} "
            f"@ {self.timestamp.strftime('%Y-%m-%d %H:%M')} │ "
            f"broke {self.broken_label} {self.broken_level:.2f} "
            f"(formed {self.broken_at.strftime('%m-%d %H:%M')}) │ "
            f"close={self.close_price:.2f} [{self.strength}]"
        )


@dataclass
class TierBOS:
    """BOS alignment result for one tier (two timeframes)."""
    tier:         str
    direction:    str            # "Bullish" | "Bearish" | "Neutral" | "Mixed"
    roles_agree:  list[str]      # roles whose last BOS matches the tier direction
    roles_oppose: list[str]
    confirmed:    bool           # True when ≥1 TF in this tier agrees


@dataclass
class BOSCascade:
    """Full cross-tier BOS alignment (all 3 tiers evaluated)."""
    direction:         str            # dominant direction across tiers
    tiers_confirmed:   list[str]      # tiers that confirm the direction
    tiers_opposed:     list[str]
    confidence_score:  int            # 0–3 (one point per confirmed tier)
    has_macro_bos:     bool
    has_intermediate_bos: bool
    has_entry_bos:     bool

    @property
    def confidence_label(self) -> str:
        if self.confidence_score == 3:
            return "HIGH"
        if self.confidence_score == 2:
            return "MEDIUM"
        return "LOW"

    @property
    def full_cascade(self) -> bool:
        return self.confidence_score == 3


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class BOSDetector:
    """
    Detects BOS events across all 6 timeframes and evaluates tier-level and
    full-cascade alignment.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]  — from TrendAnalyzer.analyze_all()
    """

    def __init__(self, symbol: str, trend_results: dict[str, TimeframeTrend]):
        self.symbol        = symbol
        self.trend_results = trend_results
        self.events:       dict[str, list[BOSEvent]] = {}   # role → events
        self.tier_bos:     dict[str, TierBOS]         = {}
        self.cascade:      Optional[BOSCascade]        = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[BOSEvent]]:
        """
        Run BOS detection on every available timeframe, then evaluate
        tier alignment and full cascade.
        """
        self.events = {}
        for role in TIMEFRAME_ORDER:
            tr = self.trend_results.get(role)
            if tr is None or tr.df is None:
                continue
            self.events[role] = self._detect_one(role, tr)

        self.tier_bos = self._evaluate_tiers()
        self.cascade  = self._evaluate_cascade()
        return self.events

    def last_direction(self, role: str) -> Optional[str]:
        """Most recent BOS direction on a given role, or None."""
        evts = self.events.get(role, [])
        return evts[-1].direction if evts else None

    def latest(self, role: str, n: int = 4) -> list[BOSEvent]:
        return self.events.get(role, [])[-n:]

    def as_dataframe(self) -> pd.DataFrame:
        """All events across timeframes as a flat DataFrame."""
        rows = []
        for role, evts in self.events.items():
            for e in evts:
                rows.append({
                    "tier":          e.tier,
                    "timeframe":     e.label,
                    "timestamp":     e.timestamp,
                    "direction":     e.direction,
                    "broken_level":  e.broken_level,
                    "broken_label":  e.broken_label,
                    "close_price":   e.close_price,
                    "strength":      e.strength,
                })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("timestamp").sort_index()

    def print_summary(self) -> None:
        """Print a full 6-level BOS report with tier and cascade summary."""
        _header(f"BREAK OF STRUCTURE — {self.symbol}")

        for tier_name, roles in TIERS.items():
            tb = self.tier_bos.get(tier_name)
            tier_dir = tb.direction if tb else "Neutral"
            print(f"  ╔══ {tier_name.upper()} TIER  (BOS alignment: {_colorize(tier_dir, BIAS_COLORS)})")

            for role in roles:
                evts  = self.events.get(role, [])
                cfg   = TIMEFRAMES[role]
                bull  = sum(1 for e in evts if e.direction == "Bullish")
                bear  = len(evts) - bull
                last  = self.last_direction(role) or "—"

                print(f"  ║")
                print(f"  ╠─ {cfg['label']}   total={len(evts)}  (▲{bull}  ▼{bear})   last BOS: {_colorize(last, BIAS_COLORS)}")
                for e in self.latest(role, 3):
                    dir_c = _colorize(e.direction, BIAS_COLORS)
                    print(
                        f"  ║     [{dir_c}] "
                        f"{e.timestamp.strftime('%Y-%m-%d %H:%M')} │ "
                        f"broke {e.broken_label} {e.broken_level:.2f} │ "
                        f"close={e.close_price:.2f}  [{e.strength}]"
                    )
                if not evts:
                    print("  ║     (no events detected)")

            print(f"  ╚{'═' * 52}")
            print()

        # Cascade summary
        if self.cascade:
            c = self.cascade
            conf_c = _colorize(c.confidence_label, {"HIGH": "green", "MEDIUM": "yellow", "LOW": "red"})
            dir_c  = _colorize(c.direction, BIAS_COLORS)
            full   = "✓ FULL CASCADE" if c.full_cascade else "  partial"
            print(f"  CASCADE SUMMARY:")
            print(f"  Direction          : {dir_c}")
            print(f"  Confidence         : {conf_c}  ({c.confidence_score}/3 tiers aligned)  {full}")
            print(f"  Macro BOS          : {'✓' if c.has_macro_bos else '✗'}")
            print(f"  Intermediate BOS   : {'✓' if c.has_intermediate_bos else '✗'}")
            print(f"  Entry BOS          : {'✓' if c.has_entry_bos else '✗'}")
            if c.tiers_confirmed:
                print(f"  Tiers confirmed    : {', '.join(c.tiers_confirmed)}")
            if c.tiers_opposed:
                print(f"  Tiers opposed      : {', '.join(c.tiers_opposed)}")
        else:
            print("  CASCADE: No BOS events detected.")

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe BOS scan
    # ------------------------------------------------------------------

    def _detect_one(self, role: str, tr: TimeframeTrend) -> list[BOSEvent]:
        """
        Walk the enriched DataFrame candle-by-candle.
        Register swing highs/lows as they form; fire a BOS event the first
        time price closes beyond each level.
        """
        df    = tr.df
        cfg   = TIMEFRAMES[role]
        evts: list[BOSEvent] = []

        pending_highs: list[tuple[pd.Timestamp, float, str]] = []
        pending_lows:  list[tuple[pd.Timestamp, float, str]] = []
        used_h: set[pd.Timestamp] = set()
        used_l: set[pd.Timestamp] = set()

        for ts, row in df.iterrows():

            if row.get("is_swing_high", False):
                lbl = row.get("swing_label") or "SH"
                pending_highs.append((ts, float(row["high"]), str(lbl)))

            if row.get("is_swing_low", False):
                lbl = row.get("swing_label") or "SL"
                pending_lows.append((ts, float(row["low"]), str(lbl)))

            close = float(row["close"])

            # Bullish BOS — close > unbroken swing high
            for sh_ts, sh_price, sh_lbl in reversed(pending_highs):
                if sh_ts >= ts or sh_ts in used_h:
                    continue
                if close > sh_price:
                    evts.append(BOSEvent(
                        role=role, label=cfg["label"], tier=cfg["tier"],
                        timestamp=ts, direction="Bullish",
                        broken_level=sh_price, broken_label=sh_lbl,
                        broken_at=sh_ts, close_price=close,
                        strength="Strong" if sh_lbl == "HH" else "Normal",
                    ))
                    used_h.add(sh_ts)
                    break

            # Bearish BOS — close < unbroken swing low
            for sl_ts, sl_price, sl_lbl in reversed(pending_lows):
                if sl_ts >= ts or sl_ts in used_l:
                    continue
                if close < sl_price:
                    evts.append(BOSEvent(
                        role=role, label=cfg["label"], tier=cfg["tier"],
                        timestamp=ts, direction="Bearish",
                        broken_level=sl_price, broken_label=sl_lbl,
                        broken_at=sl_ts, close_price=close,
                        strength="Strong" if sl_lbl == "LL" else "Normal",
                    ))
                    used_l.add(sl_ts)
                    break

        return evts

    # ------------------------------------------------------------------
    # Private — tier and cascade evaluation
    # ------------------------------------------------------------------

    def _evaluate_tiers(self) -> dict[str, TierBOS]:
        tier_bos: dict[str, TierBOS] = {}
        for tier_name, roles in TIERS.items():
            votes: dict[str, list[str]] = {"Bullish": [], "Bearish": []}
            for role in roles:
                last = self.last_direction(role)
                if last in votes:
                    votes[last].append(role)

            bull_roles = votes["Bullish"]
            bear_roles = votes["Bearish"]

            if len(bull_roles) > len(bear_roles):
                direction = "Bullish"
                agree, oppose = bull_roles, bear_roles
            elif len(bear_roles) > len(bull_roles):
                direction = "Bearish"
                agree, oppose = bear_roles, bull_roles
            elif bull_roles and bear_roles:
                direction = "Mixed"
                agree, oppose = [], bull_roles + bear_roles
            else:
                direction = "Neutral"
                agree, oppose = [], []

            tier_bos[tier_name] = TierBOS(
                tier=tier_name,
                direction=direction,
                roles_agree=agree,
                roles_oppose=oppose,
                confirmed=bool(agree),
            )
        return tier_bos

    def _evaluate_cascade(self) -> Optional[BOSCascade]:
        votes: dict[str, list[str]] = {"Bullish": [], "Bearish": []}
        for tier_name, tb in self.tier_bos.items():
            if tb.direction in votes:
                votes[tb.direction].append(tier_name)

        bull_tiers = votes["Bullish"]
        bear_tiers = votes["Bearish"]

        if not bull_tiers and not bear_tiers:
            return None

        if len(bull_tiers) >= len(bear_tiers):
            win_dir, win_tiers, opp_tiers = "Bullish", bull_tiers, bear_tiers
        else:
            win_dir, win_tiers, opp_tiers = "Bearish", bear_tiers, bull_tiers

        return BOSCascade(
            direction=win_dir,
            tiers_confirmed=win_tiers,
            tiers_opposed=opp_tiers,
            confidence_score=len(win_tiers),
            has_macro_bos="macro"          in win_tiers,
            has_intermediate_bos="intermediate" in win_tiers,
            has_entry_bos="entry"          in win_tiers,
        )


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

BIAS_COLORS = {"Bullish": "green", "Bearish": "red", "Neutral": "yellow",
               "Mixed": "yellow", "HIGH": "green", "MEDIUM": "yellow", "LOW": "red"}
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


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    from trading_bot.trend_analysis import TrendAnalyzer

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 62}")
        print(f"  {sym}")
        print(f"{'#' * 62}")
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data)
        ta.analyze_all()
        det  = BOSDetector(sym, ta.results)
        det.detect_all()
        det.print_summary()
