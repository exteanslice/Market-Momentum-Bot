"""
trading_bot/main.py
====================
6-level multi-timeframe trading bot — analysis and signals only.
No live trading.

Cascade hierarchy
-----------------
  Weekly  ┐  MACRO tier        → establishes dominant bias
  Daily   ┘
  4H      ┐  INTERMEDIATE tier → trend direction + BOS momentum
  1H      ┘
  30M     ┐  ENTRY tier        → pre-entry filter + trigger
  15M     ┘

Signal logic (all 3 tiers must agree for a HIGH-confidence trade):
  BUY  = macro Bullish + intermediate Bullish BOS + entry Bullish BOS (LTF trigger)
  SELL = macro Bearish + intermediate Bearish BOS + entry Bearish BOS (LTF trigger)
  WAIT = any tier missing, ranging, or conflicting

Run
---
    python -m trading_bot.main
    python trading_bot/main.py
"""

from __future__ import annotations

import os
import sys
import pandas as pd
from datetime import datetime, timezone
from dataclasses import dataclass, field

from trading_bot.config import (
    SYMBOLS,
    TIMEFRAME_ORDER,
    TIMEFRAMES,
    TIERS,
    SIGNAL_THRESHOLDS,
)
from trading_bot.data_fetcher import fetch_symbol
from trading_bot.trend_analysis import TrendAnalyzer
from trading_bot.bos_detector import BOSDetector, BOSCascade

SIGNALS_DIR = "signals"


# ---------------------------------------------------------------------------
# Signal dataclass
# ---------------------------------------------------------------------------

@dataclass
class TradingSignal:
    symbol:            str
    action:            str        # "BUY" | "SELL" | "WAIT"
    confidence:        str        # "HIGH" | "MEDIUM" | "LOW"
    tiers_confirmed:   int        # 0–3
    macro_bias:        str
    intermediate_bias: str
    entry_bias:        str
    cascade_direction: str
    overall_bias:      str
    last_close:        float
    reasons:           list[str] = field(default_factory=list)
    tf_directions:     dict[str, str] = field(default_factory=dict)
    tf_bos:            dict[str, str] = field(default_factory=dict)
    timestamp:         str = ""

    # ---- colours (terminal only) ----------------------------------------
    @property
    def _action_col(self) -> str:
        c = {"BUY": "\033[92m", "SELL": "\033[91m", "WAIT": "\033[93m"}
        return c.get(self.action, "") + self.action + "\033[0m"

    @property
    def _conf_col(self) -> str:
        c = {"HIGH": "\033[92m", "MEDIUM": "\033[93m", "LOW": "\033[91m"}
        return c.get(self.confidence, "") + self.confidence + "\033[0m"

    def to_dict(self) -> dict:
        d: dict = {
            "timestamp":         self.timestamp,
            "symbol":            self.symbol,
            "action":            self.action,
            "confidence":        self.confidence,
            "tiers_confirmed":   self.tiers_confirmed,
            "overall_bias":      self.overall_bias,
            "cascade_direction": self.cascade_direction,
            "last_close":        round(self.last_close, 4),
            "macro_bias":        self.macro_bias,
            "intermediate_bias": self.intermediate_bias,
            "entry_bias":        self.entry_bias,
            "reasons":           " | ".join(self.reasons),
        }
        for role in TIMEFRAME_ORDER:
            lbl = TIMEFRAMES[role]["label"]
            d[f"trend_{lbl}"]   = self.tf_directions.get(role, "—")
            d[f"bos_{lbl}"]     = self.tf_bos.get(role, "—")
        return d


# ---------------------------------------------------------------------------
# Signal engine
# ---------------------------------------------------------------------------

def build_signal(
    symbol:   str,
    ta:       TrendAnalyzer,
    detector: BOSDetector,
) -> TradingSignal:
    """
    Combine 6-level trend + BOS results into a single actionable signal.

    3-tier gate
    -----------
    Tier 1 (Macro)        : Weekly + Daily trend bias must agree.
    Tier 2 (Intermediate) : 4H + 1H BOS cascade must confirm macro direction.
    Tier 3 (Entry)        : 30M or 15M must show a BOS in the same direction
                            to act as the actual entry trigger.

    Confidence
    ----------
    HIGH   = all 3 tiers confirmed
    MEDIUM = 2 tiers confirmed
    LOW    = 1 tier confirmed → WAIT
    """
    cascade: BOSCascade | None = detector.cascade

    macro_bias  = ta.tier_bias("macro")
    int_bias    = ta.tier_bias("intermediate")   # trend direction tier
    entry_bias  = ta.tier_bias("entry")          # trend direction tier
    overall     = ta.overall_bias()

    cascade_dir = cascade.direction if cascade else "Neutral"
    tier_bos    = detector.tier_bos

    macro_bos_dir = tier_bos.get("macro",        None)
    int_bos_dir   = tier_bos.get("intermediate", None)
    entry_bos_dir = tier_bos.get("entry",        None)

    macro_bos   = macro_bos_dir.direction        if macro_bos_dir   else "Neutral"
    int_bos     = int_bos_dir.direction          if int_bos_dir     else "Neutral"
    entry_bos   = entry_bos_dir.direction        if entry_bos_dir   else "Neutral"

    # Last BOS on the true entry TF (15M)
    ltf_bos = detector.last_direction("m15") or "—"
    mtf_bos = detector.last_direction("m30") or "—"

    tf_directions = {role: r.direction for role, r in ta.results.items()}
    tf_bos        = {role: (detector.last_direction(role) or "—") for role in TIMEFRAME_ORDER}

    last_close = 0.0
    for role in ["m15", "m30", "h1", "h4"]:
        r = ta.results.get(role)
        if r and r.df is not None:
            last_close = float(r.df["close"].iloc[-1])
            break

    reasons:    list[str] = []
    action      = "WAIT"
    confidence  = "LOW"

    # -----------------------------------------------------------------------
    # Count how many tiers are aligned in each direction
    # -----------------------------------------------------------------------

    def _tier_agrees(trend_bias: str, bos_dir: str, direction: str) -> bool:
        """A tier 'agrees' with a direction when both its trend and BOS point that way."""
        trend_ok = trend_bias == direction or trend_bias == (
            "Bullish" if direction == "Bullish" else "Bearish"
        )
        bos_ok = bos_dir == direction
        return trend_ok and bos_ok

    for target_dir in ("Bullish", "Bearish"):
        action_str = "BUY" if target_dir == "Bullish" else "SELL"
        opposite   = "Bearish" if target_dir == "Bullish" else "Bullish"

        # Macro tier: trend bias (Weekly + Daily) — no BOS requirement at macro level
        macro_ok = macro_bias == target_dir

        # Intermediate tier: 4H+1H trend bias AND BOS cascade
        inter_ok = (int_bias == target_dir) and (int_bos == target_dir)

        # Entry tier: 30M or 15M BOS confirmed
        entry_ok = entry_bos == target_dir

        tiers_ok = sum([macro_ok, inter_ok, entry_ok])

        if tiers_ok == 0:
            continue   # try the other direction

        # Build the signal
        if macro_ok:
            reasons.append(
                f"Macro ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['macro'])}): "
                f"bias = {target_dir}"
            )
        else:
            reasons.append(
                f"Macro not confirmed (bias={macro_bias}) — trade requires macro alignment"
            )

        if inter_ok:
            reasons.append(
                f"Intermediate ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['intermediate'])}): "
                f"trend={int_bias}, BOS={int_bos} ✓"
            )
        else:
            reasons.append(
                f"Intermediate not confirmed — trend={int_bias}, BOS={int_bos}"
            )

        if entry_ok:
            reasons.append(
                f"Entry ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['entry'])}): "
                f"BOS={entry_bos}  15M={ltf_bos}  30M={mtf_bos} ✓"
            )
        else:
            reasons.append(
                f"Entry not triggered yet — 30M BOS={mtf_bos}, 15M BOS={ltf_bos}"
            )

        # Determine confidence and action
        if tiers_ok >= SIGNAL_THRESHOLDS["HIGH"]:      # 3
            action     = action_str
            confidence = "HIGH"
        elif tiers_ok >= SIGNAL_THRESHOLDS["MEDIUM"]:  # 2
            if entry_ok:
                # Entry triggered with only 2 tiers — still tradeable
                action     = action_str
                confidence = "MEDIUM"
            else:
                action = "WAIT"
                confidence = "LOW"
                reasons.append("Entry tier not triggered — wait for LTF BOS confirmation")
        else:
            action     = "WAIT"
            confidence = "LOW"
            reasons.append(f"Only {tiers_ok}/3 tiers confirmed — insufficient confluence")

        break   # only process the dominant direction

    if not reasons:
        reasons.append(
            f"No directional alignment — macro={macro_bias}, "
            f"intermediate trend={int_bias}, BOS cascade={cascade_dir}"
        )

    return TradingSignal(
        symbol=symbol,
        action=action,
        confidence=confidence,
        tiers_confirmed=sum([
            macro_bias in ("Bullish", "Bearish"),
            int_bos in ("Bullish", "Bearish"),
            entry_bos in ("Bullish", "Bearish"),
        ]),
        macro_bias=macro_bias,
        intermediate_bias=int_bias,
        entry_bias=entry_bos,
        cascade_direction=cascade_dir,
        overall_bias=overall,
        last_close=last_close,
        reasons=reasons,
        tf_directions=tf_directions,
        tf_bos=tf_bos,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# ---------------------------------------------------------------------------
# Per-symbol pipeline
# ---------------------------------------------------------------------------

def run_symbol(symbol: str) -> TradingSignal:
    _banner(f"  {symbol}  —  {SYMBOLS[symbol]['description']}")

    # 1. Fetch
    print(f"\n[1/3] Fetching 6 timeframes ...")
    print()
    data = fetch_symbol(symbol, verbose=True)

    # 2. Trend
    print(f"\n[2/3] Trend analysis (Weekly → Daily → 4H → 1H → 30M → 15M) ...")
    ta = TrendAnalyzer(symbol, data)
    ta.analyze_all()
    ta.print_summary()

    # 3. BOS
    print(f"\n[3/3] Break of Structure detection ...")
    detector = BOSDetector(symbol, ta.results)
    detector.detect_all()
    detector.print_summary()

    # Signal
    sig = build_signal(symbol, ta, detector)
    _print_signal(sig)
    return sig


# ---------------------------------------------------------------------------
# Signal print
# ---------------------------------------------------------------------------

def _print_signal(sig: TradingSignal) -> None:
    W = 66
    _box_line  = "─" * (W - 2)
    _tier_line = "─" * (W - 2)

    print("┌" + _box_line + "┐")
    _row(f"  FINAL SIGNAL  [{sig.symbol}]  →  {sig._action_col}", W)
    _row(f"  Confidence: {sig._conf_col}   ({sig.tiers_confirmed}/3 tiers confirmed)", W)
    _row(f"  Close: {sig.last_close:.4f}   Bias: {sig.overall_bias}   Cascade: {sig.cascade_direction}", W)
    print("├" + _tier_line + "┤")

    # Per-tier table
    tier_labels = {
        "macro":        f"MACRO       ({' + '.join(TIMEFRAMES[r]['label'] for r in TIERS['macro'])})",
        "intermediate": f"INTERMEDIATE({' + '.join(TIMEFRAMES[r]['label'] for r in TIERS['intermediate'])})",
        "entry":        f"ENTRY       ({' + '.join(TIMEFRAMES[r]['label'] for r in TIERS['entry'])})",
    }
    tier_vals = {
        "macro":        sig.macro_bias,
        "intermediate": sig.intermediate_bias,
        "entry":        sig.entry_bias,
    }
    for tier, lbl in tier_labels.items():
        v = tier_vals[tier]
        check = "✓" if v in ("Bullish", "Bearish") else "–"
        _row(f"  {check} {lbl:<38} {_col(v)}", W)

    print("├" + _tier_line + "┤")

    # Reasons
    for r in sig.reasons:
        for line in _wrap(r, W - 4):
            _row(f"  {line}", W)

    print("├" + _tier_line + "┤")

    # Per-TF mini table
    _row(f"  {'TF':<8} {'Tier':<14} {'Trend':<14} {'Last BOS'}", W)
    _row(f"  {'─'*7} {'─'*13} {'─'*13} {'─'*10}", W)
    for role in TIMEFRAME_ORDER:
        lbl  = TIMEFRAMES[role]["label"]
        tier = TIMEFRAMES[role]["tier"]
        d    = sig.tf_directions.get(role, "—")
        b    = sig.tf_bos.get(role, "—")
        _row(f"  {lbl:<8} {tier:<14} {d:<14} {b}", W)

    print("└" + _box_line + "┘")
    print()


def _row(content: str, width: int) -> None:
    """Print a box row, stripping ANSI for length calculation."""
    import re
    clean = re.sub(r'\033\[[0-9;]*m', '', content)
    pad   = max(0, width - 2 - len(clean))
    print(f"│{content}{' ' * pad}│")


def _col(text: str) -> str:
    codes = {"Bullish": "\033[92m", "Bearish": "\033[91m", "Neutral": "\033[93m",
             "Mixed": "\033[93m"}
    return codes.get(text, "") + text + "\033[0m"


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines or [""]


# ---------------------------------------------------------------------------
# Final summary + CSV
# ---------------------------------------------------------------------------

def print_final_summary(signals: list[TradingSignal]) -> None:
    W = 80
    print("\n\n" + "=" * W)
    print("  FINAL SIGNAL SUMMARY — ALL SYMBOLS")
    print("=" * W)
    hdr = f"  {'Symbol':<10} {'Action':<6} {'Conf.':<8} {'Macro':<10} {'Inter.':<10} {'Entry':<10} {'Cascade'}"
    print(hdr)
    print(f"  {'─'*9} {'─'*5} {'─'*7} {'─'*9} {'─'*9} {'─'*9} {'─'*9}")
    for s in signals:
        print(
            f"  {s.symbol:<10} {s.action:<6} {s.confidence:<8} "
            f"{s.macro_bias:<10} {s.intermediate_bias:<10} "
            f"{s.entry_bias:<10} {s.cascade_direction} ({s.tiers_confirmed}/3)"
        )
    print("=" * W)


def save_signals(signals: list[TradingSignal]) -> None:
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(SIGNALS_DIR, f"signals_{date}.csv")
    df   = pd.DataFrame([s.to_dict() for s in signals])
    df.to_csv(path, mode="a", index=False, header=not os.path.exists(path))
    print(f"\n  [Signals saved → {path}]")


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    W = 68
    print("\n" + "█" * W)
    print(title)
    print("█" * W)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> list[TradingSignal]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    W = 68
    print("█" * W)
    print("  MULTI-TIMEFRAME TRADING BOT  (6-level cascade)")
    print(f"  Symbols    : {', '.join(SYMBOLS.keys())}")
    cascade = "  →  ".join(
        f"{TIMEFRAMES[r]['label']} ({TIMEFRAMES[r]['tier']})"
        for r in TIMEFRAME_ORDER
    )
    print(f"  Cascade    : {cascade}")
    print(f"  Run at     : {now}")
    print("█" * W)

    signals: list[TradingSignal] = []
    errors:  list[dict]          = []

    for symbol in SYMBOLS:
        try:
            signals.append(run_symbol(symbol))
        except Exception as exc:
            print(f"\n[ERROR] {symbol}: {exc}", file=sys.stderr)
            errors.append({"symbol": symbol, "error": str(exc)})

    print_final_summary(signals)

    if errors:
        print("\n  ERRORS:")
        for e in errors:
            print(f"    {e['symbol']}: {e['error']}")

    if signals:
        save_signals(signals)

    return signals


if __name__ == "__main__":
    main()
