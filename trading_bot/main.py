"""
trading_bot/main.py
====================
Multi-timeframe trading bot — analysis and signal generation only.
No live trading.

Pipeline per symbol
-------------------
  1. Fetch OHLCV data across all configured timeframes (4H / 1H / 15M)
  2. Run trend analysis on every timeframe (EMA, swing points, HH/HL/LH/LL)
  3. Detect Break of Structure (BOS) events on every timeframe
  4. Evaluate cross-timeframe confluence (cascade alignment)
  5. Generate a final signal with reason and confidence level
  6. Save signals to a dated CSV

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

from trading_bot.config import SYMBOLS, TIMEFRAME_ORDER, TIMEFRAMES, MIN_CONFLUENCE
from trading_bot.data_fetcher import fetch_symbol
from trading_bot.trend_analysis import TrendAnalyzer, TimeframeTrend
from trading_bot.bos_detector import BOSDetector, BOSCascade

# ---------------------------------------------------------------------------
# Signal output directory
# ---------------------------------------------------------------------------
SIGNALS_DIR = "signals"


# ---------------------------------------------------------------------------
# Signal data class
# ---------------------------------------------------------------------------

@dataclass
class TradingSignal:
    symbol: str
    action: str                    # "BUY", "SELL", "WAIT"
    confidence: str                # "High", "Medium", "Low"
    confluence_score: int          # 0–3 timeframes aligned
    htf_confirmed: bool
    overall_bias: str              # "Bullish", "Bearish", "Neutral"
    cascade_direction: str         # BOS cascade direction
    reasons: list[str] = field(default_factory=list)
    tf_directions: dict[str, str] = field(default_factory=dict)  # role → direction
    tf_bos: dict[str, str] = field(default_factory=dict)         # role → last BOS direction
    last_close: float = 0.0
    timestamp: str = ""

    @property
    def action_color(self) -> str:
        codes = {"BUY": "\033[92m", "SELL": "\033[91m", "WAIT": "\033[93m"}
        return codes.get(self.action, "") + self.action + "\033[0m"

    @property
    def confidence_color(self) -> str:
        codes = {"High": "\033[92m", "Medium": "\033[93m", "Low": "\033[91m"}
        return codes.get(self.confidence, "") + self.confidence + "\033[0m"

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "symbol": self.symbol,
            "action": self.action,
            "confidence": self.confidence,
            "confluence_score": self.confluence_score,
            "htf_confirmed": self.htf_confirmed,
            "overall_bias": self.overall_bias,
            "cascade_direction": self.cascade_direction,
            "last_close": round(self.last_close, 4),
            "htf_trend": self.tf_directions.get("trend", "—"),
            "mtf_trend": self.tf_directions.get("intermediate", "—"),
            "ltf_trend": self.tf_directions.get("entry", "—"),
            "htf_bos": self.tf_bos.get("trend", "—"),
            "mtf_bos": self.tf_bos.get("intermediate", "—"),
            "ltf_bos": self.tf_bos.get("entry", "—"),
            "reasons": " | ".join(self.reasons),
        }


# ---------------------------------------------------------------------------
# Signal engine
# ---------------------------------------------------------------------------

def build_signal(
    symbol: str,
    ta: TrendAnalyzer,
    detector: BOSDetector,
) -> TradingSignal:
    """
    Combine trend analysis and BOS results into a final trading signal.

    Decision logic
    --------------
    BUY conditions (all must hold):
      1. Higher timeframe (HTF) trend is Uptrend or overall bias is Bullish
      2. BOS cascade direction is Bullish
      3. Cascade confluence ≥ MIN_CONFLUENCE timeframes
      4. Entry timeframe (LTF) last BOS is also Bullish

    SELL conditions (mirror of BUY):
      1. HTF trend is Downtrend or overall bias is Bearish
      2. BOS cascade direction is Bearish
      3. Cascade confluence ≥ MIN_CONFLUENCE
      4. LTF last BOS is Bearish

    WAIT: any other combination
    """
    cascade: BOSCascade | None = detector.cascade
    bias = ta.overall_bias()
    htf_ok = ta.htf_confirmed()
    htf_dir = ta.results.get("trend")
    htf_trend = htf_dir.direction if htf_dir else "Ranging"

    tf_directions = {role: r.direction for role, r in ta.results.items()}
    tf_bos = {role: (detector.last_direction(role) or "—") for role in TIMEFRAME_ORDER}

    ltf_bos = detector.last_direction("entry")
    mtf_bos = detector.last_direction("intermediate")

    cascade_dir = cascade.direction if cascade else "None"
    confluence = cascade.confluence_score if cascade else 0

    last_close = 0.0
    if "entry" in ta.results and ta.results["entry"].df is not None:
        last_close = float(ta.results["entry"].df["close"].iloc[-1])
    elif "intermediate" in ta.results and ta.results["intermediate"].df is not None:
        last_close = float(ta.results["intermediate"].df["close"].iloc[-1])

    reasons: list[str] = []
    action = "WAIT"
    confidence = "Low"

    # ---- BUY logic --------------------------------------------------------
    if (
        htf_trend in ("Uptrend",) or bias == "Bullish"
    ) and cascade_dir == "Bullish" and confluence >= MIN_CONFLUENCE:
        if ltf_bos == "Bullish":
            action = "BUY"
            reasons.append(f"HTF={htf_trend} (macro bias Bullish)")
            reasons.append(f"BOS cascade Bullish across {confluence} timeframes")
            reasons.append(f"LTF ({TIMEFRAMES['entry']['label']}) last BOS is Bullish — entry signal confirmed")
            if mtf_bos == "Bullish":
                reasons.append(f"MTF ({TIMEFRAMES['intermediate']['label']}) BOS also Bullish — added confluence")
            confidence = "High" if (htf_ok and confluence >= 3) else "Medium"
        else:
            action = "WAIT"
            reasons.append(f"Trend Bullish (HTF={htf_trend}, cascade={confluence}) but LTF BOS not yet Bullish — wait for LTF confirmation")

    # ---- SELL logic -------------------------------------------------------
    elif (
        htf_trend in ("Downtrend",) or bias == "Bearish"
    ) and cascade_dir == "Bearish" and confluence >= MIN_CONFLUENCE:
        if ltf_bos == "Bearish":
            action = "SELL"
            reasons.append(f"HTF={htf_trend} (macro bias Bearish)")
            reasons.append(f"BOS cascade Bearish across {confluence} timeframes")
            reasons.append(f"LTF ({TIMEFRAMES['entry']['label']}) last BOS is Bearish — entry signal confirmed")
            if mtf_bos == "Bearish":
                reasons.append(f"MTF ({TIMEFRAMES['intermediate']['label']}) BOS also Bearish — added confluence")
            confidence = "High" if (htf_ok and confluence >= 3) else "Medium"
        else:
            action = "WAIT"
            reasons.append(f"Trend Bearish (HTF={htf_trend}, cascade={confluence}) but LTF BOS not yet Bearish — wait for LTF confirmation")

    # ---- WAIT / Ranging ---------------------------------------------------
    else:
        action = "WAIT"
        if not htf_ok:
            reasons.append(f"HTF is Ranging — no clear macro trend, standing aside")
        elif cascade_dir == "None":
            reasons.append(f"No BOS cascade alignment across timeframes")
        elif confluence < MIN_CONFLUENCE:
            reasons.append(
                f"BOS direction is {cascade_dir} but confluence only {confluence}/{MIN_CONFLUENCE} required"
            )
        else:
            reasons.append(f"Mixed signals: bias={bias}, cascade={cascade_dir}, LTF BOS={ltf_bos}")

    return TradingSignal(
        symbol=symbol,
        action=action,
        confidence=confidence,
        confluence_score=confluence,
        htf_confirmed=htf_ok,
        overall_bias=bias,
        cascade_direction=cascade_dir,
        reasons=reasons,
        tf_directions=tf_directions,
        tf_bos=tf_bos,
        last_close=last_close,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# ---------------------------------------------------------------------------
# Per-symbol pipeline
# ---------------------------------------------------------------------------

def run_symbol(symbol: str) -> TradingSignal:
    desc = SYMBOLS[symbol]["description"]
    _banner(f"  {symbol}  —  {desc}")

    # Step 1: Fetch data across all timeframes
    print(f"\n[1/3] Fetching data ({', '.join(TIMEFRAMES[r]['interval'] for r in TIMEFRAME_ORDER)}) ...")
    data = fetch_symbol(symbol, verbose=True)

    # Step 2: Trend analysis
    print(f"\n[2/3] Trend analysis ...")
    ta = TrendAnalyzer(symbol, data)
    ta.analyze_all()
    ta.print_summary()

    # Step 3: BOS detection
    print(f"\n[3/3] BOS detection ...")
    detector = BOSDetector(symbol, ta.results)
    detector.detect_all()
    detector.print_summary()

    # Signal
    signal = build_signal(symbol, ta, detector)
    _print_signal(signal)
    return signal


def _print_signal(sig: TradingSignal) -> None:
    w = 62
    print()
    print("┌" + "─" * (w - 2) + "┐")
    print(f"│  FINAL SIGNAL  [{sig.symbol}]" + " " * (w - 26 - len(sig.symbol)) + "│")
    print("├" + "─" * (w - 2) + "┤")
    print(f"│  Action     : {sig.action_color:<30}              │")
    print(f"│  Confidence : {sig.confidence_color:<30}              │")
    print(f"│  Close      : {sig.last_close:<20.4f}                    │")
    print(f"│  Bias       : {sig.overall_bias:<20}                    │")
    print(f"│  BOS Cascade: {sig.cascade_direction:<20} (score {sig.confluence_score}/3)         │")
    print(f"│  HTF        : {str(sig.htf_confirmed):<20}                    │")
    print("├" + "─" * (w - 2) + "┤")
    for r in sig.reasons:
        # Wrap long reason lines
        wrapped = _wrap(r, w - 6)
        for line in wrapped:
            print(f"│  {line:<{w - 4}}│")
    print("├" + "─" * (w - 2) + "┤")
    print(f"│  {'TF':<16} {'Trend':<14} {'Last BOS':<14}│")
    print(f"│  {'─'*16} {'─'*14} {'─'*14}│")
    for role in TIMEFRAME_ORDER:
        lbl = TIMEFRAMES[role]["label"][:15]
        d = sig.tf_directions.get(role, "—")
        b = sig.tf_bos.get(role, "—")
        print(f"│  {lbl:<16} {d:<14} {b:<14}│")
    print("└" + "─" * (w - 2) + "┘")
    print()


def _wrap(text: str, width: int) -> list[str]:
    """Simple word-wrap helper."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    if current:
        lines.append(current)
    return lines or [""]


# ---------------------------------------------------------------------------
# Final summary and CSV export
# ---------------------------------------------------------------------------

def print_final_summary(signals: list[TradingSignal]) -> None:
    w = 72
    print("\n\n" + "=" * w)
    print("  FINAL SIGNAL SUMMARY — ALL SYMBOLS")
    print("=" * w)
    print(f"  {'Symbol':<10} {'Action':<7} {'Conf.':<9} {'Bias':<10} {'BOS Cascade':<14} Score")
    print(f"  {'─'*9} {'─'*6} {'─'*8} {'─'*9} {'─'*13} {'─'*5}")
    for sig in signals:
        htf_mark = "✓" if sig.htf_confirmed else "✗"
        print(
            f"  {sig.symbol:<10} {sig.action:<7} {sig.confidence:<9} "
            f"{sig.overall_bias:<10} {sig.cascade_direction:<14} "
            f"{sig.confluence_score}/3  HTF:{htf_mark}"
        )
    print("=" * w)


def save_signals(signals: list[TradingSignal]) -> None:
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(SIGNALS_DIR, f"signals_{date_str}.csv")
    rows = [s.to_dict() for s in signals]
    df = pd.DataFrame(rows)
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", index=False, header=write_header)
    print(f"\n  [Signals appended → {path}]")


# ---------------------------------------------------------------------------
# Banner helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    w = 66
    print("\n" + "█" * w)
    print(f"  {title}")
    print("█" * w)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> list[TradingSignal]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print("\n" + "█" * 66)
    print("  MULTI-TIMEFRAME TRADING BOT")
    print(f"  Symbols  : {', '.join(SYMBOLS.keys())}")
    tfs = " → ".join(f"{TIMEFRAMES[r]['label']} ({TIMEFRAMES[r]['interval']})" for r in TIMEFRAME_ORDER)
    print(f"  Timeframes: {tfs}")
    print(f"  Run at   : {now}")
    print("█" * 66)

    signals: list[TradingSignal] = []
    errors: list[dict] = []

    for symbol in SYMBOLS:
        try:
            sig = run_symbol(symbol)
            signals.append(sig)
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
