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

Modules integrated
------------------
  trend_analysis  — EMA, swing HH/HL/LH/LL per timeframe
  bos_detector    — Break of Structure, tier cascade
  choch_detector  — Change of Character, cross-TF conflict alerts
  order_blocks    — Institutional entry zones from BOS candles
  backtester      — Walk-forward historical performance
  alerts          — Telegram notifications

Run
---
    python -m trading_bot.main                 # live analysis only
    python -m trading_bot.main --backtest      # include backtest
    python -m trading_bot.main --no-alerts     # suppress Telegram
"""

from __future__ import annotations

import os
import sys
import argparse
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
from trading_bot.choch_detector import ChoCHDetector, ChoCHAlert
from trading_bot.order_blocks import OrderBlockDetector, OrderBlock
from trading_bot import alerts as tg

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
    entry_zones:       list[OrderBlock] = field(default_factory=list)
    choch_alerts:      list[ChoCHAlert] = field(default_factory=list)
    reasons:           list[str]  = field(default_factory=list)
    tf_directions:     dict[str, str] = field(default_factory=dict)
    tf_bos:            dict[str, str] = field(default_factory=dict)
    timestamp:         str = ""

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
            "entry_zones":       len(self.entry_zones),
            "choch_alerts":      len(self.choch_alerts),
            "reasons":           " | ".join(self.reasons),
        }
        for role in TIMEFRAME_ORDER:
            lbl = TIMEFRAMES[role]["label"]
            d[f"trend_{lbl}"] = self.tf_directions.get(role, "—")
            d[f"bos_{lbl}"]   = self.tf_bos.get(role, "—")
        return d


# ---------------------------------------------------------------------------
# Signal engine
# ---------------------------------------------------------------------------

def build_signal(
    symbol:   str,
    ta:       TrendAnalyzer,
    detector: BOSDetector,
    choch:    ChoCHDetector,
    ob:       OrderBlockDetector,
) -> TradingSignal:
    """
    3-tier cascade gate:
      Tier 1 (Macro)        — Weekly + Daily trend bias
      Tier 2 (Intermediate) — 4H + 1H trend + BOS alignment
      Tier 3 (Entry)        — 30M / 15M BOS trigger

    HIGH   = all 3 tiers aligned
    MEDIUM = 2 tiers + entry triggered
    LOW    = < 2  → WAIT
    """
    cascade: BOSCascade | None = detector.cascade

    macro_bias  = ta.tier_bias("macro")
    int_bias    = ta.tier_bias("intermediate")
    overall     = ta.overall_bias()

    tier_bos      = detector.tier_bos
    macro_bos     = (tier_bos.get("macro")        .direction if tier_bos.get("macro")        else "Neutral")
    int_bos       = (tier_bos.get("intermediate") .direction if tier_bos.get("intermediate") else "Neutral")
    entry_bos     = (tier_bos.get("entry")        .direction if tier_bos.get("entry")        else "Neutral")

    cascade_dir = cascade.direction if cascade else "Neutral"
    ltf_bos     = detector.last_direction("m15") or "—"
    mtf_bos     = detector.last_direction("m30") or "—"

    tf_directions = {role: r.direction for role, r in ta.results.items()}
    tf_bos_map    = {role: (detector.last_direction(role) or "—") for role in TIMEFRAME_ORDER}

    # Entry zones at current price
    last_close = _last_close(ta)
    entry_zones = ob.entry_zones(last_close) if last_close else []

    # Active ChoCH alerts
    choch_alerts = choch.alerts

    reasons:   list[str] = []
    action     = "WAIT"
    confidence = "LOW"

    for target_dir in ("Bullish", "Bearish"):
        action_str = "BUY" if target_dir == "Bullish" else "SELL"

        macro_ok = macro_bias == target_dir
        inter_ok = (int_bias == target_dir) and (int_bos == target_dir)
        entry_ok = entry_bos == target_dir

        # ChoCH penalty — active high-severity ChoCH against direction = warn
        choch_conflict = any(
            a.severity == "HIGH" and (
                (target_dir == "Bullish" and "Bearish" in a.ltf_choch.direction) or
                (target_dir == "Bearish" and "Bullish" in a.ltf_choch.direction)
            )
            for a in choch_alerts
        )

        tiers_ok = sum([macro_ok, inter_ok, entry_ok])
        if tiers_ok == 0:
            continue

        # Build reasons
        if macro_ok:
            reasons.append(
                f"✓ Macro ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['macro'])}): "
                f"bias = {target_dir}"
            )
        else:
            reasons.append(f"✗ Macro not confirmed (bias={macro_bias})")

        if inter_ok:
            reasons.append(
                f"✓ Intermediate ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['intermediate'])}): "
                f"trend={int_bias}  BOS={int_bos}"
            )
        else:
            reasons.append(f"✗ Intermediate not confirmed — trend={int_bias}  BOS={int_bos}")

        if entry_ok:
            reasons.append(
                f"✓ Entry ({', '.join(TIMEFRAMES[r]['label'] for r in TIERS['entry'])}): "
                f"BOS={entry_bos}  15M={ltf_bos}  30M={mtf_bos}"
            )
        else:
            reasons.append(
                f"✗ Entry not triggered — 15M BOS={ltf_bos}  30M BOS={mtf_bos}"
            )

        if choch_conflict:
            reasons.append(
                f"⚠  HIGH-severity ChoCH conflict detected — increased reversal risk"
            )

        if entry_zones:
            zone_strs = [f"{z.label} {z.kind} OB {z.zone_str}" for z in entry_zones[:3]]
            reasons.append(f"🎯 Price is at/near Order Block(s): {', '.join(zone_strs)}")

        # Determine action + confidence
        if tiers_ok >= SIGNAL_THRESHOLDS["HIGH"]:
            action     = action_str
            confidence = "HIGH"
            if choch_conflict:
                confidence = "MEDIUM"
                reasons.append("Confidence downgraded to MEDIUM due to ChoCH conflict")
        elif tiers_ok >= SIGNAL_THRESHOLDS["MEDIUM"] and entry_ok:
            action     = action_str
            confidence = "MEDIUM"
        else:
            action     = "WAIT"
            confidence = "LOW"
            reasons.append(
                f"Only {tiers_ok}/3 tiers confirmed — need entry trigger"
                if not entry_ok else
                f"Only {tiers_ok}/3 tiers confirmed — insufficient confluence"
            )

        break   # processed dominant direction

    if not reasons:
        reasons.append(
            f"No directional alignment — macro={macro_bias}  "
            f"intermediate trend={int_bias}  BOS cascade={cascade_dir}"
        )

    return TradingSignal(
        symbol=symbol,
        action=action,
        confidence=confidence,
        tiers_confirmed=sum([
            macro_bias in ("Bullish", "Bearish"),
            int_bos    in ("Bullish", "Bearish"),
            entry_bos  in ("Bullish", "Bearish"),
        ]),
        macro_bias=macro_bias,
        intermediate_bias=int_bias,
        entry_bias=entry_bos,
        cascade_direction=cascade_dir,
        overall_bias=overall,
        last_close=last_close,
        entry_zones=entry_zones,
        choch_alerts=choch_alerts,
        reasons=reasons,
        tf_directions=tf_directions,
        tf_bos=tf_bos_map,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _last_close(ta: TrendAnalyzer) -> float:
    for role in ["m15", "m30", "h1", "h4"]:
        r = ta.results.get(role)
        if r and r.df is not None:
            return float(r.df["close"].iloc[-1])
    return 0.0


# ---------------------------------------------------------------------------
# Per-symbol pipeline
# ---------------------------------------------------------------------------

def run_symbol(symbol: str, send_alerts: bool = True) -> TradingSignal:
    _banner(f"  {symbol}  —  {SYMBOLS[symbol]['description']}")

    # 1. Fetch
    print(f"\n[1/5] Fetching 6 timeframes ...")
    print()
    data = fetch_symbol(symbol, verbose=True)

    # 2. Trend analysis
    print(f"\n[2/5] Trend analysis ...")
    ta = TrendAnalyzer(symbol, data)
    ta.analyze_all()
    ta.print_summary()

    # 3. BOS detection
    print(f"\n[3/5] Break of Structure ...")
    bos = BOSDetector(symbol, ta.results)
    bos.detect_all()
    bos.print_summary()

    # 4. ChoCH detection
    print(f"\n[4/5] Change of Character ...")
    choch = ChoCHDetector(symbol, ta.results)
    choch.detect_all()
    choch.print_summary()

    # 5. Order Blocks
    print(f"\n[5/5] Order Blocks ...")
    ob = OrderBlockDetector(symbol, ta.results, bos.events)
    ob.detect_all()
    last_close = _last_close(ta)
    ob.print_summary(current_price=last_close if last_close else None)

    # Build signal
    sig = build_signal(symbol, ta, bos, choch, ob)
    _print_signal(sig)

    # Telegram alerts
    if send_alerts:
        if sig.action in ("BUY", "SELL"):
            tg.send_signal_alert(sig)

        for alert in sig.choch_alerts:
            if alert.severity == "HIGH":
                tg.send_choch_alert(symbol, alert)

        for zone in sig.entry_zones:
            if not zone.mitigated and (zone.in_discount or zone.in_premium):
                tg.send_order_block_alert(symbol, zone.role, zone)

    return sig


# ---------------------------------------------------------------------------
# Signal print
# ---------------------------------------------------------------------------

def _print_signal(sig: TradingSignal) -> None:
    W = 66

    def _row(content: str) -> None:
        import re
        clean = re.sub(r'\033\[[0-9;]*m', '', content)
        pad   = max(0, W - 2 - len(clean))
        print(f"│{content}{' ' * pad}│")

    bar = "─" * (W - 2)
    print("\n┌" + bar + "┐")
    _row(f"  FINAL SIGNAL  [{sig.symbol}]  →  {sig._action_col}")
    _row(f"  Confidence: {sig._conf_col}   ({sig.tiers_confirmed}/3 tiers)")
    _row(f"  Close: {sig.last_close:.4f}   Bias: {sig.overall_bias}   Cascade: {sig.cascade_direction}")
    print("├" + bar + "┤")

    # Tier table
    tier_data = [
        ("🌍 MACRO",        f"Weekly + Daily",    sig.macro_bias),
        ("📊 INTERMEDIATE", f"4H + 1H",           sig.intermediate_bias),
        ("🎯 ENTRY",        f"30M + 15M",          sig.entry_bias),
    ]
    for icon, tfs, val in tier_data:
        check = "✓" if val in ("Bullish", "Bearish") else "–"
        _row(f"  {check} {icon} ({tfs}): {_col(val)}")

    print("├" + bar + "┤")

    # ChoCH alerts
    if sig.choch_alerts:
        _row(f"  ⚠  ChoCH Alerts ({len(sig.choch_alerts)}):")
        for a in sig.choch_alerts[:2]:
            _row(f"     [{a.severity}] {a.htf_label} {a.htf_trend} ← {a.ltf_label} {a.ltf_choch.direction}")

        print("├" + bar + "┤")

    # Entry zones
    if sig.entry_zones:
        _row(f"  🎯 Entry Zones (price is at/near {len(sig.entry_zones)} OB):")
        for z in sig.entry_zones[:3]:
            star = " ★" if (z.in_discount or z.in_premium) else ""
            _row(f"     {z.label} {z.kind} OB  {z.zone_str}{star}")
        print("├" + bar + "┤")

    # Reasons
    for r in sig.reasons:
        for line in _wrap(r, W - 4):
            _row(f"  {line}")

    print("├" + bar + "┤")

    # Per-TF table
    _row(f"  {'TF':<7} {'Tier':<14} {'Trend':<14} {'Last BOS'}")
    _row(f"  {'─'*6} {'─'*13} {'─'*13} {'─'*10}")
    for role in TIMEFRAME_ORDER:
        lbl  = TIMEFRAMES[role]["label"]
        tier = TIMEFRAMES[role]["tier"]
        d    = sig.tf_directions.get(role, "—")
        b    = sig.tf_bos.get(role, "—")
        _row(f"  {lbl:<7} {tier:<14} {d:<14} {b}")

    print("└" + bar + "┘\n")


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------

def print_final_summary(signals: list[TradingSignal]) -> None:
    W = 82
    print("\n" + "=" * W)
    print("  FINAL SIGNAL SUMMARY — ALL SYMBOLS")
    print("=" * W)
    h = f"  {'Symbol':<10} {'Action':<6} {'Conf':<7} {'Macro':<10} {'Inter.':<10} {'Entry':<10} {'OB Zones':<10} ChoCH"
    print(h)
    print(f"  {'─'*9} {'─'*5} {'─'*6} {'─'*9} {'─'*9} {'─'*9} {'─'*9} {'─'*5}")
    for s in signals:
        print(
            f"  {s.symbol:<10} {s.action:<6} {s.confidence:<7} "
            f"{s.macro_bias:<10} {s.intermediate_bias:<10} "
            f"{s.entry_bias:<10} {len(s.entry_zones):<10} "
            f"{len(s.choch_alerts)} alert(s)"
        )
    print("=" * W)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_signals(signals: list[TradingSignal]) -> None:
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(SIGNALS_DIR, f"signals_{date}.csv")
    df   = pd.DataFrame([s.to_dict() for s in signals])
    df.to_csv(path, mode="a", index=False, header=not os.path.exists(path))
    print(f"\n  [Signals saved → {path}]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    W = 68
    print("\n" + "█" * W)
    print(title)
    print("█" * W)


def _col(text: str) -> str:
    codes = {"Bullish": "\033[92m", "Bearish": "\033[91m", "Neutral": "\033[93m", "Mixed": "\033[93m"}
    return codes.get(text, "") + text + "\033[0m"


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines or [""]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-timeframe trading bot")
    p.add_argument("--backtest",   action="store_true", help="Run backtester after live analysis")
    p.add_argument("--no-alerts",  action="store_true", help="Suppress Telegram notifications")
    p.add_argument("--symbol",     default=None,        help="Run for one symbol only (e.g. BTCUSD)")
    return p.parse_args()


def main() -> list[TradingSignal]:
    args         = _parse_args()
    send_alerts  = not args.no_alerts
    symbols      = [args.symbol] if args.symbol and args.symbol in SYMBOLS else list(SYMBOLS.keys())

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    W   = 68
    print("█" * W)
    print("  MULTI-TIMEFRAME TRADING BOT  (6-level cascade)")
    print(f"  Symbols    : {', '.join(symbols)}")
    cascade = "  →  ".join(
        f"{TIMEFRAMES[r]['label']} ({TIMEFRAMES[r]['tier']})"
        for r in TIMEFRAME_ORDER
    )
    print(f"  Cascade    : {cascade}")
    print(f"  Modules    : Trend · BOS · ChoCH · Order Blocks · Alerts")
    print(f"  Run at     : {now}")
    print("█" * W)

    if send_alerts and tg.credentials_configured():
        tg.send_startup_message(symbols)
    elif send_alerts:
        tg.print_setup_instructions()

    signals: list[TradingSignal] = []
    errors:  list[dict]          = []

    for symbol in symbols:
        try:
            signals.append(run_symbol(symbol, send_alerts=send_alerts))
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

    # Optional backtest
    if args.backtest:
        from trading_bot.backtester import Backtester
        print("\n\n" + "█" * W)
        print("  BACKTESTER")
        print("█" * W)
        for symbol in symbols:
            print()
            bt = Backtester(symbol)
            r  = bt.run(verbose=True)
            bt.print_report(r)
            if send_alerts and tg.credentials_configured():
                tg.send_backtest_summary(symbol, r)

    return signals


if __name__ == "__main__":
    main()
