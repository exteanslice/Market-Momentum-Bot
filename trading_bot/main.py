"""
trading_bot/main.py
====================
Entry point for the trading bot.

Runs trend analysis and BOS detection for every configured symbol,
prints a structured report, and (optionally) logs signals to a CSV.

Run:
    python -m trading_bot.main
  or from the project root:
    python trading_bot/main.py
"""

import os
import sys
import pandas as pd
from datetime import datetime, timezone

from trading_bot.config import SYMBOLS, INTERVAL, LOOKBACK_PERIOD
from trading_bot.data_fetcher import fetch_ohlcv
from trading_bot.trend_analysis import TrendAnalyzer
from trading_bot.bos_detector import BOSDetector

# ---------------------------------------------------------------------------
# Optional: save signals to CSV
# ---------------------------------------------------------------------------
SAVE_SIGNALS = True
SIGNALS_DIR = "signals"


def run_symbol(symbol: str) -> dict:
    """
    Full pipeline for one symbol:
      1. Fetch OHLCV data
      2. Trend analysis (EMAs, swing points, market structure labels)
      3. BOS detection
      4. Return a signal dict
    """
    print(f"\n{'=' * 60}")
    print(f"  Processing: {symbol} — {SYMBOLS[symbol]['description']}")
    print(f"  Interval: {INTERVAL}  |  Lookback: {LOOKBACK_PERIOD}")
    print(f"{'=' * 60}")

    # Step 1: Fetch data
    df = fetch_ohlcv(symbol)

    # Step 2: Trend analysis
    ta = TrendAnalyzer(df)
    ta.analyze()
    ta.summary()

    trend = ta.trend_direction()

    # Step 3: BOS detection
    detector = BOSDetector(ta.df)
    detector.detect()
    detector.summary()

    last_bos = detector.last_direction()
    last_close = ta.df["close"].iloc[-1]
    last_ema_fast = ta.df["ema_fast"].iloc[-1]
    last_ema_slow = ta.df["ema_slow"].iloc[-1]

    # Step 4: Build signal
    signal = _build_signal(
        symbol=symbol,
        trend=trend,
        last_bos=last_bos,
        last_close=last_close,
        ema_fast=last_ema_fast,
        ema_slow=last_ema_slow,
        bos_events=detector.events,
    )

    _print_signal(symbol, signal)
    return signal


def _build_signal(
    symbol: str,
    trend: str,
    last_bos: str | None,
    last_close: float,
    ema_fast: float,
    ema_slow: float,
    bos_events: list,
) -> dict:
    """
    Combine trend and BOS signals into a simple actionable output.

    Signal logic (extend this as you add more filters):
      BUY  — Uptrend AND most recent BOS is Bullish
      SELL — Downtrend AND most recent BOS is Bearish
      WAIT — Any other combination (ranging, conflicting signals)
    """
    if trend == "Uptrend" and last_bos == "Bullish":
        action = "BUY"
        reason = "Uptrend confirmed by EMA alignment + Bullish BOS"
    elif trend == "Downtrend" and last_bos == "Bearish":
        action = "SELL"
        reason = "Downtrend confirmed by EMA alignment + Bearish BOS"
    else:
        action = "WAIT"
        reason = f"Trend={trend}, Last BOS={last_bos or 'None'} — no clear confluence"

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbol": symbol,
        "action": action,
        "reason": reason,
        "trend": trend,
        "last_bos": last_bos or "None",
        "close": round(last_close, 4),
        "ema_fast": round(ema_fast, 4),
        "ema_slow": round(ema_slow, 4),
        "total_bos_events": len(bos_events),
    }


def _print_signal(symbol: str, signal: dict) -> None:
    action = signal["action"]
    color = {
        "BUY":  "\033[92m",   # green
        "SELL": "\033[91m",   # red
        "WAIT": "\033[93m",   # yellow
    }.get(action, "")
    reset = "\033[0m"

    print()
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │  SIGNAL  [{symbol}]  →  {color}{action:>4}{reset}                   │")
    print(f"  │  {signal['reason'][:43]:<43}  │")
    print(f"  └─────────────────────────────────────────────┘")


def save_signals(signals: list[dict]) -> None:
    """Append signals to a date-stamped CSV file."""
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(SIGNALS_DIR, f"signals_{date_str}.csv")

    df = pd.DataFrame(signals)
    write_header = not os.path.exists(path)

    df.to_csv(path, mode="a", index=False, header=write_header)
    print(f"\n[Signals saved → {path}]")


def main():
    print("\n" + "█" * 60)
    print("  TRADING BOT  |  BTCUSD & XAUUSD (Gold)")
    print("  " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    print("█" * 60)

    signals = []
    errors = []

    for symbol in SYMBOLS:
        try:
            sig = run_symbol(symbol)
            signals.append(sig)
        except Exception as exc:
            print(f"\n[ERROR] {symbol}: {exc}", file=sys.stderr)
            errors.append({"symbol": symbol, "error": str(exc)})

    # Final summary table
    print("\n\n" + "=" * 60)
    print("  FINAL SIGNAL SUMMARY")
    print("=" * 60)
    for sig in signals:
        print(f"  {sig['symbol']:>8}  |  {sig['action']:>4}  |  {sig['reason']}")
    if errors:
        for err in errors:
            print(f"  {err['symbol']:>8}  |  ERROR | {err['error']}")
    print("=" * 60)

    if SAVE_SIGNALS and signals:
        save_signals(signals)

    return signals


if __name__ == "__main__":
    main()
