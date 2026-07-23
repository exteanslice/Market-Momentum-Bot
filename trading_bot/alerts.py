"""
trading_bot/alerts.py
======================
Telegram alert system for the trading bot.

Setup (one-time)
----------------
1. Create a Telegram bot via @BotFather — copy the token it gives you.
2. Start a chat with your bot, then visit:
      https://api.telegram.org/bot<TOKEN>/getUpdates
   to find your chat_id.
3. Set two environment variables in this Replit project:
      TELEGRAM_BOT_TOKEN  — the full token from BotFather
      TELEGRAM_CHAT_ID    — your numeric chat ID (or a group chat ID)

If either variable is missing the alert system silently skips sending
and logs a warning — the rest of the bot keeps running normally.

Message types
-------------
  send_signal_alert   — BUY / SELL / WAIT signal notification
  send_choch_alert    — ChoCH cross-timeframe reversal warning
  send_backtest_summary — one-time backtest results digest
  send_raw            — send any custom text
"""

from __future__ import annotations

import os
import json
import urllib.request
import urllib.error
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from trading_bot.main import TradingSignal
    from trading_bot.choch_detector import ChoCHAlert
    from trading_bot.backtester import BacktestResults

# ---------------------------------------------------------------------------
# Config — read from env, never hardcode
# ---------------------------------------------------------------------------
_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID",   "")
_API_URL = "https://api.telegram.org/bot{token}/sendMessage"

# Emoji map
_ACTION_EMOJI = {"BUY": "🟢", "SELL": "🔴", "WAIT": "⏳"}
_CONF_EMOJI   = {"HIGH": "⭐⭐⭐", "MEDIUM": "⭐⭐", "LOW": "⭐"}
_TIER_EMOJI   = {"macro": "🌍", "intermediate": "📊", "entry": "🎯"}


# ---------------------------------------------------------------------------
# Core send function
# ---------------------------------------------------------------------------

def send_raw(text: str, parse_mode: str = "HTML") -> bool:
    """
    Send a raw text message to the configured Telegram chat.

    Returns True on success, False on failure (error is printed, not raised).
    """
    if not _TOKEN or not _CHAT_ID:
        print(
            "[Telegram] ⚠  TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set. "
            "Skipping alert. (Set these as Replit secrets to enable notifications.)"
        )
        return False

    payload = json.dumps({
        "chat_id":    _CHAT_ID,
        "text":       text,
        "parse_mode": parse_mode,
    }).encode("utf-8")

    url = _API_URL.format(token=_TOKEN)
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
            if body.get("ok"):
                print(f"[Telegram] ✓ Alert sent.")
                return True
            print(f"[Telegram] ✗ API error: {body}")
            return False
    except urllib.error.URLError as exc:
        print(f"[Telegram] ✗ Network error: {exc}")
        return False
    except Exception as exc:
        print(f"[Telegram] ✗ Unexpected error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Formatted alert builders
# ---------------------------------------------------------------------------

def send_signal_alert(signal: "TradingSignal") -> bool:
    """
    Send a formatted trade signal notification.

    Example message:
      🟢 BTCUSD — BUY ⭐⭐⭐ HIGH
      ━━━━━━━━━━━━━━━━━━━━━━━━━
      Close     : $65,601.27
      Bias      : Bullish
      Cascade   : Bullish (3/3 tiers)
      Macro     : Bullish ✓
      Interm.   : Bullish ✓
      Entry     : Bullish ✓
      ━━━━━━━━━━━━━━━━━━━━━━━━━
      📋 Reasons:
      • Macro (Weekly + Daily): bias = Bullish
      • ...
      ⏰ 2026-07-23 05:13 UTC
    """
    action_emoji = _ACTION_EMOJI.get(signal.action, "")
    conf_emoji   = _CONF_EMOJI.get(signal.confidence, "")
    sep          = "━" * 28

    tier_lines = "\n".join([
        f"{'🌍 Macro':<14}: {signal.macro_bias}",
        f"{'📊 Interm.':<14}: {signal.intermediate_bias}",
        f"{'🎯 Entry':<14}: {signal.entry_bias}",
    ])

    reasons = "\n".join(f"• {r}" for r in signal.reasons)

    text = (
        f"{action_emoji} <b>{signal.symbol} — {signal.action}</b>  {conf_emoji} {signal.confidence}\n"
        f"{sep}\n"
        f"{'Close':<14}: <b>${signal.last_close:,.2f}</b>\n"
        f"{'Bias':<14}: {signal.overall_bias}\n"
        f"{'BOS Cascade':<14}: {signal.cascade_direction} ({signal.tiers_confirmed}/3 tiers)\n"
        f"{sep}\n"
        f"{tier_lines}\n"
        f"{sep}\n"
        f"📋 <b>Reasons:</b>\n{reasons}\n"
        f"{sep}\n"
        f"⏰ {signal.timestamp}"
    )

    return send_raw(text)


def send_choch_alert(symbol: str, alert: "ChoCHAlert") -> bool:
    """
    Send a Change of Character cross-timeframe warning.

    Example:
      ⚠ ChoCH ALERT — BTCUSD  [HIGH]
      ━━━━━━━━━━━━━━━━━━━━━━━━━
      HTF Weekly is Uptrend
      LTF 15M shows Bearish ChoCH
      → Possible reversal developing
      ...
    """
    sev_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟡"}.get(alert.severity, "⚠")
    sep       = "━" * 28
    e         = alert.ltf_choch

    text = (
        f"{sev_emoji} <b>ChoCH ALERT — {symbol}  [{alert.severity}]</b>\n"
        f"{sep}\n"
        f"HTF {alert.htf_label} is <b>{alert.htf_trend}</b>\n"
        f"LTF {alert.ltf_label} shows <b>{e.direction}</b>\n"
        f"→ Possible reversal developing\n"
        f"{sep}\n"
        f"Broke {e.broken_label} @ {e.broken_level:.2f}\n"
        f"Formed: {e.broken_at.strftime('%Y-%m-%d %H:%M')}\n"
        f"Confirmed: {e.timestamp.strftime('%Y-%m-%d %H:%M')}\n"
        f"Close: {e.close_price:.2f}\n"
        f"{sep}\n"
        f"⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )

    return send_raw(text)


def send_order_block_alert(symbol: str, role: str, ob) -> bool:
    """Alert when price enters an active Order Block zone."""
    kind_emoji = "🟢" if ob.kind == "Bullish" else "🔴"
    sep        = "━" * 28
    premium    = " ★ Premium/Discount" if (ob.in_discount or ob.in_premium) else ""

    text = (
        f"{kind_emoji} <b>Order Block Alert — {symbol} [{ob.label}]</b>{premium}\n"
        f"{sep}\n"
        f"Type       : {ob.kind} Order Block\n"
        f"Zone       : <b>{ob.ob_low:.2f} — {ob.ob_high:.2f}</b>\n"
        f"Midpoint   : {ob.midpoint:.2f}\n"
        f"OB Formed  : {ob.ob_timestamp.strftime('%Y-%m-%d %H:%M')}\n"
        f"BOS Candle : {ob.bos_timestamp.strftime('%Y-%m-%d %H:%M')}\n"
        f"{sep}\n"
        f"⏳ Waiting for price reaction inside zone\n"
        f"⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )

    return send_raw(text)


def send_backtest_summary(symbol: str, r: "BacktestResults") -> bool:
    """Send a backtest results digest."""
    sep      = "━" * 28
    verdict  = (
        "✅ Edge found" if r.win_rate >= 50 and r.total_r > 0
        else "❌ No edge — do NOT trade live"
    )

    text = (
        f"📈 <b>Backtest Results — {symbol}</b>\n"
        f"{sep}\n"
        f"Timeframe  : {r.interval}  ({r.period})\n"
        f"Total Trades: {r.total_trades}\n"
        f"Win Rate   : {r.win_rate:.1f}%  ({r.wins}W / {r.losses}L)\n"
        f"Total R    : {r.total_r:+.2f} R\n"
        f"Avg R/trade: {r.avg_r:+.3f} R\n"
        f"Expectancy : {r.expectancy:+.3f} R\n"
        f"Profit Factor: {r.profit_factor:.2f}\n"
        f"Max Drawdown: {r.max_drawdown_r:.2f} R\n"
        f"Max Loss Streak: {r.max_streak_loss}\n"
        f"{sep}\n"
        f"{verdict}\n"
        f"⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )

    return send_raw(text)


def send_startup_message(symbols: list[str]) -> bool:
    """Notify that the bot has started a new scan cycle."""
    now  = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    syms = "  ".join(symbols)
    text = (
        f"🤖 <b>Trading Bot Started</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Symbols : {syms}\n"
        f"Cascade : Weekly → Daily → 4H → 1H → 30M → 15M\n"
        f"⏰ {now}"
    )
    return send_raw(text)


# ---------------------------------------------------------------------------
# Credential check
# ---------------------------------------------------------------------------

def credentials_configured() -> bool:
    """Return True if both Telegram env vars are set."""
    return bool(_TOKEN and _CHAT_ID)


def print_setup_instructions() -> None:
    print()
    print("=" * 58)
    print("  TELEGRAM ALERT SETUP")
    print("=" * 58)
    print("  To enable Telegram notifications:")
    print()
    print("  1. Open @BotFather on Telegram")
    print("     → /newbot → follow steps → copy the token")
    print()
    print("  2. Start a chat with your new bot, then visit:")
    print("     https://api.telegram.org/bot<TOKEN>/getUpdates")
    print("     → find 'chat':{'id': <NUMBER>} — that is your chat_id")
    print()
    print("  3. Add Replit secrets (Tools → Secrets):")
    print("     TELEGRAM_BOT_TOKEN = <your token>")
    print("     TELEGRAM_CHAT_ID   = <your chat id>")
    print()
    print("  The bot runs fine without Telegram — alerts are just skipped.")
    print("=" * 58)
    print()


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if credentials_configured():
        ok = send_raw("🤖 <b>Test message from trading bot</b>\nIf you see this, Telegram alerts are working!")
        print("Sent:", ok)
    else:
        print_setup_instructions()
