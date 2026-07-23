"""
trading_bot/config.py
=====================
Central configuration for the multi-timeframe trading bot.
Edit symbols, timeframes, and strategy parameters here.
"""

# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------
SYMBOLS = {
    "BTCUSD": {
        "ticker": "BTC-USD",
        "description": "Bitcoin / US Dollar",
        "display_decimals": 2,
    },
    "XAUUSD": {
        "ticker": "GC=F",
        "description": "Gold / US Dollar (Futures)",
        "display_decimals": 2,
    },
}

# ---------------------------------------------------------------------------
# Multi-Timeframe Configuration
# ---------------------------------------------------------------------------
# Each timeframe role maps to a yfinance-compatible interval + lookback.
# The hierarchy is: TREND (highest) → INTERMEDIATE → ENTRY (lowest)
#
# Valid yfinance intervals: 1m, 2m, 5m, 15m, 30m, 60m, 90m,
#                           1h, 1d, 5d, 1wk, 1mo, 3mo
#
# Note: Intraday data (<1d) is capped at 60 days by Yahoo Finance.

TIMEFRAMES = {
    "trend": {
        "label": "4H Trend",
        "interval": "4h",
        "period": "180d",      # lookback
        "role": "Confirms overall market direction",
    },
    "intermediate": {
        "label": "1H Intermediate",
        "interval": "1h",
        "period": "60d",
        "role": "Confirms structure breaks and momentum alignment",
    },
    "entry": {
        "label": "15M Entry",
        "interval": "15m",
        "period": "30d",
        "role": "Pinpoints precise entry signals",
    },
}

# Ordered from highest to lowest (used for cascade confirmation logic)
TIMEFRAME_ORDER = ["trend", "intermediate", "entry"]

# ---------------------------------------------------------------------------
# Trend Analysis Parameters (per timeframe role)
# ---------------------------------------------------------------------------
TREND_PARAMS = {
    "trend": {
        "fast_ema": 20,
        "slow_ema": 50,
        "swing_lookback": 5,   # bars each side to confirm a swing pivot
    },
    "intermediate": {
        "fast_ema": 20,
        "slow_ema": 50,
        "swing_lookback": 5,
    },
    "entry": {
        "fast_ema": 9,
        "slow_ema": 21,
        "swing_lookback": 3,
    },
}

# ---------------------------------------------------------------------------
# Break of Structure (BOS) Parameters
# ---------------------------------------------------------------------------
BOS_PARAMS = {
    "trend": {"swing_lookback": 5},
    "intermediate": {"swing_lookback": 5},
    "entry": {"swing_lookback": 3},
}

# ---------------------------------------------------------------------------
# Signal Confluence Thresholds
# ---------------------------------------------------------------------------
# A signal requires agreement from at least this many timeframe layers.
# Maximum is 3 (trend + intermediate + entry).
MIN_CONFLUENCE = 2

# ---------------------------------------------------------------------------
# Risk Management (informational — no live trading)
# ---------------------------------------------------------------------------
RISK = {
    "risk_per_trade_pct": 1.0,
    "max_open_trades": 2,
    "default_rr_ratio": 2.0,
}
