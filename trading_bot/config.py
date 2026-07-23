"""
trading_bot/config.py
=====================
Central configuration for the 6-level multi-timeframe trading bot.

Cascade hierarchy (top-down):
  Weekly  → macro trend bias
  Daily   → macro structure confirmation
  4H      → intermediate trend direction
  1H      → intermediate BOS / momentum
  30M     → pre-entry momentum filter
  15M     → entry-level BOS trigger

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
# Timeframe Definitions
# ---------------------------------------------------------------------------
# Valid yfinance intervals: 1m 2m 5m 15m 30m 60m 90m 1h 1d 5d 1wk 1mo 3mo
#
# Yahoo Finance intraday data caps:
#   ≤ 30m  → max 60 days lookback
#   1h/4h  → max 730 days lookback
#   1d+    → years / "max"
#
# Roles are ordered from highest to lowest timeframe.

TIMEFRAMES = {
    "weekly": {
        "label": "Weekly",
        "interval": "1wk",
        "period": "5y",
        "tier": "macro",
        "role": "Establishes the dominant long-term trend bias",
    },
    "daily": {
        "label": "Daily",
        "interval": "1d",
        "period": "2y",
        "tier": "macro",
        "role": "Confirms macro structure: HH/HL (bull) or LH/LL (bear)",
    },
    "h4": {
        "label": "4H",
        "interval": "4h",
        "period": "180d",
        "tier": "intermediate",
        "role": "Identifies intermediate-term BOS and trend shifts",
    },
    "h1": {
        "label": "1H",
        "interval": "1h",
        "period": "60d",
        "tier": "intermediate",
        "role": "Confirms intermediate BOS momentum and EMA alignment",
    },
    "m30": {
        "label": "30M",
        "interval": "30m",
        "period": "30d",
        "tier": "entry",
        "role": "Pre-entry filter — momentum must align before 15M trigger",
    },
    "m15": {
        "label": "15M",
        "interval": "15m",
        "period": "15d",
        "tier": "entry",
        "role": "Entry trigger — BOS confirmation at lowest timeframe",
    },
}

# Ordered from highest to lowest (cascade direction)
TIMEFRAME_ORDER = ["weekly", "daily", "h4", "h1", "m30", "m15"]

# Tier groupings
TIERS = {
    "macro":        ["weekly", "daily"],
    "intermediate": ["h4", "h1"],
    "entry":        ["m30", "m15"],
}

# ---------------------------------------------------------------------------
# Trend Analysis Parameters (per timeframe role)
# ---------------------------------------------------------------------------
TREND_PARAMS = {
    "weekly": {
        "fast_ema": 10,
        "slow_ema": 30,
        "swing_lookback": 3,    # fewer bars needed on weekly
    },
    "daily": {
        "fast_ema": 20,
        "slow_ema": 50,
        "swing_lookback": 5,
    },
    "h4": {
        "fast_ema": 20,
        "slow_ema": 50,
        "swing_lookback": 5,
    },
    "h1": {
        "fast_ema": 20,
        "slow_ema": 50,
        "swing_lookback": 5,
    },
    "m30": {
        "fast_ema": 9,
        "slow_ema": 21,
        "swing_lookback": 4,
    },
    "m15": {
        "fast_ema": 9,
        "slow_ema": 21,
        "swing_lookback": 3,
    },
}

# ---------------------------------------------------------------------------
# Break of Structure Parameters (per timeframe role)
# ---------------------------------------------------------------------------
BOS_PARAMS = {
    "weekly": {"swing_lookback": 3},
    "daily":  {"swing_lookback": 5},
    "h4":     {"swing_lookback": 5},
    "h1":     {"swing_lookback": 5},
    "m30":    {"swing_lookback": 4},
    "m15":    {"swing_lookback": 3},
}

# ---------------------------------------------------------------------------
# Signal Confluence Thresholds
# Per-tier minimum agreement required to validate that tier's signal.
# ---------------------------------------------------------------------------
CONFLUENCE = {
    "macro":        {"min_agree": 1, "total": 2},   # 1/2 macro TFs must agree
    "intermediate": {"min_agree": 1, "total": 2},   # 1/2 intermediate TFs
    "entry":        {"min_agree": 1, "total": 2},   # 1/2 entry TFs (LTF trigger)
}

# All 3 tiers must confirm the same direction for a HIGH-confidence signal.
# 2 tiers = MEDIUM. 1 tier = LOW / WAIT.
SIGNAL_THRESHOLDS = {
    "HIGH":   3,   # all 3 tiers confirmed
    "MEDIUM": 2,   # 2 of 3 tiers confirmed
}

# ---------------------------------------------------------------------------
# Risk Management (informational — no live trading)
# ---------------------------------------------------------------------------
RISK = {
    "risk_per_trade_pct": 1.0,
    "max_open_trades": 2,
    "default_rr_ratio": 2.0,
}
