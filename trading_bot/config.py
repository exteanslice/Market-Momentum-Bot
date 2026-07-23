"""
trading_bot/config.py
=====================
Central configuration for the trading bot.
Edit symbols, timeframe, and strategy parameters here.
"""

# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------
SYMBOLS = {
    "BTCUSD": {
        "ticker": "BTC-USD",          # Yahoo Finance ticker
        "description": "Bitcoin / US Dollar",
        "pip_size": 1.0,              # Minimum price movement (1 USD for BTC)
        "display_decimals": 2,
    },
    "XAUUSD": {
        "ticker": "GC=F",             # Gold Futures on Yahoo Finance
        "description": "Gold / US Dollar (Futures)",
        "pip_size": 0.1,
        "display_decimals": 2,
    },
}

# ---------------------------------------------------------------------------
# Timeframe
# ---------------------------------------------------------------------------
# Valid intervals for yfinance: 1m, 2m, 5m, 15m, 30m, 60m, 90m,
#                               1h, 1d, 5d, 1wk, 1mo, 3mo
INTERVAL = "1h"          # Candle interval
LOOKBACK_PERIOD = "60d"  # How far back to fetch data

# ---------------------------------------------------------------------------
# Trend Analysis Parameters
# ---------------------------------------------------------------------------
TREND = {
    "fast_ma": 20,        # Fast moving average period (EMA)
    "slow_ma": 50,        # Slow moving average period (EMA)
    "swing_lookback": 5,  # Bars each side to confirm a swing high/low
}

# ---------------------------------------------------------------------------
# Break of Structure (BOS) Parameters
# ---------------------------------------------------------------------------
BOS = {
    "swing_lookback": 5,           # Bars each side for swing detection
    "min_structure_pips": 10,      # Minimum distance (in pips) for a valid BOS
    "confirmation_closes": 1,      # How many closes beyond the level to confirm
}

# ---------------------------------------------------------------------------
# Risk Management (for future use)
# ---------------------------------------------------------------------------
RISK = {
    "risk_per_trade_pct": 1.0,    # % of account to risk per trade
    "max_open_trades": 2,
    "default_rr_ratio": 2.0,      # Reward : Risk ratio target
}
