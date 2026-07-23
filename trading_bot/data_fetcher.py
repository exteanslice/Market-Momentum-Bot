"""
trading_bot/data_fetcher.py
===========================
Fetches OHLCV price data for configured symbols using yfinance.

Usage:
    from trading_bot.data_fetcher import fetch_ohlcv
    df = fetch_ohlcv("BTCUSD")
"""

import yfinance as yf
import pandas as pd
from trading_bot.config import SYMBOLS, INTERVAL, LOOKBACK_PERIOD


def fetch_ohlcv(symbol: str, interval: str = INTERVAL, period: str = LOOKBACK_PERIOD) -> pd.DataFrame:
    """
    Download OHLCV data for a symbol defined in config.SYMBOLS.

    Parameters
    ----------
    symbol  : str  — key from config.SYMBOLS, e.g. "BTCUSD" or "XAUUSD"
    interval: str  — candle interval (default from config)
    period  : str  — lookback window, e.g. "60d" (default from config)

    Returns
    -------
    pd.DataFrame with columns: open, high, low, close, volume
                  indexed by datetime (UTC)
    """
    if symbol not in SYMBOLS:
        raise ValueError(
            f"Symbol '{symbol}' not found in config.SYMBOLS. "
            f"Available: {list(SYMBOLS.keys())}"
        )

    ticker = SYMBOLS[symbol]["ticker"]
    print(f"[DataFetcher] Downloading {symbol} ({ticker}) | interval={interval} | period={period}")

    raw = yf.download(
        tickers=ticker,
        interval=interval,
        period=period,
        auto_adjust=True,   # Adjusts for splits/dividends
        progress=False,
    )

    if raw.empty:
        raise RuntimeError(f"No data returned for {symbol} ({ticker}). Check your internet connection or ticker.")

    # Normalise column names to lowercase
    raw.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in raw.columns]

    # Keep only the standard OHLCV columns
    df = raw[["open", "high", "low", "close", "volume"]].copy()
    df.index.name = "datetime"

    print(f"[DataFetcher] {symbol}: {len(df)} candles loaded "
          f"({df.index[0].date()} → {df.index[-1].date()})")
    return df


def fetch_all(interval: str = INTERVAL, period: str = LOOKBACK_PERIOD) -> dict[str, pd.DataFrame]:
    """
    Convenience wrapper — fetch data for every symbol in config.SYMBOLS.

    Returns
    -------
    dict  symbol_key → pd.DataFrame
    """
    return {sym: fetch_ohlcv(sym, interval, period) for sym in SYMBOLS}


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for sym in ["BTCUSD", "XAUUSD"]:
        df = fetch_ohlcv(sym)
        print(df.tail(3))
        print()
