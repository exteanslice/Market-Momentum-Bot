"""
trading_bot/data_fetcher.py
===========================
Downloads OHLCV price data across multiple timeframes using yfinance.

Usage:
    from trading_bot.data_fetcher import DataFetcher
    fetcher = DataFetcher("BTCUSD")
    data = fetcher.fetch_all_timeframes()
    df_4h = data["trend"]
    df_1h = data["intermediate"]
    df_15m = data["entry"]
"""

import yfinance as yf
import pandas as pd
from typing import Optional
from trading_bot.config import SYMBOLS, TIMEFRAMES, TIMEFRAME_ORDER


class DataFetcher:
    """
    Fetches OHLCV data for a single symbol across all configured timeframes.

    Parameters
    ----------
    symbol : str  — key from config.SYMBOLS e.g. "BTCUSD" or "XAUUSD"
    """

    def __init__(self, symbol: str):
        if symbol not in SYMBOLS:
            raise ValueError(
                f"Symbol '{symbol}' not in config.SYMBOLS. "
                f"Available: {list(SYMBOLS.keys())}"
            )
        self.symbol = symbol
        self.ticker = SYMBOLS[symbol]["ticker"]
        self._cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_all_timeframes(self, verbose: bool = True) -> dict[str, pd.DataFrame]:
        """
        Download data for every timeframe defined in config.TIMEFRAME_ORDER.

        Returns
        -------
        dict  timeframe_role → pd.DataFrame (OHLCV, datetime index)
        """
        result: dict[str, pd.DataFrame] = {}
        for role in TIMEFRAME_ORDER:
            tf = TIMEFRAMES[role]
            df = self.fetch(role, verbose=verbose)
            result[role] = df
        self._cache = result
        return result

    def fetch(
        self,
        timeframe_role: str,
        interval: Optional[str] = None,
        period: Optional[str] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Download OHLCV for one timeframe role ("trend", "intermediate", "entry").
        Optionally override interval/period directly.

        Returns
        -------
        pd.DataFrame  with lowercase columns: open, high, low, close, volume
                      indexed by datetime (UTC aware)
        """
        if timeframe_role not in TIMEFRAMES:
            raise ValueError(
                f"Unknown timeframe role '{timeframe_role}'. "
                f"Available: {list(TIMEFRAMES.keys())}"
            )

        tf_cfg = TIMEFRAMES[timeframe_role]
        _interval = interval or tf_cfg["interval"]
        _period = period or tf_cfg["period"]

        if verbose:
            print(
                f"  [Fetch] {self.symbol} | {tf_cfg['label']:<22} "
                f"interval={_interval:<4}  period={_period}"
            )

        raw = yf.download(
            tickers=self.ticker,
            interval=_interval,
            period=_period,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )

        if raw.empty:
            raise RuntimeError(
                f"No data for {self.symbol} ({self.ticker}) "
                f"interval={_interval} period={_period}. "
                "Check your internet connection or Yahoo Finance limits."
            )

        df = self._normalise(raw)

        if verbose:
            print(
                f"           → {len(df):>5} candles  "
                f"({df.index[0].strftime('%Y-%m-%d')} → "
                f"{df.index[-1].strftime('%Y-%m-%d')})"
            )

        return df

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
        """Lowercase columns, keep OHLCV, ensure datetime index."""
        raw.columns = [
            c[0].lower() if isinstance(c, tuple) else c.lower()
            for c in raw.columns
        ]
        keep = [c for c in ("open", "high", "low", "close", "volume") if c in raw.columns]
        df = raw[keep].copy()
        df.index.name = "datetime"
        df = df.dropna(subset=["close"])
        return df


def fetch_symbol(symbol: str, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """
    Module-level convenience function.
    Returns all timeframe DataFrames for one symbol.
    """
    return DataFetcher(symbol).fetch_all_timeframes(verbose=verbose)


def fetch_all_symbols(verbose: bool = True) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Fetch all timeframes for every symbol in config.SYMBOLS.

    Returns
    -------
    dict  symbol → { timeframe_role → pd.DataFrame }
    """
    return {sym: fetch_symbol(sym, verbose=verbose) for sym in SYMBOLS}


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n── {sym} ──────────────────────────────")
        data = fetch_symbol(sym)
        for role, df in data.items():
            print(f"  {role:>14}: {len(df)} rows  last_close={df['close'].iloc[-1]:.2f}")
