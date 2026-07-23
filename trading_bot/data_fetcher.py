"""
trading_bot/data_fetcher.py
===========================
Downloads OHLCV data across all 6 configured timeframes using yfinance.

Hierarchy fetched:
  Weekly → Daily → 4H → 1H → 30M → 15M

Usage:
    from trading_bot.data_fetcher import DataFetcher
    fetcher = DataFetcher("BTCUSD")
    data = fetcher.fetch_all_timeframes()
    df_weekly = data["weekly"]
    df_daily  = data["daily"]
    df_h4     = data["h4"]
    df_h1     = data["h1"]
    df_m30    = data["m30"]
    df_m15    = data["m15"]
"""

import yfinance as yf
import pandas as pd
from typing import Optional
from trading_bot.config import SYMBOLS, TIMEFRAMES, TIMEFRAME_ORDER, TIERS


class DataFetcher:
    """
    Fetches OHLCV data for one symbol across all configured timeframes.

    Parameters
    ----------
    symbol : str  — key from config.SYMBOLS, e.g. "BTCUSD" or "XAUUSD"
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
        Download OHLCV for every role in TIMEFRAME_ORDER.

        Returns
        -------
        dict  role → pd.DataFrame (lowercase OHLCV columns, datetime index)
        """
        if verbose:
            tier_str = "  →  ".join(
                f"{TIMEFRAMES[r]['label']}" for r in TIMEFRAME_ORDER
            )
            print(f"  [{self.symbol}] {tier_str}")
            print()

        result: dict[str, pd.DataFrame] = {}
        for role in TIMEFRAME_ORDER:
            result[role] = self._fetch_one(role, verbose=verbose)

        self._cache = result
        return result

    def _fetch_one(
        self,
        role: str,
        interval: Optional[str] = None,
        period: Optional[str] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        cfg = TIMEFRAMES[role]
        _interval = interval or cfg["interval"]
        _period   = period   or cfg["period"]
        tier      = cfg["tier"].upper()

        if verbose:
            print(
                f"  [Fetch] {self.symbol:<8} │ {cfg['label']:<8} ({tier:<12}) "
                f"interval={_interval:<5} period={_period}"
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
                f"No data returned for {self.symbol} ({self.ticker}) "
                f"interval={_interval} period={_period}. "
                "Check connectivity or Yahoo Finance period limits."
            )

        df = _normalise(raw)

        if verbose:
            print(
                f"  {'':>43} → {len(df):>5} candles  "
                f"({df.index[0].strftime('%Y-%m-%d')} → "
                f"{df.index[-1].strftime('%Y-%m-%d')})"
            )

        return df


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Lowercase columns, keep OHLCV, drop NaN closes, name index."""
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
    """Convenience wrapper — fetch all timeframes for one symbol."""
    return DataFetcher(symbol).fetch_all_timeframes(verbose=verbose)


def fetch_all_symbols(verbose: bool = True) -> dict[str, dict[str, pd.DataFrame]]:
    """Fetch all timeframes for every symbol in config.SYMBOLS."""
    return {sym: fetch_symbol(sym, verbose=verbose) for sym in SYMBOLS}


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'─' * 60}")
        print(f"  {sym}")
        print(f"{'─' * 60}")
        data = fetch_symbol(sym)
        print()
        for role, df in data.items():
            tier = TIMEFRAMES[role]["tier"].upper()
            print(
                f"  {TIMEFRAMES[role]['label']:<8} ({tier:<12}) "
                f"{len(df):>5} rows   "
                f"last_close = {df['close'].iloc[-1]:.2f}"
            )
