"""
trading_bot/liquidity_sweep.py
================================
Liquidity Sweep (Stop Hunt) detection across all 6 timeframes.

What is a Liquidity Sweep?
--------------------------
Liquidity pools sit wherever retail traders place stop-loss orders:
  • Above swing highs / equal highs  → Buy-Side Liquidity  (BSL)
  • Below swing lows  / equal lows   → Sell-Side Liquidity (SSL)

A sweep occurs when price WICKS through a liquidity pool but then CLOSES
back on the other side.  This is smart money grabbing the stop orders
before reversing in the true intended direction.

  SSL Sweep (Bullish)  — wick below equal lows / swing low, CLOSES ABOVE
                          → retail shorts stopped out, smart money long
                          → expect a move UP

  BSL Sweep (Bearish)  — wick above equal highs / swing high, CLOSES BELOW
                          → retail longs stopped out, smart money short
                          → expect a move DOWN

Why this matters for entry
--------------------------
A sweep immediately before an Order Block / FVG = very high-probability
entry.  The sequence:
    SSL Sweep → Bullish BOS → price taps Bullish OB → BUY
    BSL Sweep → Bearish BOS → price taps Bearish OB → SELL

Equal Highs / Equal Lows
------------------------
Two swing highs (or lows) within EQUAL_TOLERANCE (0.25%) of each other
form a pool.  Price "knows" these clusters exist because stop orders
accumulate at those levels.

Usage:
    from trading_bot.liquidity_sweep import LiquiditySweepDetector
    lsd = LiquiditySweepDetector("BTCUSD", ta.results)
    lsd.detect_all()
    lsd.print_summary()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import TIMEFRAME_ORDER, TIMEFRAMES, TIERS
from trading_bot.trend_analysis import TimeframeTrend

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EQUAL_TOLERANCE  = 0.0025   # 0.25 % — highs / lows within this = equal
RECENT_BARS      = 12       # how many bars back counts as "recent"
MIN_WICK_RATIO   = 0.4      # wick must be ≥ 40 % of candle range to qualify


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LiquidityPool:
    """A cluster of equal highs (BSL) or equal lows (SSL)."""
    kind:        str           # "BSL" | "SSL"
    level:       float
    timestamps:  list[pd.Timestamp] = field(default_factory=list)
    swept:       bool = False
    sweep_ts:    Optional[pd.Timestamp] = None

    @property
    def count(self) -> int:
        return len(self.timestamps)

    @property
    def strength(self) -> str:
        return "Strong" if self.count >= 3 else "Normal"


@dataclass
class SweepEvent:
    """A confirmed liquidity sweep on one timeframe."""
    role:          str
    label:         str
    tier:          str
    timestamp:     pd.Timestamp   # candle that swept
    direction:     str            # "Bullish Sweep" | "Bearish Sweep"
    swept_kind:    str            # "SSL" | "BSL"
    swept_level:   float          # price level that was swept
    wick_low:      float          # actual wick extent
    wick_high:     float
    close:         float
    pool_count:    int            # how many swing points formed this pool
    bars_ago:      int = 0        # how many bars ago (computed after detection)

    @property
    def is_recent(self) -> bool:
        return self.bars_ago <= RECENT_BARS

    @property
    def strength(self) -> str:
        if self.pool_count >= 3:
            return "Strong"
        if self.pool_count == 2:
            return "Normal"
        return "Weak"

    @property
    def summary(self) -> str:
        age = f"{self.bars_ago}bars ago" if self.bars_ago else ""
        return (
            f"[{self.direction}] {self.label} @ {self.timestamp.strftime('%m-%d %H:%M')} "
            f"swept {self.swept_kind} {self.swept_level:.2f}  "
            f"pool={self.pool_count}pts  {self.strength}  {age}"
        )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class LiquiditySweepDetector:
    """
    Detects liquidity sweeps on every configured timeframe.

    Parameters
    ----------
    symbol        : str
    trend_results : dict[str, TimeframeTrend]
    """

    def __init__(self, symbol: str, trend_results: dict[str, TimeframeTrend]):
        self.symbol        = symbol
        self.trend_results = trend_results
        self.sweeps:  dict[str, list[SweepEvent]]    = {}
        self.pools:   dict[str, list[LiquidityPool]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_all(self) -> dict[str, list[SweepEvent]]:
        """Detect liquidity sweeps on every timeframe."""
        self.sweeps = {}
        self.pools  = {}
        for role in TIMEFRAME_ORDER:
            tr = self.trend_results.get(role)
            if tr is None or tr.df is None:
                continue
            pools, sweeps = self._detect_one(role, tr)
            self.pools[role]  = pools
            self.sweeps[role] = sweeps
        return self.sweeps

    def last_sweep(self, role: str) -> Optional[SweepEvent]:
        evts = self.sweeps.get(role, [])
        return evts[-1] if evts else None

    def recent_sweep(self, role: str, direction: Optional[str] = None) -> Optional[SweepEvent]:
        """
        Return the most recent sweep on this timeframe that:
          - is within RECENT_BARS bars of the last candle
          - optionally matches direction ("Bullish Sweep" or "Bearish Sweep")
        """
        for evt in reversed(self.sweeps.get(role, [])):
            if not evt.is_recent:
                continue
            if direction and evt.direction != direction:
                continue
            return evt
        return None

    def has_recent_bullish_sweep(self, roles: Optional[list[str]] = None) -> bool:
        targets = roles or ["m15", "m30"]
        return any(self.recent_sweep(r, "Bullish Sweep") for r in targets)

    def has_recent_bearish_sweep(self, roles: Optional[list[str]] = None) -> bool:
        targets = roles or ["m15", "m30"]
        return any(self.recent_sweep(r, "Bearish Sweep") for r in targets)

    def print_summary(self) -> None:
        """Print a complete liquidity sweep report."""
        _header(f"LIQUIDITY SWEEP DETECTOR — {self.symbol}")

        for tier_name, roles in TIERS.items():
            print(f"  ╔══ {tier_name.upper()} TIER")
            for role in roles:
                sweeps = self.sweeps.get(role, [])
                pools  = self.pools.get(role, [])
                cfg    = TIMEFRAMES[role]
                bsl    = [p for p in pools if p.kind == "BSL"]
                ssl    = [p for p in pools if p.kind == "SSL"]

                print(f"  ║")
                print(
                    f"  ╠─ {cfg['label']}  │  "
                    f"BSL pools: {len(bsl)}  SSL pools: {len(ssl)}  │  "
                    f"Sweeps: {len(sweeps)}"
                )

                recent = [s for s in sweeps[-6:] if s.is_recent]
                older  = [s for s in sweeps[-6:] if not s.is_recent]

                for s in recent:
                    dir_c = _col_dir(s.direction)
                    print(f"  ║  🔥 [{dir_c}] {s.summary}  ← RECENT")
                for s in older[-2:]:
                    dir_c = _col_dir(s.direction)
                    print(f"  ║     [{dir_c}] {s.summary}")
                if not sweeps:
                    print("  ║     (no sweeps detected)")

            print(f"  ╚{'═' * 52}")
            print()

        _divider()

    # ------------------------------------------------------------------
    # Private — single-timeframe
    # ------------------------------------------------------------------

    def _detect_one(
        self,
        role: str,
        tr:   TimeframeTrend,
    ) -> tuple[list[LiquidityPool], list[SweepEvent]]:

        df  = tr.df.copy()
        cfg = TIMEFRAMES[role]

        highs      = df["high"].values
        lows       = df["low"].values
        closes     = df["close"].values
        opens      = df["open"].values
        timestamps = list(df.index)
        n          = len(df)

        # Swing markers from TrendAnalyzer
        is_sh = df.get("is_swing_high", pd.Series(False, index=df.index)).values
        is_sl = df.get("is_swing_low",  pd.Series(False, index=df.index)).values

        # Collect swing points
        swing_highs: list[tuple[int, float]] = [(i, float(highs[i])) for i in range(n) if is_sh[i]]
        swing_lows:  list[tuple[int, float]] = [(i, float(lows[i]))  for i in range(n) if is_sl[i]]

        # Build BSL pools (equal highs)
        bsl_pools = self._cluster_levels(swing_highs, "BSL")
        ssl_pools = self._cluster_levels(swing_lows,  "SSL", timestamps)

        pools = bsl_pools + ssl_pools

        # Detect sweeps
        sweeps: list[SweepEvent] = []
        used_pools: set[int] = set()

        for i in range(1, n):
            close = float(closes[i])
            high  = float(highs[i])
            low   = float(lows[i])
            open_ = float(opens[i])
            rng   = high - low or 1e-9

            # Check BSL sweeps (bearish)
            for pi, pool in enumerate(bsl_pools):
                if pi in used_pools:
                    continue
                last_pool_bar = max(
                    (idx for idx, _ in
                     [(j, swing_highs[j][0]) for j in range(len(swing_highs))
                      if abs(swing_highs[j][1] - pool.level) / pool.level < EQUAL_TOLERANCE]
                     ), default=0
                )
                if high > pool.level and close < pool.level:
                    wick_size = high - max(open_, close)
                    if wick_size / rng >= MIN_WICK_RATIO:
                        sweeps.append(SweepEvent(
                            role=role, label=cfg["label"], tier=cfg["tier"],
                            timestamp=timestamps[i],
                            direction="Bearish Sweep",
                            swept_kind="BSL",
                            swept_level=pool.level,
                            wick_low=low, wick_high=high,
                            close=close,
                            pool_count=pool.count,
                        ))
                        pool.swept    = True
                        pool.sweep_ts = timestamps[i]
                        used_pools.add(pi)

            # Check SSL sweeps (bullish)
            for pi, pool in enumerate(ssl_pools):
                real_pi = pi + len(bsl_pools)
                if real_pi in used_pools:
                    continue
                if low < pool.level and close > pool.level:
                    wick_size = min(open_, close) - low
                    if wick_size / rng >= MIN_WICK_RATIO:
                        sweeps.append(SweepEvent(
                            role=role, label=cfg["label"], tier=cfg["tier"],
                            timestamp=timestamps[i],
                            direction="Bullish Sweep",
                            swept_kind="SSL",
                            swept_level=pool.level,
                            wick_low=low, wick_high=high,
                            close=close,
                            pool_count=pool.count,
                        ))
                        pool.swept    = True
                        pool.sweep_ts = timestamps[i]
                        used_pools.add(real_pi)

        # Stamp bars_ago on each sweep
        for s in sweeps:
            try:
                bar_idx = timestamps.index(s.timestamp)
                s.bars_ago = n - 1 - bar_idx
            except ValueError:
                s.bars_ago = 999

        return pools, sweeps

    @staticmethod
    def _cluster_levels(
        points:    list[tuple[int, float]],
        kind:      str,
        timestamps: Optional[list] = None,
    ) -> list[LiquidityPool]:
        """Group swing points within EQUAL_TOLERANCE into liquidity pools."""
        pools: list[LiquidityPool] = []
        used: set[int] = set()

        for i, (idx_i, price_i) in enumerate(points):
            if i in used:
                continue
            cluster_prices = [price_i]
            cluster_ts     = [timestamps[idx_i]] if timestamps else []
            for j, (idx_j, price_j) in enumerate(points):
                if j <= i or j in used:
                    continue
                if abs(price_i - price_j) / price_i < EQUAL_TOLERANCE:
                    cluster_prices.append(price_j)
                    if timestamps:
                        cluster_ts.append(timestamps[idx_j])
                    used.add(j)
            used.add(i)

            if len(cluster_prices) >= 1:
                pools.append(LiquidityPool(
                    kind=kind,
                    level=float(np.mean(cluster_prices)),
                    timestamps=cluster_ts,
                ))

        return pools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CODES = {"green": "\033[92m", "red": "\033[91m", "yellow": "\033[93m"}
_RESET = "\033[0m"


def _col_dir(direction: str) -> str:
    c = _CODES["green"] if "Bullish" in direction else _CODES["red"]
    return f"{c}{direction}{_RESET}"


def _header(t: str) -> None:
    print("=" * 60)
    print(f"  {t}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from trading_bot.data_fetcher import fetch_symbol
    from trading_bot.trend_analysis import TrendAnalyzer

    for sym in ["BTCUSD", "XAUUSD"]:
        print(f"\n{'#' * 62}\n  {sym}\n{'#' * 62}")
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data)
        ta.analyze_all()
        lsd  = LiquiditySweepDetector(sym, ta.results)
        lsd.detect_all()
        lsd.print_summary()
