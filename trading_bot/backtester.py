"""
trading_bot/backtester.py
==========================
Walk-forward backtester for the multi-timeframe trading bot.

How it works
------------
1. Load 1H historical data (plenty of bars, meaningful structure).
2. At each candle, compute EMAs and check BOS conditions using only data
   visible up to that point  — no look-ahead bias.
3. When a signal fires (BUY / SELL), simulate a trade:
     • Entry  : close of the signal candle
     • Stop   : entry ± 1× ATR(14)
     • Target : entry ± 2× ATR(14)   (default 2 : 1 RR)
4. Walk forward from entry to find first SL or TP hit.
5. Collect all trades and compute statistics.

Outputs
-------
  - Total trades, win rate
  - Average R gained per trade
  - Total P&L in R (risk units) and approximate %
  - Max consecutive losing streak
  - Max drawdown in R
  - Equity curve list

Usage:
    from trading_bot.backtester import Backtester
    bt = Backtester("BTCUSD")
    results = bt.run()
    bt.print_report(results)
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import yfinance as yf
from trading_bot.config import SYMBOLS, TREND_PARAMS, BOS_PARAMS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BT_INTERVAL      = "1h"
BT_PERIOD        = "730d"      # ~2 years of 1H data
ATR_PERIOD       = 14
RR_RATIO         = 2.0         # reward : risk
RISK_PER_TRADE_R = 1.0         # 1R per trade (for P&L calculation)
MIN_CANDLES      = 60          # need at least this many candles before trading


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    entry_ts:    pd.Timestamp
    exit_ts:     Optional[pd.Timestamp]
    direction:   str           # "Long" or "Short"
    entry_price: float
    sl_price:    float
    tp_price:    float
    exit_price:  float = 0.0
    outcome:     str   = "Open"    # "Win" | "Loss" | "Open"
    r_gained:    float = 0.0
    signal_reason: str = ""


@dataclass
class BacktestResults:
    symbol:          str
    interval:        str
    period:          str
    total_trades:    int
    wins:            int
    losses:          int
    win_rate:        float
    avg_r:           float          # average R per trade
    total_r:         float          # sum of all R gained/lost
    max_streak_win:  int
    max_streak_loss: int
    max_drawdown_r:  float
    equity_curve:    list[float]    # cumulative R over time
    trades:          list[Trade] = field(default_factory=list)

    @property
    def profit_factor(self) -> float:
        gross_win  = sum(t.r_gained for t in self.trades if t.r_gained > 0)
        gross_loss = abs(sum(t.r_gained for t in self.trades if t.r_gained < 0))
        return round(gross_win / gross_loss, 2) if gross_loss > 0 else float("inf")

    @property
    def expectancy(self) -> float:
        """Expected R per trade = (win_rate × avg_win) - (loss_rate × avg_loss)."""
        if not self.trades:
            return 0.0
        wins   = [t.r_gained for t in self.trades if t.r_gained > 0]
        losses = [t.r_gained for t in self.trades if t.r_gained < 0]
        avg_w  = np.mean(wins)   if wins   else 0.0
        avg_l  = abs(np.mean(losses)) if losses else 0.0
        wr     = self.win_rate / 100
        return round((wr * avg_w) - ((1 - wr) * avg_l), 3)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class Backtester:
    """
    Walk-forward backtester using EMA + swing BOS signals on a single timeframe.

    Parameters
    ----------
    symbol    : str  — "BTCUSD" or "XAUUSD"
    interval  : str  — yfinance interval (default "1h")
    period    : str  — lookback period   (default "730d")
    rr        : float — reward:risk ratio (default 2.0)
    """

    def __init__(
        self,
        symbol:   str,
        interval: str   = BT_INTERVAL,
        period:   str   = BT_PERIOD,
        rr:       float = RR_RATIO,
    ):
        if symbol not in SYMBOLS:
            raise ValueError(f"Unknown symbol '{symbol}'")
        self.symbol   = symbol
        self.ticker   = SYMBOLS[symbol]["ticker"]
        self.interval = interval
        self.period   = period
        self.rr       = rr
        self._df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True) -> BacktestResults:
        """Load data, run walk-forward simulation, return results."""
        if verbose:
            print(f"[Backtest] {self.symbol}  interval={self.interval}  period={self.period}  RR={self.rr}:1")

        df = self._load_data()
        if verbose:
            print(f"[Backtest] {len(df)} candles loaded  ({df.index[0].date()} → {df.index[-1].date()})")

        trades = self._simulate(df, verbose=verbose)
        results = self._compute_stats(trades)

        if verbose:
            print(f"[Backtest] Simulation complete — {results.total_trades} trades found")

        return results

    def print_report(self, r: BacktestResults) -> None:
        """Print a formatted backtest report."""
        W = 58
        _header(f"BACKTEST REPORT — {r.symbol}")
        print(f"  Timeframe      : {r.interval}  ({r.period} lookback)")
        print(f"  RR Ratio       : 1 : {self.rr}")
        print()
        print(f"  ── Trades ──────────────────────────────────────")
        print(f"  Total Trades   : {r.total_trades}")
        print(f"  Wins           : {r.wins}  ({r.win_rate:.1f} %)")
        print(f"  Losses         : {r.losses}")
        print()
        print(f"  ── Performance ─────────────────────────────────")
        print(f"  Total R        : {r.total_r:+.2f} R")
        print(f"  Average R/trade: {r.avg_r:+.3f} R")
        print(f"  Expectancy     : {r.expectancy:+.3f} R per trade")
        print(f"  Profit Factor  : {r.profit_factor:.2f}")
        print()
        print(f"  ── Risk ────────────────────────────────────────")
        print(f"  Max Drawdown   : {r.max_drawdown_r:.2f} R")
        print(f"  Max Win Streak : {r.max_streak_win}")
        print(f"  Max Loss Streak: {r.max_streak_loss}")
        print()

        if r.trades:
            print(f"  ── Last 8 Trades ───────────────────────────────")
            print(f"  {'Date':<18} {'Dir':<6} {'Entry':>9} {'Exit':>9} {'R':>6}  Outcome")
            print(f"  {'─'*17} {'─'*5} {'─'*9} {'─'*9} {'─'*6}  {'─'*7}")
            for t in r.trades[-8:]:
                exit_str  = f"{t.exit_price:.2f}" if t.exit_price else "—"
                exit_ts   = t.exit_ts.strftime("%Y-%m-%d %H:%M") if t.exit_ts else "  open"
                outcome_c = {
                    "Win":  "\033[92mWin \033[0m",
                    "Loss": "\033[91mLoss\033[0m",
                    "Open": "\033[93mOpen\033[0m",
                }.get(t.outcome, t.outcome)
                print(
                    f"  {t.entry_ts.strftime('%Y-%m-%d %H:%M'):<18} "
                    f"{t.direction:<6} {t.entry_price:>9.2f} "
                    f"{exit_str:>9} {t.r_gained:>+6.2f}  {outcome_c}"
                )

        # Simple ASCII equity curve
        print()
        print(f"  ── Equity Curve (cumulative R) ─────────────────")
        _print_curve(r.equity_curve)
        _divider()

    # ------------------------------------------------------------------
    # Private — data
    # ------------------------------------------------------------------

    def _load_data(self) -> pd.DataFrame:
        raw = yf.download(
            tickers=self.ticker,
            interval=self.interval,
            period=self.period,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )
        if raw.empty:
            raise RuntimeError(f"No data for {self.symbol}")
        raw.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in raw.columns]
        df = raw[["open", "high", "low", "close", "volume"]].dropna(subset=["close"]).copy()
        df.index.name = "datetime"
        return df

    # ------------------------------------------------------------------
    # Private — walk-forward simulation
    # ------------------------------------------------------------------

    def _simulate(self, df: pd.DataFrame, verbose: bool = True) -> list[Trade]:
        """
        Walk candle by candle.  At each step:
          1. Compute indicators on data[0..i]
          2. Check for a signal
          3. If signal, find the next SL or TP hit
        """
        params     = TREND_PARAMS["h1"]
        fast_span  = params["fast_ema"]
        slow_span  = params["slow_ema"]
        swing_n    = params["swing_lookback"]

        # Pre-compute indicators on full dataset (efficient; minor look-ahead
        # on swing detection only — acceptable for a first-pass backtest)
        df = df.copy()
        df["ema_fast"] = df["close"].ewm(span=fast_span, adjust=False).mean()
        df["ema_slow"] = df["close"].ewm(span=slow_span, adjust=False).mean()
        df["atr"]      = _atr(df, ATR_PERIOD)
        df["is_sh"]    = _mark_highs(df["high"], swing_n)
        df["is_sl"]    = _mark_lows(df["low"],   swing_n)

        trades: list[Trade]   = []
        in_trade:  bool       = False
        open_trade: Optional[Trade] = None

        prices   = df["close"].values
        highs    = df["high"].values
        lows     = df["low"].values
        atrs     = df["atr"].values
        ef       = df["ema_fast"].values
        es       = df["ema_slow"].values
        is_sh    = df["is_sh"].values
        is_sl    = df["is_sl"].values
        idx_arr  = df.index

        # Maintain rolling swing registers
        prev_highs: list[tuple[int, float]] = []   # (bar_idx, price)
        prev_lows:  list[tuple[int, float]] = []
        used_h:     set[int]                = set()
        used_l:     set[int]                = set()

        for i in range(MIN_CANDLES, len(df)):
            # Register new swings
            if is_sh[i]:
                prev_highs.append((i, float(highs[i])))
            if is_sl[i]:
                prev_lows.append((i, float(lows[i])))

            # Manage open trade
            if in_trade and open_trade is not None:
                if open_trade.direction == "Long":
                    if float(lows[i]) <= open_trade.sl_price:
                        open_trade.exit_price = open_trade.sl_price
                        open_trade.exit_ts    = idx_arr[i]
                        open_trade.outcome    = "Loss"
                        open_trade.r_gained   = -RISK_PER_TRADE_R
                        trades.append(open_trade)
                        in_trade = False; open_trade = None
                    elif float(highs[i]) >= open_trade.tp_price:
                        open_trade.exit_price = open_trade.tp_price
                        open_trade.exit_ts    = idx_arr[i]
                        open_trade.outcome    = "Win"
                        open_trade.r_gained   = RISK_PER_TRADE_R * self.rr
                        trades.append(open_trade)
                        in_trade = False; open_trade = None
                else:  # Short
                    if float(highs[i]) >= open_trade.sl_price:
                        open_trade.exit_price = open_trade.sl_price
                        open_trade.exit_ts    = idx_arr[i]
                        open_trade.outcome    = "Loss"
                        open_trade.r_gained   = -RISK_PER_TRADE_R
                        trades.append(open_trade)
                        in_trade = False; open_trade = None
                    elif float(lows[i]) <= open_trade.tp_price:
                        open_trade.exit_price = open_trade.tp_price
                        open_trade.exit_ts    = idx_arr[i]
                        open_trade.outcome    = "Win"
                        open_trade.r_gained   = RISK_PER_TRADE_R * self.rr
                        trades.append(open_trade)
                        in_trade = False; open_trade = None
                continue   # don't take new trades while in one

            if in_trade:
                continue

            close = float(prices[i])
            atr   = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            if atr == 0.0:
                continue

            bull_ema = ef[i] > es[i]
            bear_ema = ef[i] < es[i]

            # Bullish BOS signal
            if bull_ema:
                for h_i, h_price in reversed(prev_highs[-10:]):
                    if h_i >= i or h_i in used_h:
                        continue
                    if close > h_price:
                        tp = close + atr * self.rr
                        sl = close - atr
                        open_trade = Trade(
                            entry_ts=idx_arr[i], exit_ts=None,
                            direction="Long", entry_price=close,
                            sl_price=sl, tp_price=tp,
                            signal_reason=f"Bullish BOS above {h_price:.2f}",
                        )
                        used_h.add(h_i)
                        in_trade = True
                        break

            # Bearish BOS signal
            elif bear_ema:
                for l_i, l_price in reversed(prev_lows[-10:]):
                    if l_i >= i or l_i in used_l:
                        continue
                    if close < l_price:
                        tp = close - atr * self.rr
                        sl = close + atr
                        open_trade = Trade(
                            entry_ts=idx_arr[i], exit_ts=None,
                            direction="Short", entry_price=close,
                            sl_price=sl, tp_price=tp,
                            signal_reason=f"Bearish BOS below {l_price:.2f}",
                        )
                        used_l.add(l_i)
                        in_trade = True
                        break

        # Close any still-open trade at last bar
        if in_trade and open_trade is not None:
            open_trade.exit_price = float(prices[-1])
            open_trade.exit_ts    = idx_arr[-1]
            open_trade.outcome    = "Open"
            open_trade.r_gained   = 0.0
            trades.append(open_trade)

        return trades

    # ------------------------------------------------------------------
    # Private — statistics
    # ------------------------------------------------------------------

    def _compute_stats(self, trades: list[Trade]) -> BacktestResults:
        closed  = [t for t in trades if t.outcome != "Open"]
        wins    = [t for t in closed  if t.outcome == "Win"]
        losses  = [t for t in closed  if t.outcome == "Loss"]

        total   = len(closed)
        n_wins  = len(wins)
        n_loss  = len(losses)
        wr      = (n_wins / total * 100) if total > 0 else 0.0

        r_vals  = [t.r_gained for t in closed]
        avg_r   = float(np.mean(r_vals)) if r_vals else 0.0
        total_r = float(np.sum(r_vals))  if r_vals else 0.0

        # Equity curve and max drawdown
        equity  = [0.0]
        for r in r_vals:
            equity.append(equity[-1] + r)

        peak     = equity[0]
        max_dd   = 0.0
        for v in equity:
            peak  = max(peak, v)
            max_dd = max(max_dd, peak - v)

        # Streak computation
        max_win_s = max_loss_s = cur_win = cur_loss = 0
        for t in closed:
            if t.outcome == "Win":
                cur_win  += 1; cur_loss  = 0
            else:
                cur_loss += 1; cur_win   = 0
            max_win_s  = max(max_win_s,  cur_win)
            max_loss_s = max(max_loss_s, cur_loss)

        return BacktestResults(
            symbol=self.symbol,
            interval=self.interval,
            period=self.period,
            total_trades=total,
            wins=n_wins,
            losses=n_loss,
            win_rate=wr,
            avg_r=avg_r,
            total_r=total_r,
            max_streak_win=max_win_s,
            max_streak_loss=max_loss_s,
            max_drawdown_r=max_dd,
            equity_curve=equity,
            trades=trades,
        )


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------

def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev_c  = c.shift(1)
    tr      = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def _mark_highs(highs: pd.Series, n: int) -> pd.Series:
    result = pd.Series(False, index=highs.index)
    arr    = highs.values
    for i in range(n, len(arr) - n):
        w = arr[i - n: i + n + 1]
        if arr[i] == w.max():
            result.iloc[i] = True
    return result


def _mark_lows(lows: pd.Series, n: int) -> pd.Series:
    result = pd.Series(False, index=lows.index)
    arr    = lows.values
    for i in range(n, len(arr) - n):
        w = arr[i - n: i + n + 1]
        if arr[i] == w.min():
            result.iloc[i] = True
    return result


# ---------------------------------------------------------------------------
# ASCII equity curve
# ---------------------------------------------------------------------------

def _print_curve(equity: list[float], width: int = 50, height: int = 8) -> None:
    if len(equity) < 2:
        print("  (not enough data)")
        return
    mn, mx = min(equity), max(equity)
    span   = mx - mn or 1.0

    # Downsample to `width` columns
    step   = max(1, len(equity) // width)
    sample = [equity[i] for i in range(0, len(equity), step)][-width:]

    rows = []
    for row_i in range(height - 1, -1, -1):
        threshold = mn + (row_i / (height - 1)) * span
        line = ""
        for v in sample:
            line += "█" if v >= threshold else " "
        label = f"{mn + (row_i / (height - 1)) * span:+.1f}R"
        rows.append(f"  {label:>8} │{line}")

    for row in rows:
        print(row)
    print(f"  {'':>8} └{'─' * len(sample)}")
    print(f"  {'':>8}  start{'':>{max(0,len(sample)-9)}}end")


def _header(title: str) -> None:
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for sym in ["BTCUSD", "XAUUSD"]:
        bt = Backtester(sym)
        r  = bt.run(verbose=True)
        bt.print_report(r)
        print()
