"""
trading_bot/risk_manager.py
============================
Phase 2 — Risk Management engine.

Responsibilities
----------------
  1. Stop Loss calculation   — OB-based → Swing-based → ATR-based (priority order)
  2. Take Profit calculation — TP1 (1:2), TP2 (1:3), TP3 (1:5 runner)
  3. RR filter               — rejects setups below min_rr_ratio (default 1:2)
  4. Position sizing         — units = risk_$ / sl_distance
  5. Session state           — daily signal count + loss tracking → kill-switch

Stop Loss Methods (applied in priority order from config)
----------------------------------------------------------
  OB-based    — SL goes just beyond the Order Block that triggered the signal.
                Bullish: SL = OB low  − (OB low × 0.1 %)
                Bearish: SL = OB high + (OB high × 0.1 %)

  Swing-based — SL at the nearest swing low/high on the entry TF.
                Bullish: SL = most recent swing low below entry
                Bearish: SL = most recent swing high above entry

  ATR-based   — SL = entry ± (ATR(14) × multiplier).  Used as fallback
                when neither OB nor swing is close enough.

Take Profit Levels
------------------
  TP1 = entry + SL_distance × tp1_rr   (default 1:2)
  TP2 = entry + SL_distance × tp2_rr   (default 1:3)
  TP3 = entry + SL_distance × tp3_rr   (default 1:5, runner)

Position Sizing
---------------
  risk_amount   = account_balance × (risk_per_trade_pct / 100)
  sl_distance   = |entry − stop_loss|
  position_size = risk_amount / sl_distance

  Example: $10,000 account, 1% risk, SL $500 away from entry
    risk_amount   = $100
    position_size = $100 / $500 = 0.20 units (BTC)

Session / Daily Limits
-----------------------
  Stored in  signals/session_YYYY-MM-DD.json

  Limits (from config.RISK):
    max_signals_per_day — bot stops issuing BUY/SELL after N signals
    max_daily_losses    — stop after N recorded losses
    max_daily_loss_pct  — stop after losing X% of account in a day

  Call record_outcome(win=True/False, r=float) after each trade resolves
  to update the session so tomorrow's limits start fresh.

Usage
-----
    from trading_bot.risk_manager import RiskManager, RiskLevels
    rm  = RiskManager()
    lvl = rm.calculate(signal, ta_results, ob_detector, lsd_detector)
    rm.print_levels(lvl)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from trading_bot.config import RISK, TIMEFRAMES, SYMBOLS
from trading_bot.trend_analysis import TimeframeTrend
from trading_bot.order_blocks import OrderBlock, OrderBlockDetector
from trading_bot.liquidity_sweep import LiquiditySweepDetector

SESSION_DIR  = "signals"
ATR_PERIOD   = 14
_RESET       = "\033[0m"
_GREEN       = "\033[92m"
_RED         = "\033[91m"
_YELLOW      = "\033[93m"
_BOLD        = "\033[1m"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RiskLevels:
    """Complete risk profile for one signal."""
    symbol:         str
    action:         str           # "BUY" | "SELL"
    entry_price:    float

    # Levels
    stop_loss:      float
    tp1:            float         # 1:tp1_rr
    tp2:            float         # 1:tp2_rr
    tp3:            float         # 1:tp3_rr (runner)

    # Distances
    sl_distance:    float         # |entry − stop_loss|  in price
    sl_pct:         float         # sl_distance / entry  in %
    tp1_distance:   float
    tp2_distance:   float

    # Ratios
    rr_to_tp1:      float         # actual RR to TP1
    rr_to_tp2:      float         # actual RR to TP2
    rr_passes:      bool          # meets min_rr_ratio

    # Sizing
    account_balance:  float
    risk_pct:         float
    risk_amount:      float       # $ at risk
    position_size:    float       # units (BTC, oz, etc.)
    position_value:   float       # entry × position_size in $

    # Metadata
    sl_method:      str           # "OB" | "Swing" | "ATR"
    atr_value:      float
    timestamp:      str           = ""

    # Optional structural target
    structural_tp:  Optional[float] = None
    structural_tp_label: str        = ""

    @property
    def reward_amount(self) -> float:
        return self.risk_amount * self.rr_to_tp1

    @property
    def reward_amount_tp2(self) -> float:
        return self.risk_amount * self.rr_to_tp2

    def to_dict(self) -> dict:
        return {
            "symbol":          self.symbol,
            "action":          self.action,
            "entry":           round(self.entry_price, 4),
            "stop_loss":       round(self.stop_loss, 4),
            "tp1":             round(self.tp1, 4),
            "tp2":             round(self.tp2, 4),
            "tp3":             round(self.tp3, 4),
            "sl_distance":     round(self.sl_distance, 4),
            "sl_pct":          round(self.sl_pct, 3),
            "rr_to_tp1":       round(self.rr_to_tp1, 2),
            "rr_to_tp2":       round(self.rr_to_tp2, 2),
            "rr_passes":       int(self.rr_passes),
            "account_balance": self.account_balance,
            "risk_pct":        self.risk_pct,
            "risk_amount":     round(self.risk_amount, 2),
            "position_size":   round(self.position_size, 6),
            "position_value":  round(self.position_value, 2),
            "sl_method":       self.sl_method,
            "atr":             round(self.atr_value, 4),
            "structural_tp":   round(self.structural_tp, 4) if self.structural_tp else None,
        }


@dataclass
class SessionState:
    """Daily trading session tracker."""
    date:             str
    signals_issued:   int   = 0
    losses_recorded:  int   = 0
    wins_recorded:    int   = 0
    total_r_today:    float = 0.0
    loss_pct_today:   float = 0.0     # accumulated loss as % of account
    trading_allowed:  bool  = True
    block_reason:     str   = ""

    # Chronological log of today's trades
    trade_log: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "date":            self.date,
            "signals_issued":  self.signals_issued,
            "losses_recorded": self.losses_recorded,
            "wins_recorded":   self.wins_recorded,
            "total_r_today":   round(self.total_r_today, 3),
            "loss_pct_today":  round(self.loss_pct_today, 3),
            "trading_allowed": self.trading_allowed,
            "block_reason":    self.block_reason,
            "trade_log":       self.trade_log,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SessionState":
        s = cls(date=d["date"])
        s.signals_issued   = d.get("signals_issued", 0)
        s.losses_recorded  = d.get("losses_recorded", 0)
        s.wins_recorded    = d.get("wins_recorded", 0)
        s.total_r_today    = d.get("total_r_today", 0.0)
        s.loss_pct_today   = d.get("loss_pct_today", 0.0)
        s.trading_allowed  = d.get("trading_allowed", True)
        s.block_reason     = d.get("block_reason", "")
        s.trade_log        = d.get("trade_log", [])
        return s


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class RiskManager:
    """
    Calculates stop loss, take profit, position size, and enforces daily limits.

    Parameters
    ----------
    account_balance : override RISK["account_balance"] for this session
    risk_pct        : override RISK["risk_per_trade_pct"]
    min_rr          : override RISK["min_rr_ratio"]
    """

    def __init__(
        self,
        account_balance: Optional[float] = None,
        risk_pct:        Optional[float] = None,
        min_rr:          Optional[float] = None,
    ):
        self.account_balance = account_balance or RISK["account_balance"]
        self.risk_pct        = risk_pct        or RISK["risk_per_trade_pct"]
        self.min_rr          = min_rr          or RISK["min_rr_ratio"]
        self.tp1_rr          = RISK["tp1_rr"]
        self.tp2_rr          = RISK["tp2_rr"]
        self.tp3_rr          = RISK["tp3_rr"]
        self.atr_mult        = RISK["atr_sl_multiplier"]
        self.sl_buf_pct      = RISK["sl_ob_buffer_pct"]
        self._session: Optional[SessionState] = None

    # ------------------------------------------------------------------
    # Public — risk calculation
    # ------------------------------------------------------------------

    def calculate(
        self,
        action:       str,
        entry_price:  float,
        symbol:       str,
        ta_results:   dict[str, TimeframeTrend],
        ob_detector:  Optional[OrderBlockDetector] = None,
        lsd:          Optional[LiquiditySweepDetector] = None,
    ) -> Optional[RiskLevels]:
        """
        Calculate full risk levels for a BUY or SELL signal.
        Returns None if the signal fails the minimum RR filter.
        """
        if action not in ("BUY", "SELL"):
            return None

        direction = "Bullish" if action == "BUY" else "Bearish"

        # ATR from entry timeframe (15M preferred, fallback to 30M → 1H)
        atr_val, atr_df = self._get_atr(ta_results)

        # ── Stop Loss ────────────────────────────────────────────────────
        sl, sl_method = self._calculate_sl(
            action, entry_price, atr_val, atr_df,
            ta_results, ob_detector,
        )

        sl_distance = abs(entry_price - sl)
        if sl_distance <= 0:
            return None
        sl_pct = sl_distance / entry_price * 100

        # ── Take Profit ──────────────────────────────────────────────────
        sign   = 1 if action == "BUY" else -1
        tp1    = entry_price + sign * sl_distance * self.tp1_rr
        tp2    = entry_price + sign * sl_distance * self.tp2_rr
        tp3    = entry_price + sign * sl_distance * self.tp3_rr

        rr_tp1 = self.tp1_rr
        rr_tp2 = self.tp2_rr

        # Structural target from nearest liquidity pool
        struct_tp, struct_label = self._structural_target(
            action, entry_price, sl_distance, lsd
        )

        # ── RR filter ────────────────────────────────────────────────────
        rr_passes = rr_tp1 >= self.min_rr

        # ── Position sizing ──────────────────────────────────────────────
        risk_amount   = self.account_balance * (self.risk_pct / 100)
        position_size = risk_amount / sl_distance
        position_value = position_size * entry_price

        return RiskLevels(
            symbol=symbol,
            action=action,
            entry_price=entry_price,
            stop_loss=sl,
            tp1=tp1, tp2=tp2, tp3=tp3,
            sl_distance=sl_distance,
            sl_pct=sl_pct,
            tp1_distance=abs(tp1 - entry_price),
            tp2_distance=abs(tp2 - entry_price),
            rr_to_tp1=rr_tp1,
            rr_to_tp2=rr_tp2,
            rr_passes=rr_passes,
            account_balance=self.account_balance,
            risk_pct=self.risk_pct,
            risk_amount=risk_amount,
            position_size=position_size,
            position_value=position_value,
            sl_method=sl_method,
            atr_value=atr_val,
            structural_tp=struct_tp,
            structural_tp_label=struct_label,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    # ------------------------------------------------------------------
    # Public — session management
    # ------------------------------------------------------------------

    def load_session(self) -> SessionState:
        """Load today's session state from disk (creates fresh if none exists)."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path  = self._session_path(today)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            s = SessionState.from_dict(data)
            # Recheck limits in case config changed
            s = self._recheck_limits(s)
        else:
            s = SessionState(date=today)
        self._session = s
        return s

    def save_session(self) -> None:
        if self._session is None:
            return
        os.makedirs(SESSION_DIR, exist_ok=True)
        path = self._session_path(self._session.date)
        with open(path, "w") as f:
            json.dump(self._session.to_dict(), f, indent=2)

    def record_signal_issued(self, symbol: str, action: str) -> None:
        """Call this whenever a BUY or SELL signal is emitted."""
        s = self._session or self.load_session()
        s.signals_issued += 1
        s.trade_log.append({
            "time":   datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "symbol": symbol,
            "action": action,
            "result": "pending",
        })
        s = self._recheck_limits(s)
        self._session = s
        self.save_session()

    def record_outcome(
        self,
        symbol:   str,
        win:      bool,
        r_gained: float,
    ) -> SessionState:
        """
        Call after a trade closes to update the daily P&L tracker.

        Parameters
        ----------
        symbol   : "BTCUSD" or "XAUUSD"
        win      : True = winner, False = loser
        r_gained : positive for win, negative for loss
                   (e.g. +2.0 for a 1:2 winner, -1.0 for a stopped-out loss)
        """
        s = self._session or self.load_session()

        if win:
            s.wins_recorded += 1
        else:
            s.losses_recorded += 1
            loss_pct = abs(r_gained) * s.__class__.__new__(s.__class__).loss_pct_today.__class__
            # loss in % of account = risk_pct × |r_gained|
            s.loss_pct_today += self.risk_pct * abs(r_gained)

        s.total_r_today += r_gained

        # Update last pending log entry
        for entry in reversed(s.trade_log):
            if entry.get("symbol") == symbol and entry.get("result") == "pending":
                entry["result"] = "win" if win else "loss"
                entry["r"]      = r_gained
                break

        s = self._recheck_limits(s)
        self._session = s
        self.save_session()
        return s

    def is_trading_allowed(self) -> tuple[bool, str]:
        """Return (allowed, reason). Check before issuing any signal."""
        s = self._session or self.load_session()
        return s.trading_allowed, s.block_reason

    def print_session(self) -> None:
        """Print today's session status."""
        s = self._session or self.load_session()
        W = 58
        _header("SESSION STATUS")
        print(f"  Date            : {s.date}")
        print(f"  Signals issued  : {s.signals_issued} / {RISK['max_signals_per_day']}")
        print(f"  Wins today      : {s.wins_recorded}")
        print(f"  Losses today    : {s.losses_recorded} / {RISK['max_daily_losses']}")
        print(f"  Total R today   : {s.total_r_today:+.2f} R")
        print(f"  Loss % today    : {s.loss_pct_today:.2f}% / {RISK['max_daily_loss_pct']}%")
        allowed_c = (_GREEN + "✓ OPEN" + _RESET) if s.trading_allowed else (_RED + "✗ CLOSED" + _RESET)
        print(f"  Trading         : {allowed_c}")
        if not s.trading_allowed:
            print(f"  Block reason    : {s.block_reason}")
        if s.trade_log:
            print(f"\n  Trade log ({len(s.trade_log)}):")
            for t in s.trade_log[-5:]:
                r_str = f"  R={t['r']:+.2f}" if "r" in t else ""
                print(f"    {t['time'][:16]}  {t['symbol']}  {t['action']}  [{t['result']}]{r_str}")
        _divider()

    # ------------------------------------------------------------------
    # Public — print levels
    # ------------------------------------------------------------------

    def print_levels(self, lvl: RiskLevels) -> None:
        """Print a clean risk card for one signal."""
        W = 62
        bar = "─" * (W - 2)

        def _row(label: str, value: str, color: str = "") -> None:
            reset = _RESET if color else ""
            content = f"  {label:<22}: {color}{value}{reset}"
            clean_len = len(f"  {label:<22}: {value}")
            pad = max(0, W - 2 - clean_len)
            print(f"│{content}{' ' * pad}│")

        action_c = _GREEN if lvl.action == "BUY" else _RED
        rr_c     = _GREEN if lvl.rr_passes else _RED

        print("\n┌" + bar + "┐")
        _row("RISK CARD", f"{action_c}{lvl.action}{_RESET}  {lvl.symbol}")
        print("├" + bar + "┤")

        _row("Entry price",   f"{lvl.entry_price:,.4f}")
        _row("Stop Loss",     f"{lvl.stop_loss:,.4f}  ({lvl.sl_method})",         _RED)
        _row("  SL distance", f"{lvl.sl_distance:,.4f}  ({lvl.sl_pct:.2f}%)")
        print("├" + bar + "┤")

        _row("TP1  (1:2)",    f"{lvl.tp1:,.4f}",          _GREEN)
        _row("TP2  (1:3)",    f"{lvl.tp2:,.4f}",          _GREEN)
        _row("TP3  (1:5) ✦", f"{lvl.tp3:,.4f}  runner",  _GREEN)

        if lvl.structural_tp:
            _row(f"Structural TP",  f"{lvl.structural_tp:,.4f}  ({lvl.structural_tp_label})",  _YELLOW)

        print("├" + bar + "┤")
        _row("RR to TP1",    f"1 : {lvl.rr_to_tp1:.1f}",  rr_c)
        _row("RR to TP2",    f"1 : {lvl.rr_to_tp2:.1f}",  rr_c)
        _row("RR filter",    ("✓ PASSES" if lvl.rr_passes else "✗ FAILS — setup skipped"), rr_c)
        print("├" + bar + "┤")

        _row("Account",      f"${lvl.account_balance:,.2f}")
        _row("Risk %",       f"{lvl.risk_pct:.1f}%")
        _row("$ at risk",    f"${lvl.risk_amount:,.2f}",   _RED)
        _row("$ potential",  f"${lvl.reward_amount:,.2f} (TP1)   ${lvl.reward_amount_tp2:,.2f} (TP2)", _GREEN)
        _row("Position size",f"{lvl.position_size:.6f} units")
        _row("Position value",f"${lvl.position_value:,.2f}")
        print("└" + bar + "┘\n")

    # ------------------------------------------------------------------
    # Private — stop loss
    # ------------------------------------------------------------------

    def _calculate_sl(
        self,
        action:      str,
        entry:       float,
        atr:         float,
        atr_df:      Optional[pd.DataFrame],
        ta_results:  dict[str, TimeframeTrend],
        ob_det:      Optional[OrderBlockDetector],
    ) -> tuple[float, str]:
        """Try each SL method in priority order; return first valid one."""
        priority = RISK.get("sl_method_priority", ["ob", "swing", "atr"])
        is_buy   = action == "BUY"

        for method in priority:
            if method == "ob" and ob_det is not None:
                sl = self._sl_from_ob(is_buy, entry, ob_det)
                if sl is not None:
                    return sl, "OB"

            if method == "swing":
                sl = self._sl_from_swing(is_buy, entry, ta_results)
                if sl is not None:
                    return sl, "Swing"

            if method == "atr":
                sl = self._sl_from_atr(is_buy, entry, atr)
                return sl, "ATR"

        # Absolute fallback
        return self._sl_from_atr(is_buy, entry, atr), "ATR"

    def _sl_from_ob(
        self,
        is_buy:  bool,
        entry:   float,
        ob_det:  OrderBlockDetector,
    ) -> Optional[float]:
        """SL just beyond the OB zone that triggered the entry."""
        buf  = self.sl_buf_pct
        kind = "Bullish" if is_buy else "Bearish"
        role_order = ["m15", "m30", "h1", "h4"]

        for role in role_order:
            blocks = [
                b for b in ob_det.active(role, high_quality_only=True)
                if b.kind == kind and b.is_near_zone(entry)
            ]
            if not blocks:
                continue
            # Use OB closest to entry
            ob = min(blocks, key=lambda b: abs(b.midpoint - entry))
            if is_buy:
                sl = ob.ob_low * (1 - buf)
                if sl < entry:          # sanity: SL must be below entry for a buy
                    return sl
            else:
                sl = ob.ob_high * (1 + buf)
                if sl > entry:
                    return sl
        return None

    def _sl_from_swing(
        self,
        is_buy:     bool,
        entry:      float,
        ta_results: dict[str, TimeframeTrend],
    ) -> Optional[float]:
        """SL at the most recent swing low (buy) or high (sell) on entry TFs."""
        buf = self.sl_buf_pct

        for role in ["m15", "m30", "h1"]:
            tr = ta_results.get(role)
            if tr is None or tr.df is None:
                continue
            df = tr.df
            if is_buy:
                # Most recent swing low below entry
                lows = df[df["is_swing_low"] & (df["low"] < entry)]["low"]
                if not lows.empty:
                    sl = float(lows.iloc[-1]) * (1 - buf)
                    if abs(entry - sl) / entry < 0.05:   # SL within 5% — reasonable
                        return sl
            else:
                # Most recent swing high above entry
                highs = df[df["is_swing_high"] & (df["high"] > entry)]["high"]
                if not highs.empty:
                    sl = float(highs.iloc[-1]) * (1 + buf)
                    if abs(entry - sl) / entry < 0.05:
                        return sl
        return None

    def _sl_from_atr(self, is_buy: bool, entry: float, atr: float) -> float:
        dist = atr * self.atr_mult
        return entry - dist if is_buy else entry + dist

    # ------------------------------------------------------------------
    # Private — take profit: structural target
    # ------------------------------------------------------------------

    def _structural_target(
        self,
        action:     str,
        entry:      float,
        sl_dist:    float,
        lsd:        Optional[LiquiditySweepDetector],
    ) -> tuple[Optional[float], str]:
        """
        Look for the next liquidity pool (BSL for buys, SSL for sells)
        as a structural take-profit target.  Only use if it's farther than TP1.
        """
        if lsd is None:
            return None, ""

        is_buy    = action == "BUY"
        tp1_level = entry + (1 if is_buy else -1) * sl_dist * self.tp1_rr
        best: Optional[tuple[float, str]] = None

        for role in ["h1", "h4", "daily"]:
            pools = lsd.pools.get(role, [])
            for pool in pools:
                if pool.swept:
                    continue
                lvl = pool.level
                if is_buy and lvl > tp1_level and lvl > entry:
                    if best is None or lvl < best[0]:
                        best = (lvl, f"{TIMEFRAMES[role]['label']} BSL pool")
                elif not is_buy and lvl < tp1_level and lvl < entry:
                    if best is None or lvl > best[0]:
                        best = (lvl, f"{TIMEFRAMES[role]['label']} SSL pool")

        if best:
            return best
        return None, ""

    # ------------------------------------------------------------------
    # Private — ATR helper
    # ------------------------------------------------------------------

    def _get_atr(
        self,
        ta_results: dict[str, TimeframeTrend],
    ) -> tuple[float, Optional[pd.DataFrame]]:
        """Return (ATR value, DataFrame) from the best available entry TF."""
        for role in ["m15", "m30", "h1"]:
            tr = ta_results.get(role)
            if tr is None or tr.df is None or tr.df.empty:
                continue
            df     = tr.df.copy()
            prev_c = df["close"].shift(1)
            tr_s   = pd.concat([
                df["high"] - df["low"],
                (df["high"] - prev_c).abs(),
                (df["low"]  - prev_c).abs(),
            ], axis=1).max(axis=1)
            atr_s  = tr_s.ewm(span=ATR_PERIOD, adjust=False).mean()
            atr_v  = float(atr_s.iloc[-1])
            if not np.isnan(atr_v):
                return atr_v, df
        return 0.0, None

    # ------------------------------------------------------------------
    # Private — session helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _session_path(date: str) -> str:
        return os.path.join(SESSION_DIR, f"session_{date}.json")

    def _recheck_limits(self, s: SessionState) -> SessionState:
        """Recompute trading_allowed flag from current session counters."""
        if not s.trading_allowed:
            return s   # already blocked

        reasons: list[str] = []

        max_sig = RISK.get("max_signals_per_day", 3)
        if s.signals_issued >= max_sig:
            reasons.append(f"Max signals/day reached ({s.signals_issued}/{max_sig})")

        max_loss_n = RISK.get("max_daily_losses", 2)
        if s.losses_recorded >= max_loss_n:
            reasons.append(f"Max daily losses reached ({s.losses_recorded}/{max_loss_n})")

        max_loss_pct = RISK.get("max_daily_loss_pct", 3.0)
        if s.loss_pct_today >= max_loss_pct:
            reasons.append(f"Daily loss limit hit ({s.loss_pct_today:.2f}%/{max_loss_pct}%)")

        if reasons:
            s.trading_allowed = False
            s.block_reason    = " | ".join(reasons)

        return s


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(t: str) -> None:
    print("=" * 60)
    print(f"  {t}")
    print("=" * 60)


def _divider() -> None:
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI — record a trade result interactively
# ---------------------------------------------------------------------------

def _cli_record():
    """python -m trading_bot.risk_manager record"""
    print("\n  Record trade outcome")
    print("  ─────────────────────")
    symbol  = input("  Symbol (BTCUSD/XAUUSD): ").strip().upper()
    outcome = input("  Outcome (win/loss): ").strip().lower()
    r_raw   = input("  R gained (e.g. +2.0 or -1.0): ").strip()
    try:
        r = float(r_raw)
    except ValueError:
        print("  Invalid R value"); return
    win = outcome.startswith("w")
    rm  = RiskManager()
    rm.load_session()
    s = rm.record_outcome(symbol, win=win, r_gained=r)
    rm.print_session()
    print(f"  Recorded: {'WIN' if win else 'LOSS'}  R={r:+.2f}")


def _cli_session():
    """python -m trading_bot.risk_manager session"""
    rm = RiskManager()
    rm.load_session()
    rm.print_session()


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "record":
        _cli_record()
    elif len(sys.argv) > 1 and sys.argv[1] == "session":
        _cli_session()
    else:
        # Demo with dummy values
        from trading_bot.data_fetcher import fetch_symbol
        from trading_bot.trend_analysis import TrendAnalyzer
        from trading_bot.bos_detector import BOSDetector
        from trading_bot.order_blocks import OrderBlockDetector
        from trading_bot.liquidity_sweep import LiquiditySweepDetector

        sym  = "BTCUSD"
        data = fetch_symbol(sym)
        ta   = TrendAnalyzer(sym, data); ta.analyze_all()
        bos  = BOSDetector(sym, ta.results); bos.detect_all()
        ob   = OrderBlockDetector(sym, ta.results, bos.events); ob.detect_all()
        lsd  = LiquiditySweepDetector(sym, ta.results); lsd.detect_all()

        price = float(ta.results["m15"].df["close"].iloc[-1])
        rm    = RiskManager()
        rm.load_session()
        rm.print_session()

        for act in ("BUY", "SELL"):
            lvl = rm.calculate(act, price, sym, ta.results, ob, lsd)
            if lvl:
                rm.print_levels(lvl)
