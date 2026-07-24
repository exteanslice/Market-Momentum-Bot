"""
trading_bot/main.py
====================
6-level multi-timeframe trading bot — analysis and signals only.
No live trading.

Cascade hierarchy
-----------------
  Weekly  ┐  MACRO tier        → establishes dominant bias
  Daily   ┘
  4H      ┐  INTERMEDIATE tier → trend direction + BOS momentum
  1H      ┘
  30M     ┐  ENTRY tier        → pre-entry filter + trigger
  15M     ┘

Entry confirmation — ALL 7 conditions checked
----------------------------------------------
  BUY  requires:
    1. Macro (Weekly + Daily)      → Bullish bias
    2. Intermediate (4H + 1H)     → Bullish trend + BOS
    3. Discount zone               → price below 50 % of 4H swing range
    4. Bullish liquidity sweep     → recent SSL sweep on 15M / 30M
    5. High-quality Bullish OB     → unmitigated HQ block near price
    6. Bullish FVG near price      → unfilled gap on entry TF
    7. Entry BOS confirmed         → 30M or 15M Bullish BOS

  SELL requires the mirror image (Premium zone, BSL sweep, Bearish OB/FVG).

  Confidence:
    HIGH   = 7 / 7 conditions met
    MEDIUM = 5–6 / 7 (must include conditions 1, 2, 5, 7)
    LOW    = < 5   → WAIT

Modules
-------
  trend_analysis   — EMA alignment, swing HH/HL/LH/LL per timeframe
  bos_detector     — Break of Structure, tier cascade
  choch_detector   — Change of Character, cross-TF conflict alerts
  order_blocks     — High-quality OB zones (quality scored 0–5)
  liquidity_sweep  — BSL / SSL sweep detection
  fvg_detector     — Fair Value Gap (imbalance) detection
  alerts           — Telegram notifications
  backtester       — Walk-forward historical performance

Run
---
    python -m trading_bot.main                 # live analysis only
    python -m trading_bot.main --backtest      # include backtest
    python -m trading_bot.main --no-alerts     # suppress Telegram
    python -m trading_bot.main --symbol BTCUSD # one symbol only
"""

from __future__ import annotations

import os
import sys
import argparse
import pandas as pd
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

from trading_bot.config import (
    SYMBOLS, TIMEFRAME_ORDER, TIMEFRAMES, TIERS, SIGNAL_THRESHOLDS, RISK,
)
from trading_bot.data_fetcher import fetch_symbol
from trading_bot.trend_analysis import TrendAnalyzer
from trading_bot.bos_detector import BOSDetector
from trading_bot.choch_detector import ChoCHDetector, ChoCHAlert
from trading_bot.order_blocks import OrderBlockDetector, OrderBlock, zone_position, market_range
from trading_bot.liquidity_sweep import LiquiditySweepDetector, SweepEvent
from trading_bot.fvg_detector import FVGDetector, FVG
from trading_bot.risk_manager import RiskManager, RiskLevels
from trading_bot import alerts as tg

SIGNALS_DIR = "signals"


# ---------------------------------------------------------------------------
# Entry Confirmation Checklist
# ---------------------------------------------------------------------------

@dataclass
class EntryChecklist:
    """7-condition entry gate result."""
    macro_aligned:       bool = False   # 1. Macro bias agrees
    intermediate_aligned: bool = False  # 2. Intermediate trend + BOS agrees
    correct_zone:        bool = False   # 3. Price in correct Premium/Discount zone
    liquidity_swept:     bool = False   # 4. Recent liquidity sweep in right direction
    hq_ob_present:       bool = False   # 5. High-quality OB near price
    fvg_present:         bool = False   # 6. Unfilled FVG near price
    entry_bos:           bool = False   # 7. Entry TF BOS confirmed

    # Detail strings shown in the signal box
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum([
            self.macro_aligned, self.intermediate_aligned, self.correct_zone,
            self.liquidity_swept, self.hq_ob_present, self.fvg_present, self.entry_bos,
        ])

    @property
    def core_met(self) -> bool:
        """Conditions 1, 2, 5, 7 are non-negotiable for MEDIUM+."""
        return (self.macro_aligned and self.intermediate_aligned
                and self.hq_ob_present and self.entry_bos)

    @property
    def confidence(self) -> str:
        if self.total == 7:
            return "HIGH"
        if self.total >= 5 and self.core_met:
            return "MEDIUM"
        return "LOW"

    @property
    def action_allowed(self) -> bool:
        return self.confidence in ("HIGH", "MEDIUM")

    def rows(self) -> list[tuple[str, bool, str]]:
        return [
            ("1. Macro aligned",          self.macro_aligned,        self.notes.get("macro",    "")),
            ("2. Intermediate aligned",    self.intermediate_aligned, self.notes.get("inter",    "")),
            ("3. Correct zone",            self.correct_zone,         self.notes.get("zone",     "")),
            ("4. Liquidity swept",         self.liquidity_swept,      self.notes.get("sweep",    "")),
            ("5. HQ Order Block",          self.hq_ob_present,        self.notes.get("ob",       "")),
            ("6. Fair Value Gap",          self.fvg_present,          self.notes.get("fvg",      "")),
            ("7. Entry BOS confirmed",     self.entry_bos,            self.notes.get("entry",    "")),
        ]


# ---------------------------------------------------------------------------
# Signal dataclass
# ---------------------------------------------------------------------------

@dataclass
class TradingSignal:
    symbol:            str
    action:            str        # "BUY" | "SELL" | "WAIT"
    confidence:        str        # "HIGH" | "MEDIUM" | "LOW"
    checklist:         EntryChecklist = field(default_factory=EntryChecklist)
    direction:         str = "—"  # "Bullish" | "Bearish" | "—"
    macro_bias:        str = "—"
    intermediate_bias: str = "—"
    entry_bias:        str = "—"
    cascade_direction: str = "—"
    overall_bias:      str = "—"
    zone_label:        str = "—"   # "Premium" | "Discount" | "Equilibrium" …
    zone_pct:          float = 50.0
    last_close:        float = 0.0
    hq_obs:            list[OrderBlock]  = field(default_factory=list)
    fvgs:              list[FVG]         = field(default_factory=list)
    sweeps:            list[SweepEvent]  = field(default_factory=list)
    choch_alerts:      list[ChoCHAlert]  = field(default_factory=list)
    reasons:           list[str]         = field(default_factory=list)
    tf_directions:     dict[str, str]    = field(default_factory=dict)
    tf_bos:            dict[str, str]    = field(default_factory=dict)
    risk:              Optional[RiskLevels] = None   # None for WAIT signals
    timestamp:         str = ""

    @property
    def _action_col(self) -> str:
        c = {"BUY": "\033[92m", "SELL": "\033[91m", "WAIT": "\033[93m"}
        return c.get(self.action, "") + self.action + "\033[0m"

    @property
    def _conf_col(self) -> str:
        c = {"HIGH": "\033[92m", "MEDIUM": "\033[93m", "LOW": "\033[91m"}
        return c.get(self.confidence, "") + self.confidence + "\033[0m"

    def to_dict(self) -> dict:
        cl = self.checklist
        d: dict = {
            "timestamp":         self.timestamp,
            "symbol":            self.symbol,
            "action":            self.action,
            "confidence":        self.confidence,
            "conditions_met":    cl.total,
            "zone":              self.zone_label,
            "zone_pct":          round(self.zone_pct, 1),
            "macro_bias":        self.macro_bias,
            "intermediate_bias": self.intermediate_bias,
            "entry_bias":        self.entry_bias,
            "cascade":           self.cascade_direction,
            "last_close":        round(self.last_close, 4),
            "hq_obs":            len(self.hq_obs),
            "fvgs":              len(self.fvgs),
            "sweeps":            len(self.sweeps),
            "choch_alerts":      len(self.choch_alerts),
            "c1_macro":          int(cl.macro_aligned),
            "c2_inter":          int(cl.intermediate_aligned),
            "c3_zone":           int(cl.correct_zone),
            "c4_sweep":          int(cl.liquidity_swept),
            "c5_ob":             int(cl.hq_ob_present),
            "c6_fvg":            int(cl.fvg_present),
            "c7_entry_bos":      int(cl.entry_bos),
        }
        for role in TIMEFRAME_ORDER:
            lbl = TIMEFRAMES[role]["label"]
            d[f"trend_{lbl}"] = self.tf_directions.get(role, "—")
            d[f"bos_{lbl}"]   = self.tf_bos.get(role, "—")
        # Risk levels (when available)
        if self.risk:
            r = self.risk
            d.update({
                "sl":            round(r.stop_loss, 4),
                "tp1":           round(r.tp1, 4),
                "tp2":           round(r.tp2, 4),
                "tp3":           round(r.tp3, 4),
                "sl_distance":   round(r.sl_distance, 4),
                "sl_pct":        round(r.sl_pct, 3),
                "rr_to_tp1":     round(r.rr_to_tp1, 2),
                "rr_to_tp2":     round(r.rr_to_tp2, 2),
                "rr_passes":     int(r.rr_passes),
                "risk_amount":   round(r.risk_amount, 2),
                "position_size": round(r.position_size, 6),
                "sl_method":     r.sl_method,
            })
        return d


# ---------------------------------------------------------------------------
# Signal engine — 7-condition gate
# ---------------------------------------------------------------------------

def build_signal(
    symbol:  str,
    ta:      TrendAnalyzer,
    bos:     BOSDetector,
    choch:   ChoCHDetector,
    ob:      OrderBlockDetector,
    lsd:     LiquiditySweepDetector,
    fvg:     FVGDetector,
) -> TradingSignal:
    """
    Evaluate all 7 entry conditions and produce a TradingSignal.
    """
    last_close = _last_close(ta)

    macro_bias = ta.tier_bias("macro")
    int_bias   = ta.tier_bias("intermediate")
    overall    = ta.overall_bias()

    tier_bos  = bos.tier_bos
    int_bos   = (tier_bos.get("intermediate").direction
                 if tier_bos.get("intermediate") else "Neutral")
    entry_bos = (tier_bos.get("entry").direction
                 if tier_bos.get("entry") else "Neutral")

    cascade_dir = bos.cascade.direction if bos.cascade else "Neutral"
    choch_alerts = choch.alerts

    tf_directions = {role: r.direction for role, r in ta.results.items()}
    tf_bos_map    = {role: (bos.last_direction(role) or "—") for role in TIMEFRAME_ORDER}

    # Current market zone (4H reference)
    tr_h4 = ta.results.get("h4")
    if tr_h4 and tr_h4.df is not None:
        rh, rl = market_range(tr_h4.df, lookback=50)
        zone_lbl = zone_position(last_close, rh, rl) if rh > rl else "Equilibrium"
        zone_pct = ((last_close - rl) / (rh - rl) * 100) if rh > rl else 50.0
    else:
        zone_lbl, zone_pct = "Equilibrium", 50.0

    # Evaluate for each direction; pick whichever scores higher
    best_cl: Optional[EntryChecklist] = None
    best_dir = "—"

    for target in ("Bullish", "Bearish"):
        cl    = EntryChecklist()
        notes = cl.notes

        # ── Condition 1: Macro aligned ──────────────────────────────────
        cl.macro_aligned = (macro_bias == target)
        notes["macro"] = f"bias={macro_bias}"

        # ── Condition 2: Intermediate trend + BOS ───────────────────────
        cl.intermediate_aligned = (int_bias == target) and (int_bos == target)
        notes["inter"] = f"trend={int_bias}  BOS={int_bos}"

        # ── Condition 3: Correct zone ────────────────────────────────────
        if target == "Bullish":
            cl.correct_zone = zone_lbl in ("Discount", "Extreme Discount")
        else:
            cl.correct_zone = zone_lbl in ("Premium", "Extreme Premium")
        notes["zone"] = f"{zone_lbl}  ({zone_pct:.1f}% of range)"

        # ── Condition 4: Liquidity sweep ─────────────────────────────────
        if target == "Bullish":
            sweep_evt = (lsd.recent_sweep("m15", "Bullish Sweep")
                         or lsd.recent_sweep("m30", "Bullish Sweep"))
        else:
            sweep_evt = (lsd.recent_sweep("m15", "Bearish Sweep")
                         or lsd.recent_sweep("m30", "Bearish Sweep"))
        cl.liquidity_swept = sweep_evt is not None
        notes["sweep"] = (
            f"{sweep_evt.direction} @ {sweep_evt.timestamp.strftime('%m-%d %H:%M')} "
            f"swept {sweep_evt.swept_level:.2f}  {sweep_evt.bars_ago}bars ago"
            if sweep_evt else "no recent sweep on 15M/30M"
        )

        # ── Condition 5: High-quality OB near price ──────────────────────
        if target == "Bullish":
            nearby_obs = ob.hq_bullish(last_close)
        else:
            nearby_obs = ob.hq_bearish(last_close)
        cl.hq_ob_present = len(nearby_obs) > 0
        if nearby_obs:
            best_ob = max(nearby_obs, key=lambda b: b.quality_score)
            notes["ob"] = (
                f"{best_ob.label} {best_ob.kind} OB {best_ob.zone_str}  "
                f"{best_ob.quality_stars}  {best_ob.zone_label}"
            )
        else:
            notes["ob"] = "no HQ OB within 0.5% of price"

        # ── Condition 6: Fair Value Gap near price ───────────────────────
        fvg_kind = "Bullish" if target == "Bullish" else "Bearish"
        nearby_fvgs = [g for g in fvg.at_price(last_close, kind=fvg_kind)
                       if not g.filled]
        # Also check 1H for FVGs
        h1_fvg = fvg.nearest("h1", last_close, kind=fvg_kind)
        if h1_fvg and not h1_fvg.filled and h1_fvg.price_near_zone(last_close):
            if h1_fvg not in nearby_fvgs:
                nearby_fvgs.append(h1_fvg)
        cl.fvg_present = len(nearby_fvgs) > 0
        if nearby_fvgs:
            g = nearby_fvgs[0]
            notes["fvg"] = (
                f"{g.label} {g.kind} FVG {g.zone_str}  "
                f"{g.quality}  {g.bars_ago}bars ago"
            )
        else:
            notes["fvg"] = f"no unfilled {fvg_kind} FVG near price"

        # ── Condition 7: Entry BOS confirmed ─────────────────────────────
        cl.entry_bos = (entry_bos == target)
        ltf_15 = bos.last_direction("m15") or "—"
        ltf_30 = bos.last_direction("m30") or "—"
        notes["entry"] = f"15M BOS={ltf_15}  30M BOS={ltf_30}"

        # ── Pick better direction ─────────────────────────────────────────
        if best_cl is None or cl.total > best_cl.total:
            best_cl  = cl
            best_dir = target

    # Resolve final action
    cl = best_cl or EntryChecklist()
    if cl.action_allowed:
        action    = "BUY"  if best_dir == "Bullish" else "SELL"
        conf      = cl.confidence
    else:
        action    = "WAIT"
        conf      = "LOW"

    # Build reasons list from checklist
    reasons = []
    for name, passed, detail in cl.rows():
        tick = "✓" if passed else "✗"
        reasons.append(f"{tick} {name}: {detail}")

    # Active ChoCH conflict
    choch_conflict = any(
        a.severity == "HIGH" and (
            (best_dir == "Bullish" and "Bearish" in a.ltf_choch.direction) or
            (best_dir == "Bearish" and "Bullish" in a.ltf_choch.direction)
        )
        for a in choch_alerts
    )
    if choch_conflict and conf == "HIGH":
        conf = "MEDIUM"
        reasons.append("⚠  Confidence downgraded to MEDIUM — active HIGH ChoCH conflict")

    # Collect display items
    recent_sweeps = [
        s for role in ["m15", "m30"]
        for s in (lsd.sweeps.get(role, [])[-3:])
        if s.is_recent
    ]
    nearby_fvgs_all = fvg.at_price(last_close)
    hq_obs_all      = ob.entry_zones(last_close, high_quality_only=True)

    return TradingSignal(
        symbol=symbol,
        action=action,
        confidence=conf,
        checklist=cl,
        direction=best_dir,
        macro_bias=macro_bias,
        intermediate_bias=int_bias,
        entry_bias=entry_bos,
        cascade_direction=cascade_dir,
        overall_bias=overall,
        zone_label=zone_lbl,
        zone_pct=zone_pct,
        last_close=last_close,
        hq_obs=hq_obs_all,
        fvgs=nearby_fvgs_all,
        sweeps=recent_sweeps,
        choch_alerts=choch_alerts,
        reasons=reasons,
        tf_directions=tf_directions,
        tf_bos=tf_bos_map,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def _last_close(ta: TrendAnalyzer) -> float:
    for role in ["m15", "m30", "h1", "h4"]:
        r = ta.results.get(role)
        if r and r.df is not None and not r.df.empty:
            return float(r.df["close"].iloc[-1])
    return 0.0


# ---------------------------------------------------------------------------
# Per-symbol pipeline
# ---------------------------------------------------------------------------

def run_symbol(
    symbol:      str,
    rm:          RiskManager,
    send_alerts: bool = True,
) -> TradingSignal:
    _banner(f"  {symbol}  —  {SYMBOLS[symbol]['description']}")

    # ── Session gate ──────────────────────────────────────────────────────
    allowed, block_reason = rm.is_trading_allowed()
    if not allowed:
        print(f"\n  🚫  TRADING BLOCKED for today: {block_reason}")
        print(f"      No new signals will be issued for {symbol}.")

    # 1. Fetch
    print(f"\n[1/7] Fetching 6 timeframes ...")
    print()
    data = fetch_symbol(symbol, verbose=True)

    # 2. Trend analysis
    print(f"\n[2/7] Trend analysis ...")
    ta = TrendAnalyzer(symbol, data)
    ta.analyze_all()
    ta.print_summary()

    # 3. BOS detection
    print(f"\n[3/7] Break of Structure ...")
    bos_det = BOSDetector(symbol, ta.results)
    bos_det.detect_all()
    bos_det.print_summary()

    # 4. ChoCH detection
    print(f"\n[4/7] Change of Character ...")
    choch = ChoCHDetector(symbol, ta.results)
    choch.detect_all()
    choch.print_summary()

    # 5. Liquidity Sweep detection
    print(f"\n[5/7] Liquidity Sweeps ...")
    lsd = LiquiditySweepDetector(symbol, ta.results)
    lsd.detect_all()
    lsd.print_summary()

    # 6. Fair Value Gaps
    print(f"\n[6/7] Fair Value Gaps ...")
    fvg = FVGDetector(symbol, ta.results)
    fvg.detect_all()
    last_close = _last_close(ta)
    fvg.print_summary(current_price=last_close if last_close else None)

    # 7. Order Blocks (high-quality)
    print(f"\n[7/7] High-Quality Order Blocks ...")
    ob = OrderBlockDetector(symbol, ta.results, bos_det.events)
    ob.detect_all()
    ob.print_summary(current_price=last_close if last_close else None)

    # ── Build signal ──────────────────────────────────────────────────────
    sig = build_signal(symbol, ta, bos_det, choch, ob, lsd, fvg)

    # ── Risk management ───────────────────────────────────────────────────
    if sig.action in ("BUY", "SELL") and allowed:
        risk_lvl = rm.calculate(
            action=sig.action,
            entry_price=sig.last_close,
            symbol=symbol,
            ta_results=ta.results,
            ob_detector=ob,
            lsd=lsd,
        )
        # Downgrade signal if it fails the RR filter
        if risk_lvl is not None and not risk_lvl.rr_passes:
            sig.action     = "WAIT"
            sig.confidence = "LOW"
            sig.reasons.append(
                f"✗ RR filter: setup yields 1:{risk_lvl.rr_to_tp1:.1f} "
                f"(minimum required: 1:{rm.min_rr:.1f}) — signal skipped"
            )
            risk_lvl = None
        sig.risk = risk_lvl

        if sig.action in ("BUY", "SELL"):
            rm.record_signal_issued(symbol, sig.action)

    elif sig.action in ("BUY", "SELL") and not allowed:
        # Session blocked — override to WAIT but still show the analysis
        sig.action     = "WAIT"
        sig.confidence = "LOW"
        sig.reasons.append(f"✗ Session blocked: {block_reason}")

    _print_signal(sig)

    # ── Telegram alerts ───────────────────────────────────────────────────
    if send_alerts:
        if sig.action in ("BUY", "SELL"):
            tg.send_signal_alert(sig)
        for alert in sig.choch_alerts:
            if alert.severity == "HIGH":
                tg.send_choch_alert(symbol, alert)
        for zone in sig.hq_obs:
            if zone.in_discount or zone.in_premium:
                tg.send_order_block_alert(symbol, zone.role, zone)

    return sig


# ---------------------------------------------------------------------------
# Signal print
# ---------------------------------------------------------------------------

def _print_signal(sig: TradingSignal) -> None:
    W = 70

    def _row(content: str) -> None:
        import re
        clean = re.sub(r'\033\[[0-9;]*m', '', content)
        pad   = max(0, W - 2 - len(clean))
        print(f"│{content}{' ' * pad}│")

    bar = "─" * (W - 2)
    print("\n┌" + bar + "┐")
    _row(f"  FINAL SIGNAL  [{sig.symbol}]  →  {sig._action_col}")
    _row(f"  Confidence: {sig._conf_col}   ({sig.checklist.total}/7 conditions)")
    _row(f"  Close: {sig.last_close:.4f}   Bias: {sig.overall_bias}   Zone: {sig.zone_label} ({sig.zone_pct:.1f}%)")
    print("├" + bar + "┤")

    # 7-condition checklist
    _row("  ENTRY CHECKLIST:")
    for name, passed, detail in sig.checklist.rows():
        icon   = "✓" if passed else "✗"
        col    = "\033[92m" if passed else "\033[91m"
        reset  = "\033[0m"
        detail_short = detail[:40] + "…" if len(detail) > 40 else detail
        _row(f"  {col}{icon}{reset} {name:<26} {detail_short}")

    print("├" + bar + "┤")

    # ChoCH alerts
    if sig.choch_alerts:
        _row(f"  ⚠  ChoCH Alerts ({len(sig.choch_alerts)}):")
        for a in sig.choch_alerts[:2]:
            _row(f"     [{a.severity}] {a.htf_label} {a.htf_trend} ← {a.ltf_label} {a.ltf_choch.direction}")
        print("├" + bar + "┤")

    # HQ Order Blocks near price
    if sig.hq_obs:
        _row(f"  🏛  HQ Order Blocks near price ({len(sig.hq_obs)}):")
        for b in sig.hq_obs[:3]:
            star = " ★" if (b.in_discount or b.in_premium) else ""
            _row(f"     {b.label} {b.kind} OB {b.zone_str}  {b.quality_stars}{star}")
        print("├" + bar + "┤")

    # FVGs near price
    if sig.fvgs:
        _row(f"  📊 FVGs near price ({len(sig.fvgs)}):")
        for g in sig.fvgs[:3]:
            _row(f"     {g.label} {g.kind} FVG {g.zone_str}  {g.quality}")
        print("├" + bar + "┤")

    # Recent sweeps
    if sig.sweeps:
        _row(f"  💧 Recent Liquidity Sweeps:")
        for s in sig.sweeps[:3]:
            _row(f"     {s.label} {s.direction} — swept {s.swept_level:.2f}  {s.bars_ago}bars ago")
        print("├" + bar + "┤")

    # Per-TF table
    _row(f"  {'TF':<7} {'Tier':<14} {'Trend':<14} {'BOS'}")
    _row(f"  {'─'*6} {'─'*13} {'─'*13} {'─'*10}")
    for role in TIMEFRAME_ORDER:
        lbl  = TIMEFRAMES[role]["label"]
        tier = TIMEFRAMES[role]["tier"]
        d    = sig.tf_directions.get(role, "—")
        b    = sig.tf_bos.get(role, "—")
        _row(f"  {lbl:<7} {tier:<14} {d:<14} {b}")

    print("└" + bar + "┘\n")

    # ── Risk card (printed separately, only when levels were calculated) ──
    if sig.risk:
        _print_risk_card(sig.risk)


# ---------------------------------------------------------------------------
# Risk card printer
# ---------------------------------------------------------------------------

def _print_risk_card(r: RiskLevels) -> None:
    W   = 70
    bar = "─" * (W - 2)
    G, R, Y, B, RST = "\033[92m", "\033[91m", "\033[93m", "\033[1m", "\033[0m"

    import re
    def _row(label: str, value: str) -> None:
        clean = re.sub(r'\033\[[0-9;]*m', '', f"  {label:<22}: {value}")
        pad   = max(0, W - 2 - len(clean))
        print(f"│  {label:<22}: {value}{' ' * pad}│")

    ac = G if r.action == "BUY" else R
    rr_c = G if r.rr_passes else R

    print("┌" + bar + "┐")
    _row(f"{B}RISK CARD{RST}", f"{ac}{B}{r.action}{RST}  {r.symbol}  (method: {r.sl_method})")
    print("├" + bar + "┤")
    _row("Entry",           f"{r.entry_price:>14,.4f}")
    _row(f"{R}Stop Loss{RST}",
         f"{R}{r.stop_loss:>14,.4f}{RST}   dist={r.sl_distance:,.4f} ({r.sl_pct:.2f}%)")
    print("├" + bar + "┤")
    _row(f"{G}TP 1  (1:{r.tp1_rr:.0f}){RST}",
         f"{G}{r.tp1:>14,.4f}{RST}   +${r.reward_amount:,.2f}")
    _row(f"{G}TP 2  (1:{r.tp2_rr:.0f}){RST}",
         f"{G}{r.tp2:>14,.4f}{RST}   +${r.reward_amount_tp2:,.2f}")
    _row(f"{G}TP 3  (1:{r.tp3_rr:.0f}) ✦{RST}",
         f"{G}{r.tp3:>14,.4f}{RST}   runner")
    if r.structural_tp:
        _row(f"{Y}Structural TP{RST}",
             f"{Y}{r.structural_tp:>14,.4f}{RST}   {r.structural_tp_label}")
    print("├" + bar + "┤")
    rr_tag = f"{rr_c}✓ PASSES{RST}" if r.rr_passes else f"{rr_c}✗ FAILS  —  min 1:{r.rr_to_tp1:.1f} needed{RST}"
    _row("RR to TP1",    f"{rr_c}1 : {r.rr_to_tp1:.1f}{RST}    {rr_tag}")
    _row("RR to TP2",    f"{rr_c}1 : {r.rr_to_tp2:.1f}{RST}")
    print("├" + bar + "┤")
    _row("Account",       f"${r.account_balance:>12,.2f}")
    _row(f"{R}$ at risk  ({r.risk_pct:.1f}%){RST}",
         f"{R}${r.risk_amount:>12,.2f}{RST}")
    _row(f"{G}$ reward  TP1{RST}",
         f"{G}${r.reward_amount:>12,.2f}{RST}")
    _row("Position size", f"{r.position_size:>14.6f} units")
    _row("Position value",f"${r.position_value:>12,.2f}")
    print("└" + bar + "┘\n")


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------

def print_final_summary(signals: list[TradingSignal]) -> None:
    W = 110
    print("\n" + "=" * W)
    print("  FINAL SIGNAL SUMMARY — ALL SYMBOLS")
    print("=" * W)
    h = (f"  {'Symbol':<10} {'Action':<6} {'Conf':<7} {'Conds':>5} "
         f"{'Zone':<18} {'SL':>10} {'TP1':>10} {'TP2':>10} "
         f"{'RR':>6} {'Risk$':>8} {'Size':>10}")
    print(h)
    print("  " + "─" * (W - 2))
    for s in signals:
        if s.risk:
            r = s.risk
            sl_str   = f"{r.stop_loss:,.2f}"
            tp1_str  = f"{r.tp1:,.2f}"
            tp2_str  = f"{r.tp2:,.2f}"
            rr_str   = f"1:{r.rr_to_tp1:.1f}"
            risk_str = f"${r.risk_amount:,.0f}"
            size_str = f"{r.position_size:.5f}"
        else:
            sl_str = tp1_str = tp2_str = rr_str = risk_str = size_str = "—"
        print(
            f"  {s.symbol:<10} {s.action:<6} {s.confidence:<7} "
            f"{s.checklist.total:>4}/7  "
            f"{s.zone_label:<18} {sl_str:>10} {tp1_str:>10} {tp2_str:>10} "
            f"{rr_str:>6} {risk_str:>8} {size_str:>10}"
        )
    print("=" * W)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_signals(signals: list[TradingSignal]) -> None:
    os.makedirs(SIGNALS_DIR, exist_ok=True)
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(SIGNALS_DIR, f"signals_{date}.csv")
    new_file = not os.path.exists(path)
    df = pd.DataFrame([s.to_dict() for s in signals])
    df.to_csv(path, mode="a", index=False, header=new_file)
    print(f"\n  [Signals saved → {path}]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    W = 70
    print("\n" + "█" * W)
    print(title)
    print("█" * W)


def _col(text: str) -> str:
    codes = {"Bullish": "\033[92m", "Bearish": "\033[91m", "Neutral": "\033[93m", "Mixed": "\033[93m"}
    return codes.get(text, "") + text + "\033[0m"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-timeframe trading bot")
    p.add_argument("--backtest",  action="store_true", help="Run backtester after live analysis")
    p.add_argument("--no-alerts", action="store_true", help="Suppress Telegram notifications")
    p.add_argument("--symbol",    default=None,        help="Run for one symbol only (e.g. BTCUSD)")
    return p.parse_args()


def main() -> list[TradingSignal]:
    args        = _parse_args()
    send_alerts = not args.no_alerts
    symbols     = [args.symbol] if args.symbol and args.symbol in SYMBOLS else list(SYMBOLS.keys())

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    W   = 70
    print("█" * W)
    print("  MULTI-TIMEFRAME TRADING BOT  (6-level cascade)")
    print(f"  Symbols  : {', '.join(symbols)}")
    cascade = " → ".join(
        f"{TIMEFRAMES[r]['label']}({TIMEFRAMES[r]['tier'][:1].upper()})"
        for r in TIMEFRAME_ORDER
    )
    print(f"  Cascade  : {cascade}")
    print(f"  Modules  : Trend · BOS · ChoCH · Sweep · FVG · HQ-OB · Alerts")
    print(f"  Entry    : 7-condition gate (all conditions scored)")
    print(f"  Run at   : {now}")
    print("█" * W)

    if send_alerts and tg.credentials_configured():
        tg.send_startup_message(symbols)
    elif send_alerts:
        tg.print_setup_instructions()

    signals: list[TradingSignal] = []
    errors:  list[dict]          = []

    for symbol in symbols:
        try:
            signals.append(run_symbol(symbol, send_alerts=send_alerts))
        except Exception as exc:
            import traceback
            print(f"\n[ERROR] {symbol}: {exc}", file=sys.stderr)
            traceback.print_exc()
            errors.append({"symbol": symbol, "error": str(exc)})

    print_final_summary(signals)

    if errors:
        print("\n  ERRORS:")
        for e in errors:
            print(f"    {e['symbol']}: {e['error']}")

    if signals:
        save_signals(signals)

    # Optional backtest
    if args.backtest:
        from trading_bot.backtester import Backtester
        print("\n\n" + "█" * W)
        print("  BACKTESTER")
        print("█" * W)
        for symbol in symbols:
            print()
            bt = Backtester(symbol)
            r  = bt.run(verbose=True)
            bt.print_report(r)
            if send_alerts and tg.credentials_configured():
                tg.send_backtest_summary(symbol, r)

    return signals


if __name__ == "__main__":
    main()
