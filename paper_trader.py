"""
paper_trader.py - SIMULATED trading. No broker, no real money, no real orders.

This file never connects to a broker. Going live would be a separate, deliberate step that
needs your explicit authorisation (see README) - this program does not do it.
"""
from __future__ import annotations

import pandas as pd

import database as db
from config import Settings
from risk import daily_loss_limit_hit, position_size


def _naive(ts) -> pd.Timestamp:
    """Make any timestamp comparable: UTC-based, timezone removed."""
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _naive_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx


# ----------------------------------------------------------------------------- account
def account_summary(s: Settings) -> dict:
    initial = db.get_initial_capital()
    closed = db.get_trades("CLOSED")
    opened = db.get_trades("OPEN")
    realized = float(closed["pnl"].sum()) if len(closed) else 0.0
    balance = initial + realized
    wins = int((closed["pnl"] > 0).sum()) if len(closed) else 0
    today = str(pd.Timestamp.now().date())
    pnl_today = float(closed.loc[closed["closed_at"].astype(str).str[:10] == today, "pnl"].sum()) if len(closed) else 0.0
    return {"initial": initial, "balance": balance, "realized_pnl": realized,
            "return_pct": 100 * realized / initial if initial else 0.0,
            "n_closed": len(closed), "n_open": len(opened),
            "win_rate_pct": 100 * wins / len(closed) if len(closed) else 0.0,
            "pnl_today": pnl_today, "day_start_balance": balance - pnl_today,
            "daily_limit_hit": daily_loss_limit_hit(pnl_today, balance - pnl_today, s)}


# ----------------------------------------------------------------------------- opening
def open_paper_trade(a: dict, s: Settings, signal_id: int | None = None,
                     fill_price: float | None = None) -> tuple[bool, str]:
    """
    Open a simulated trade from an analysis. Returns (ok, message).
    `fill_price` = the live price at the moment of action; stop/target are re-based on it,
    and the trade is skipped if price already ran away from the signal.
    """
    if a["source"] == "synthetic":
        return False, "Demo/synthetic data can't be used for paper trades."
    if a["signal"] not in ("BUY", "SELL") or not a.get("plan"):
        return False, "No active BUY/SELL signal - nothing to trade (HOLD means wait)."
    acct = account_summary(s)
    if acct["daily_limit_hit"]:
        return False, "Daily loss limit reached - no new entries today."
    open_now = db.get_trades("OPEN")
    if len(open_now) >= s.max_open_positions:
        return False, f"Already holding {len(open_now)} open position(s) (limit {s.max_open_positions})."
    if len(open_now) and (open_now["instrument"] == a["instrument"]).any():
        return False, "Already in a trade on this instrument (no stacking / averaging down)."

    plan = dict(a["plan"])
    d = 1 if a["signal"] == "BUY" else -1
    if fill_price is not None:
        dist = plan["stop_dist"]
        if abs(fill_price - plan["entry"]) > 0.5 * dist:
            return False, "Price moved more than half a stop-distance since the signal - skipped."
        plan["entry"] = fill_price
        plan["stop"] = fill_price - d * dist
        plan["target"] = fill_price + d * s.rr_target * dist
    entry = plan["entry"] * (1 + d * s.slippage_pct)
    size = position_size(acct["balance"], entry, plan["stop"], s)
    if size["qty"] <= 0:
        return False, size["note"] or "Position size is zero."
    open_risk = float(open_now["risk_amount"].sum()) if len(open_now) else 0.0
    if open_risk + size["risk_amount"] > s.max_total_risk * acct["balance"]:
        return False, f"Total open risk would exceed {s.max_total_risk:.0%} of capital."
    db.insert_trade({"signal_id": signal_id, "instrument": a["instrument"], "timeframe": a["timeframe"],
                     "direction": "LONG" if d == 1 else "SHORT", "opened_bar_time": a["bar_time"],
                     "qty": size["qty"], "entry": entry, "stop": plan["stop"], "target": plan["target"],
                     "risk_amount": size["risk_amount"]})
    return True, (f"Paper {a['signal']} {a['instrument']}: {size['qty']:g} units @ {entry:.4f}, "
                  f"stop {plan['stop']:.4f}, target {plan['target']:.4f} "
                  f"(risking about {size['risk_amount']:.2f}). {size['note']}").strip()


# ----------------------------------------------------------------------------- closing
def _scan_exit(direction: int, stop: float, target: float, bars: pd.DataFrame, max_bars: int):
    """First exit event in `bars` (stop assumed first if both hit). Returns (time, price, reason)."""
    for n, (ts, b) in enumerate(bars.iterrows(), start=1):
        if direction == 1:
            if b["open"] <= stop:      return ts, b["open"], "stop (gap)"
            if b["low"] <= stop:       return ts, stop, "stop"
            if b["open"] >= target:    return ts, b["open"], "target (gap)"
            if b["high"] >= target:    return ts, target, "target"
        else:
            if b["open"] >= stop:      return ts, b["open"], "stop (gap)"
            if b["high"] >= stop:      return ts, stop, "stop"
            if b["open"] <= target:    return ts, b["open"], "target (gap)"
            if b["low"] <= target:     return ts, target, "target"
        if n >= max_bars:
            return ts, b["close"], "time exit"
    return None


def update_open_trades(df: pd.DataFrame, s: Settings, instrument: str, timeframe: str) -> list[str]:
    """Check open paper trades for this instrument against bars that arrived after entry."""
    msgs = []
    open_trades = db.get_trades("OPEN")
    if open_trades.empty:
        return msgs
    idx = _naive_index(df.index)
    for _, t in open_trades.iterrows():
        if t["instrument"] != instrument or t["timeframe"] != timeframe:
            continue
        bars = df[idx > _naive(t["opened_bar_time"])]
        if bars.empty:
            continue
        d = 1 if t["direction"] == "LONG" else -1
        hit = _scan_exit(d, t["stop"], t["target"], bars, s.max_hold_bars)
        if hit is None:
            continue
        ts, px, reason = hit
        exit_fill = px * (1 - d * s.slippage_pct)
        fees = (t["entry"] + exit_fill) * t["qty"] * s.commission_pct
        pnl = (exit_fill - t["entry"]) * d * t["qty"] - fees
        r = pnl / t["risk_amount"] if t["risk_amount"] else 0.0
        db.close_trade_row(int(t["id"]), str(ts), float(exit_fill), reason, float(fees), float(pnl), float(r))
        msgs.append(f"Paper trade #{int(t['id'])} ({t['direction']} {instrument}) closed: {reason}, "
                    f"P&L {pnl:+.2f} ({r:+.2f}R)")
    return msgs


# ----------------------------------------------------------------------------- prediction log
def resolve_signals(df: pd.DataFrame, s: Settings, instrument: str, timeframe: str) -> int:
    """Fill in how logged predictions turned out. Returns how many were resolved."""
    open_sigs = db.get_signals(limit=5000, only_open=True, instrument=instrument, timeframe=timeframe)
    if open_sigs.empty:
        return 0
    idx = _naive_index(df.index)
    resolved = 0
    for _, g in open_sigs.iterrows():
        bars = df[idx > _naive(g["bar_time"])]
        if g["signal"] in ("BUY", "SELL") and pd.notna(g["entry"]):
            d = 1 if g["signal"] == "BUY" else -1
            hit = _scan_exit(d, g["stop"], g["target"], bars, s.max_hold_bars)
            if hit is None:
                continue
            _, px, reason = hit
            dist = abs(g["entry"] - g["stop"])
            r = (px - g["entry"]) * d / dist if dist else 0.0
            outcome = "WIN" if reason.startswith("target") else ("LOSS" if reason.startswith("stop") else "EXPIRED")
            db.resolve_signal_row(int(g["id"]), outcome, float(r), None)
            resolved += 1
        else:  # HOLD: record what the market did over the next window (no trade was proposed)
            if len(bars) >= s.max_hold_bars:
                fwd = float(bars["close"].iloc[s.max_hold_bars - 1] / g["price"] - 1)
                db.resolve_signal_row(int(g["id"]), "NO_TRADE", None, fwd)
                resolved += 1
    return resolved


def prediction_scorecard() -> dict:
    """Simple honest tally of how logged BUY/SELL predictions actually ended."""
    sig = db.get_signals(limit=10000)
    res = sig[(sig["status"] == "RESOLVED") & sig["signal"].isin(["BUY", "SELL"])]
    if res.empty:
        return {"n": 0}
    wins = int((res["outcome"] == "WIN").sum())
    return {"n": len(res), "wins": wins, "win_rate_pct": 100 * wins / len(res),
            "avg_r": float(res["r_multiple"].mean()),
            "avg_ml_score": float(res.apply(lambda r: r["ml_long"] if r["signal"] == "BUY" else r["ml_short"],
                                            axis=1).mean(skipna=True)) if res[["ml_long", "ml_short"]].notna().any().any() else None}
