"""
risk.py - HARD risk rules, enforced by ordinary code (never delegated to an AI model).

Rules implemented here
  * risk at most 1% of capital per trade (position size is derived from the stop distance,
    and the estimated round-trip trading costs are counted as part of the risk)
  * no leverage beyond `max_leverage` (default 1x = position value <= your capital)
  * stop opening new trades once the day's realised loss reaches 2%
"""
from __future__ import annotations

import math

from config import Settings


def position_size(equity: float, entry: float, stop: float, s: Settings) -> dict:
    """How many units to buy/sell so that hitting the stop loses <= risk_per_trade of equity."""
    stop_dist = abs(entry - stop)
    if equity <= 0 or entry <= 0 or stop_dist <= 0:
        return {"qty": 0.0, "risk_amount": 0.0, "notional": 0.0, "capped": False,
                "note": "Invalid entry/stop or no capital."}

    # loss if stopped out = price move + commission & slippage on both sides (approximation)
    cost_per_unit = 2 * entry * (s.commission_pct + s.slippage_pct)
    risk_budget = equity * s.risk_per_trade
    qty = risk_budget / (stop_dist + cost_per_unit)

    max_qty_by_leverage = equity * s.max_leverage / entry
    capped = qty > max_qty_by_leverage
    qty = min(qty, max_qty_by_leverage)

    qty = float(math.floor(qty)) if not s.allow_fractional else math.floor(qty * 1e6) / 1e6
    note = ""
    if capped:
        note = f"Size reduced to respect the {s.max_leverage:g}x leverage cap."
    if qty <= 0:
        note = "Position would be less than one unit at this risk limit - trade skipped."
    return {"qty": qty, "risk_amount": qty * (stop_dist + cost_per_unit), "notional": qty * entry,
            "capped": capped, "note": note}


def daily_loss_limit_hit(realized_pnl_today: float, day_start_equity: float, s: Settings) -> bool:
    """True once today's realised loss has reached the daily limit -> no new entries."""
    if day_start_equity <= 0:
        return True
    return realized_pnl_today / day_start_equity <= -s.max_daily_loss
