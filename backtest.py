"""
backtest.py - replays the strategy over history bar by bar, with realistic frictions.

Conventions (chosen to be CONSERVATIVE so results are not flattering):
  * A signal is decided at a bar's CLOSE and filled at the NEXT bar's OPEN.
  * Slippage and commission are charged on both entry and exit.
  * If a bar touches both stop and target, the STOP is assumed to hit first.
  * Gaps: if price opens beyond the stop, you are filled at the (worse) open.
  * One position at a time, no adding to losers (no averaging down).
  * Position size comes from risk.position_size (1% risk, leverage cap).
  * Daily loss limit: after -2% realised in a day, no new entries that day.
  * Intraday data: optionally flat before the session ends (no overnight gap risk).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import BARS_PER_YEAR, Settings
from risk import daily_loss_limit_hit, position_size


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    metrics: dict


def _is_intraday(idx: pd.DatetimeIndex) -> bool:
    return len(idx) > 2 and float(np.median(np.diff(idx.values).astype("timedelta64[m]").astype(float))) < 20 * 60


def run_backtest(d: pd.DataFrame, sig: pd.DataFrame, s: Settings, interval: str = "1d") -> BacktestResult:
    n = len(d)
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    atr_v = d["atr"].values
    signal = sig["signal"].reindex(d.index).fillna(0).astype(int).values
    dates = np.array(d.index.date)
    intraday = _is_intraday(d.index)
    last_of_day = np.r_[dates[1:] != dates[:-1], True]

    equity = s.initial_capital
    day_start_equity, cur_day = equity, None
    pos = None            # dict while a trade is open
    pending = None        # (direction, stop_dist) waiting to be filled at next open
    trades, eq_curve, in_pos_bars = [], np.zeros(n), 0
    slip, comm = s.slippage_pct, s.commission_pct

    def close_trade(i, price, reason):
        nonlocal equity, pos
        d_ = pos["dir"]
        exit_fill = price * (1 - d_ * slip)
        gross = (exit_fill - pos["entry"]) * d_ * pos["qty"]
        fees = (pos["entry"] + exit_fill) * pos["qty"] * comm
        pnl = gross - fees
        equity += pnl
        trades.append({"entry_time": pos["time"], "exit_time": d.index[i],
                       "direction": "LONG" if d_ == 1 else "SHORT", "qty": pos["qty"],
                       "entry": pos["entry"], "stop": pos["stop"], "target": pos["target"],
                       "exit": exit_fill, "pnl": pnl, "fees": fees,
                       "r_multiple": pnl / pos["risk"] if pos["risk"] > 0 else np.nan,
                       "bars_held": pos["bars"], "exit_reason": reason})
        pos = None

    for i in range(n):
        if dates[i] != cur_day:                      # new day -> reset the daily loss reference
            cur_day, day_start_equity = dates[i], equity

        # 1) fill a pending order at this bar's open
        if pending is not None and pos is None:
            d_, stop_dist = pending
            entry = o[i] * (1 + d_ * slip)
            stop = entry - d_ * stop_dist
            target = entry + d_ * s.rr_target * stop_dist
            size = position_size(equity, entry, stop, s)
            if size["qty"] > 0:
                pos = {"dir": d_, "entry": entry, "stop": stop, "target": target,
                       "qty": size["qty"], "risk": size["qty"] * stop_dist, "time": d.index[i], "bars": 0}
        pending = None

        # 2) manage the open position on this bar
        if pos is not None:
            d_ = pos["dir"]
            pos["bars"] += 1
            in_pos_bars += 1
            exited = False
            if d_ == 1:
                if o[i] <= pos["stop"]:       close_trade(i, o[i], "stop (gap)"); exited = True
                elif l[i] <= pos["stop"]:     close_trade(i, pos["stop"], "stop"); exited = True
                elif o[i] >= pos["target"]:   close_trade(i, o[i], "target (gap)"); exited = True
                elif h[i] >= pos["target"]:   close_trade(i, pos["target"], "target"); exited = True
            else:
                if o[i] >= pos["stop"]:       close_trade(i, o[i], "stop (gap)"); exited = True
                elif h[i] >= pos["stop"]:     close_trade(i, pos["stop"], "stop"); exited = True
                elif o[i] <= pos["target"]:   close_trade(i, o[i], "target (gap)"); exited = True
                elif l[i] <= pos["target"]:   close_trade(i, pos["target"], "target"); exited = True
            if not exited:
                if pos["bars"] >= s.max_hold_bars:
                    close_trade(i, c[i], "time exit")
                elif intraday and s.flat_at_session_end and last_of_day[i]:
                    close_trade(i, c[i], "session end")
                elif i == n - 1:
                    close_trade(i, c[i], "end of data")

        # 3) maybe queue a new trade (decided at this close, filled next open)
        if pos is None and signal[i] != 0 and i < n - 1 and np.isfinite(atr_v[i]):
            blocked = daily_loss_limit_hit(equity - day_start_equity, day_start_equity, s)
            no_overnight = intraday and s.flat_at_session_end and last_of_day[i]
            if not blocked and not no_overnight:
                pending = (int(signal[i]), s.atr_stop_mult * atr_v[i])

        # 4) mark-to-market equity at the close
        unreal = (c[i] - pos["entry"]) * pos["dir"] * pos["qty"] if pos is not None else 0.0
        eq_curve[i] = equity + unreal

    eq = pd.Series(eq_curve, index=d.index, name="equity")
    tdf = pd.DataFrame(trades)
    return BacktestResult(tdf, eq, compute_metrics(tdf, eq, d, s, interval, in_pos_bars))


def compute_metrics(tdf: pd.DataFrame, eq: pd.Series, d: pd.DataFrame, s: Settings,
                    interval: str, in_pos_bars: int) -> dict:
    m = {"n_trades": int(len(tdf)), "final_equity": float(eq.iloc[-1]),
         "total_return_pct": 100 * (eq.iloc[-1] / s.initial_capital - 1),
         "buy_hold_pct": 100 * (d["close"].iloc[-1] / d["close"].iloc[0] - 1),
         "exposure_pct": 100 * in_pos_bars / max(len(d), 1)}
    peak = eq.cummax()
    m["max_drawdown_pct"] = float(100 * ((eq - peak) / peak).min())
    rets = eq.pct_change().dropna()
    ann = BARS_PER_YEAR.get(interval, 252)
    m["sharpe"] = float(rets.mean() / rets.std() * np.sqrt(ann)) if rets.std() > 0 else 0.0

    if len(tdf):
        wins, losses = tdf[tdf["pnl"] > 0], tdf[tdf["pnl"] <= 0]
        m["win_rate_pct"] = 100 * len(wins) / len(tdf)
        m["avg_win"] = float(wins["pnl"].mean()) if len(wins) else 0.0
        m["avg_loss"] = float(losses["pnl"].mean()) if len(losses) else 0.0
        gross_loss = -losses["pnl"].sum()
        m["profit_factor"] = float(wins["pnl"].sum() / gross_loss) if gross_loss > 0 else float("inf")
        m["expectancy_r"] = float(tdf["r_multiple"].mean())
        m["total_fees"] = float(tdf["fees"].sum())
    else:
        m.update({"win_rate_pct": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
                  "expectancy_r": 0.0, "total_fees": 0.0})

    warn = []
    if m["n_trades"] < 30:
        warn.append(f"Only {m['n_trades']} trades - far too few to trust any statistic (aim for 100+).")
    if m["n_trades"] and m["total_return_pct"] < m["buy_hold_pct"]:
        warn.append("Strategy did not beat simple buy-and-hold over this period.")
    m["warnings"] = warn
    return m
