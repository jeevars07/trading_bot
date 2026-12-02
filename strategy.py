"""
strategy.py - turns indicators into votes, signals and a trade plan.

The same rules run in the live analysis AND in the backtest, so what you test is
what you trade. Nothing here calls an AI model: the signal logic is deterministic.

HONEST NOTE: the 7 vote groups (trend, MACD, RSI, VWAP, volume, Bollinger, structure) are
related to one another - all are derived from the same price series - so "5 of 7 agree"
is a useful filter, not proof of independent confirmation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import INTERVAL_MINUTES, Settings

VOTE_COLS = ["v_trend", "v_macd", "v_rsi", "v_vwap", "v_volume", "v_boll", "v_struct"]
VOTE_LABELS = {
    "v_trend": "Trend (EMA 9/21/50 stack)",
    "v_macd": "Momentum (MACD histogram)",
    "v_rsi": "RSI(14) zone",
    "v_vwap": "Price vs VWAP",
    "v_volume": "Volume + money flow",
    "v_boll": "Bollinger position",
    "v_struct": "Market structure (HH/HL vs LH/LL)",
}


def compute_votes(d: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Each group votes +1 (bullish), -1 (bearish) or 0 (neutral/no data)."""
    v = pd.DataFrame(index=d.index)
    c = d["close"]

    stack_up = (d["ema9"] > d["ema21"]) & (d["ema21"] > d["ema50"]) & (c > d["ema50"])
    stack_dn = (d["ema9"] < d["ema21"]) & (d["ema21"] < d["ema50"]) & (c < d["ema50"])
    v["v_trend"] = np.where(stack_up, 1, np.where(stack_dn, -1, 0))

    h, h1 = d["macd_hist"], d["macd_hist"].shift(1)
    v["v_macd"] = np.where((h > 0) & (h > h1), 1, np.where((h < 0) & (h < h1), -1, 0))

    r = d["rsi"]
    v["v_rsi"] = np.where((r >= 55) & (r < s.rsi_overbought), 1,
                          np.where((r <= 45) & (r > s.rsi_oversold), -1, 0))

    v["v_vwap"] = np.where(c > d["vwap"], 1, np.where(c < d["vwap"], -1, 0))

    has_vol = d["vol_ma20"].fillna(0) > 0           # e.g. Yahoo gives no volume for indices
    vol_up = has_vol & (d["vol_ratio"] >= 1.0) & (d["cmf"] > 0.05) & (c > d["open"])
    vol_dn = has_vol & (d["vol_ratio"] >= 1.0) & (d["cmf"] < -0.05) & (c < d["open"])
    v["v_volume"] = np.where(vol_up, 1, np.where(vol_dn, -1, 0))

    b = d["bb_pctb"]
    v["v_boll"] = np.where((b >= 0.55) & (b <= 1.0), 1, np.where((b <= 0.45) & (b >= 0.0), -1, 0))

    v["v_struct"] = d["struct"].astype(int)
    return v.fillna(0).astype(int)


def generate_signals(d: pd.DataFrame, s: Settings, p_long: pd.Series | None = None,
                     p_short: pd.Series | None = None) -> pd.DataFrame:
    """
    Vectorised signal for every bar (decided at that bar's CLOSE).
    Returns the votes plus: bull_votes, bear_votes, signal (+1 BUY, -1 SELL, 0 HOLD).
    """
    votes = compute_votes(d, s)
    out = votes.copy()
    out["bull_votes"] = (votes[VOTE_COLS] == 1).sum(axis=1)
    out["bear_votes"] = (votes[VOTE_COLS] == -1).sum(axis=1)

    trending = d["adx"] >= s.adx_min
    calm = d["atr_pct"] <= s.max_atr_pct

    long_ok = ((out["bull_votes"] >= s.min_votes) & (out["bear_votes"] <= s.max_opposing_votes)
               & trending & calm & (d["rsi"] < s.rsi_overbought))
    short_ok = ((out["bear_votes"] >= s.min_votes) & (out["bull_votes"] <= s.max_opposing_votes)
                & trending & calm & (d["rsi"] > s.rsi_oversold))
    if s.long_only:
        short_ok &= False

    if s.use_ml_gate:
        need = s.breakeven_prob + s.ml_margin
        if p_long is None or p_short is None:
            long_ok &= False          # no model -> no trade (conservative)
            short_ok &= False
        else:
            pl = p_long.reindex(d.index)
            ps = p_short.reindex(d.index)
            long_ok &= (pl >= need) & (pl > ps)
            short_ok &= (ps >= need) & (ps > pl)
        out["p_long"] = p_long.reindex(d.index) if p_long is not None else np.nan
        out["p_short"] = p_short.reindex(d.index) if p_short is not None else np.nan

    out["signal"] = np.where(long_ok & ~short_ok, 1, np.where(short_ok & ~long_ok, -1, 0))
    return out


def trade_plan(d: pd.DataFrame, signal: int, s: Settings) -> dict | None:
    """Entry / stop / target from the LAST bar. Entry = last close (you act after the bar closes)."""
    if signal == 0:
        return None
    last = d.iloc[-1]
    entry = float(last["close"])
    stop_dist = float(s.atr_stop_mult * last["atr"])
    if not np.isfinite(stop_dist) or stop_dist <= 0:
        return None
    stop = entry - signal * stop_dist
    target = entry + signal * s.rr_target * stop_dist
    return {"direction": "LONG" if signal == 1 else "SHORT", "entry": entry, "stop": stop,
            "target": target, "stop_dist": stop_dist, "rr": s.rr_target}


def holding_period_text(interval: str, s: Settings) -> str:
    mins = INTERVAL_MINUTES.get(interval, 1440) * s.max_hold_bars
    if interval == "1d":
        text = f"up to {s.max_hold_bars} trading days (exit earlier if stop/target hits)"
    elif mins < 60 * 24:
        text = f"up to {s.max_hold_bars} bars (~{mins/60:.1f} hours)"
    else:
        text = f"up to {s.max_hold_bars} bars"
    if interval != "1d" and s.flat_at_session_end:
        text += "; close before the session ends"
    return text


def assess_market(d: pd.DataFrame, s: Settings) -> dict:
    """Plain-language answers to the six market questions, using the last bar."""
    last, prev5 = d.iloc[-1], d.iloc[-6] if len(d) > 6 else d.iloc[-1]
    votes = compute_votes(d.iloc[-3:], s).iloc[-1]
    bull, bear = int((votes == 1).sum()), int((votes == -1).sum())

    if bull - bear >= 2:
        direction = "BULLISH"
    elif bear - bull >= 2:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL / MIXED"

    adx_v = float(last["adx"])
    if adx_v >= 25:
        regime = "TRENDING"
    elif adx_v >= s.adx_min:
        regime = "WEAK TREND"
    else:
        regime = "SIDEWAYS / RANGE"

    cmf_now, cmf_then = float(last["cmf"]) if pd.notna(last["cmf"]) else np.nan, \
        float(prev5["cmf"]) if pd.notna(prev5["cmf"]) else np.nan
    has_vol = float(last["vol_ma20"] or 0) > 0
    if not has_vol or np.isnan(cmf_now):
        buying = selling = "unknown (no volume data)"
    else:
        buying = "INCREASING" if (cmf_now > 0 and cmf_now > cmf_then) else \
            ("present but fading" if cmf_now > 0 else "no")
        selling = "INCREASING" if (cmf_now < 0 and cmf_now < cmf_then) else \
            ("present but fading" if cmf_now < 0 else "no")

    flags = []
    vol_ok = (not has_vol) or last["vol_ratio"] >= 1.2
    if last["close"] > last["don_high20"] and vol_ok:
        flags.append("Breakout above 20-bar high" + (" on strong volume" if has_vol else ""))
    if last["close"] < last["don_low20"] and vol_ok:
        flags.append("Breakdown below 20-bar low" + (" on strong volume" if has_vol else ""))
    if (last["bull_engulf"] or last["hammer"]) and (last["rsi"] < 35 or last["bb_pctb"] < 0.05):
        flags.append("Possible BULLISH reversal (candle pattern at oversold level)")
    if (last["bear_engulf"] or last["shooting_star"]) and (last["rsi"] > 65 or last["bb_pctb"] > 0.95):
        flags.append("Possible BEARISH reversal (candle pattern at overbought level)")
    pats = [n for n, k in [("bullish engulfing", "bull_engulf"), ("bearish engulfing", "bear_engulf"),
                           ("hammer", "hammer"), ("shooting star", "shooting_star"), ("doji", "doji")]
            if bool(last[k])]

    return {"direction": direction, "regime": regime, "adx": adx_v, "buying_pressure": buying,
            "selling_pressure": selling, "flags": flags, "patterns": pats,
            "bull_votes": bull, "bear_votes": bear}
