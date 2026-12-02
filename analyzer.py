"""
analyzer.py - runs the whole analysis for one instrument and builds the report.

    MarketData  ->  indicators  ->  votes + ML score  ->  signal  ->  trade plan + risk sizing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Settings
from data_feed import MarketData
from indicators import add_indicators, nearest_levels
from ml_model import ModelBundle, score_last
from risk import position_size
from strategy import (VOTE_COLS, VOTE_LABELS, assess_market, compute_votes, generate_signals,
                      holding_period_text, trade_plan)


def fmt_price(x, ref: float | None = None) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    ref = abs(ref if ref is not None else x)
    return f"{x:,.4f}" if ref < 10 else f"{x:,.2f}"


def _vote_sentence(col: str, v: int, last: pd.Series) -> str:
    side = "bullish" if v == 1 else "bearish"
    if col == "v_trend":
        return f"Trend: EMA9 {last['ema9']:.2f} / EMA21 {last['ema21']:.2f} / EMA50 {last['ema50']:.2f} stacked {side}"
    if col == "v_macd":
        return f"Momentum: MACD histogram {last['macd_hist']:+.3f} and {'rising' if v == 1 else 'falling'} ({side})"
    if col == "v_rsi":
        return f"RSI(14) = {last['rsi']:.1f}, in the {side} zone without being extreme"
    if col == "v_vwap":
        return f"Price {'above' if v == 1 else 'below'} VWAP ({last['vwap']:.2f}) - {side}"
    if col == "v_volume":
        return f"Volume {last['vol_ratio']:.2f}x average with money flow (CMF {last['cmf']:+.2f}) - {side}"
    if col == "v_boll":
        return f"Bollinger %B = {last['bb_pctb']:.2f}, price on the {'upper' if v == 1 else 'lower'} half of the bands - {side}"
    if col == "v_struct":
        return "Market structure: " + ("higher highs & higher lows" if v == 1 else "lower highs & lower lows")
    return col


def empirical_up_prob(d: pd.DataFrame, s: Settings, horizon: int = 5):
    """
    How often did price rise over the next `horizon` bars in the past, when the vote balance
    looked like it does now? A plain frequency count - no model. Returns (prob, n) or (None, n).
    """
    votes = compute_votes(d, s)
    bal = (votes[VOTE_COLS] == 1).sum(axis=1) - (votes[VOTE_COLS] == -1).sum(axis=1)
    fwd = d["close"].shift(-horizon) / d["close"] - 1
    now = bal.iloc[-1]
    mask = (bal >= 2) if now >= 2 else ((bal <= -2) if now <= -2 else (bal.abs() < 2))
    mask &= fwd.notna()
    n = int(mask.sum())
    if n < 30:
        return None, n
    return float((fwd[mask] > 0).mean()), n


def analyze(market: MarketData, s: Settings, bundle: ModelBundle | None, equity: float,
            news_block: bool = False) -> dict:
    d = add_indicators(market.df)
    last = d.iloc[-1]
    warnings = list(market.warnings)
    reasons: list[str] = []

    if len(d) < 60 or d[["ema50", "rsi", "atr", "adx"]].iloc[-1].isna().any():
        return _insufficient(market, s, warnings + ["Not enough history to compute indicators."], equity)

    # ---- ML score for the newest bar (None if no model) --------------------------------
    p_long, p_short = score_last(bundle, d) if s.use_ml_gate else (None, None)
    pl = pd.Series(np.nan, index=d.index)
    ps = pd.Series(np.nan, index=d.index)
    if p_long is not None:
        pl.iloc[-1], ps.iloc[-1] = p_long, p_short

    sig = generate_signals(d, s, pl if s.use_ml_gate else None, ps if s.use_ml_gate else None)
    raw = int(sig["signal"].iloc[-1])
    votes_last = sig[VOTE_COLS].iloc[-1]
    bull, bear = int(sig["bull_votes"].iloc[-1]), int(sig["bear_votes"].iloc[-1])
    market_view = assess_market(d, s)

    # ---- explain the decision ----------------------------------------------------------
    direction_wanted = 1 if bull > bear else (-1 if bear > bull else 0)
    if raw != 0:
        for col in VOTE_COLS:
            if votes_last[col] == raw:
                reasons.append("+ " + _vote_sentence(col, int(votes_last[col]), last))
        reasons.append(f"+ {max(bull, bear)} of {len(VOTE_COLS)} indicator groups agree "
                       f"(opposing: {min(bull, bear)}); ADX {last['adx']:.1f} confirms a trend")
        if s.use_ml_gate:
            need = s.breakeven_prob + s.ml_margin
            reasons.append(f"+ ML gate passed: score {(p_long if raw == 1 else p_short):.0%} "
                           f"vs {need:.0%} needed (break-even {s.breakeven_prob:.0%} + {s.ml_margin:.0%} margin)")
    else:
        if direction_wanted == 0 or max(bull, bear) < s.min_votes:
            reasons.append(f"No clear edge: {bull} bullish vs {bear} bearish groups "
                           f"(need {s.min_votes}+ agreeing and at most {s.max_opposing_votes} opposing)")
        else:
            if min(bull, bear) > s.max_opposing_votes:
                reasons.append(f"BLOCKED: too many opposing groups ({min(bull, bear)})")
        if last["adx"] < s.adx_min:
            reasons.append(f"BLOCKED: ADX {last['adx']:.1f} < {s.adx_min:g} - sideways market, trend rules unreliable")
        if last["atr_pct"] > s.max_atr_pct:
            reasons.append(f"BLOCKED: volatility too high (ATR {last['atr_pct']:.1f}% of price)")
        if bull >= s.min_votes and last["rsi"] >= s.rsi_overbought:
            reasons.append(f"BLOCKED: RSI {last['rsi']:.1f} overbought - chasing risk")
        if bear >= s.min_votes and last["rsi"] <= s.rsi_oversold:
            reasons.append(f"BLOCKED: RSI {last['rsi']:.1f} oversold - chasing risk")
        if s.long_only and bear >= s.min_votes:
            reasons.append("BLOCKED: short selling is switched off (long-only mode)")
        if s.use_ml_gate:
            if p_long is None:
                reasons.append("BLOCKED: no ML model available (not enough history) - the bot stays out when it cannot validate")
            elif max(bull, bear) >= s.min_votes:
                need = s.breakeven_prob + s.ml_margin
                reasons.append(f"BLOCKED by ML gate: long {p_long:.0%} / short {p_short:.0%} "
                               f"vs {need:.0%} needed")

    signal_name = {1: "BUY", -1: "SELL", 0: "HOLD"}[raw]
    if news_block and raw != 0:
        signal_name, raw = "HOLD", 0
        reasons.insert(0, "BLOCKED: you flagged a major news event - new entries are paused")

    # ---- trade plan & size ----------------------------------------------------------------
    plan = trade_plan(d, raw, s)
    size = None
    support, resistance = nearest_levels(d)
    if plan:
        size = position_size(equity, plan["entry"], plan["stop"], s)
        if size["qty"] <= 0:
            signal_name, plan = "HOLD", None
            reasons.append("BLOCKED: " + size["note"])
        else:
            size["rr_costs_note"] = "Costs (commission + slippage) reduce the real reward:risk slightly."
            if raw == 1 and resistance and resistance < plan["target"]:
                warnings.append(f"Nearest resistance ({resistance:.2f}) sits before the target - price may stall there.")
            if raw == -1 and support and support > plan["target"]:
                warnings.append(f"Nearest support ({support:.2f}) sits before the target - price may bounce there.")

    up_prob, up_n = empirical_up_prob(d, s)
    bundle_info = {}
    if bundle is not None:
        bundle_info = {"ml_base_rate_long": bundle.base_long, "ml_base_rate_short": bundle.base_short,
                       "ml_auc_long": bundle.auc_long, "ml_auc_short": bundle.auc_short,
                       "ml_notes": bundle.notes, "ml_n_train": bundle.n_train}
        warnings += bundle.notes
    if flags := market_view["flags"]:
        reasons += [f"i {f}" for f in flags]
    if market_view["patterns"]:
        reasons.append("i Latest candle: " + ", ".join(market_view["patterns"]))

    warnings += [
        "No strategy wins every trade; losses are normal and part of the plan.",
        "Check for scheduled news (earnings, central-bank decisions, budget) - the bot cannot see the news calendar.",
        "Model scores are NOT win probabilities; treat them as a filter, not a promise.",
    ]
    if int(d["volume"].iloc[-20:].sum()) == 0:
        warnings.append("This instrument reports no volume (common for indices/FX) - volume signals are disabled.")

    return {
        "instrument": market.symbol, "timeframe": market.interval, "data_source": market.source,
        "source": market.source, "price": market.latest_price, "price_time": str(market.latest_time),
        "last_close": float(last["close"]), "bar_time": str(d.index[-1]),
        "signal": signal_name, "market": market_view, "plan": plan, "size": size,
        "holding": holding_period_text(market.interval, s) if plan else None,
        "p_long": p_long, "p_short": p_short, "ml_breakeven": s.breakeven_prob,
        "hist_up_prob": up_prob, "hist_n": up_n,
        "support": support, "resistance": resistance,
        "indicators": {k: (float(last[k]) if pd.notna(last[k]) else None) for k in
                       ["close", "ema9", "ema21", "ema50", "rsi", "macd", "macd_signal", "macd_hist",
                        "bb_upper", "bb_mid", "bb_lower", "bb_pctb", "atr", "atr_pct", "adx", "vwap",
                        "vol_ratio", "cmf"]},
        "votes": {VOTE_LABELS[c]: int(votes_last[c]) for c in VOTE_COLS},
        "reasons": reasons, "warnings": list(dict.fromkeys(warnings)),
        "settings": s.to_dict(), "equity": equity, **bundle_info, "frame": d,
    }


def _insufficient(market, s, warnings, equity=0.0):
    return {"instrument": market.symbol, "timeframe": market.interval, "data_source": market.source,
            "source": market.source, "price": market.latest_price, "price_time": str(market.latest_time),
            "last_close": market.latest_price, "bar_time": str(market.df.index[-1]), "signal": "HOLD",
            "market": {"direction": "UNKNOWN", "regime": "UNKNOWN", "bull_votes": 0, "bear_votes": 0,
                       "buying_pressure": "unknown", "selling_pressure": "unknown", "flags": [], "patterns": [],
                       "adx": float("nan")},
            "plan": None, "size": None, "holding": None, "p_long": None, "p_short": None,
            "ml_breakeven": s.breakeven_prob, "hist_up_prob": None, "hist_n": 0, "support": None,
            "resistance": None, "indicators": {}, "votes": {}, "reasons": ["Insufficient data - HOLD."],
            "warnings": warnings, "settings": s.to_dict(), "equity": equity, "frame": add_indicators(market.df)}


# ------------------------------------------------------------------------------ text report
def report_text(a: dict) -> str:
    ref = a["last_close"]
    m = a["market"]
    plan = a["plan"]
    f = lambda x: fmt_price(x, ref)

    if a["p_long"] is not None:
        conf = (f"ML score  long {a['p_long']:.0%} / short {a['p_short']:.0%} "
                f"(uncalibrated model output, NOT a win probability; break-even at 1:{a['settings']['rr_target']:g} "
                f"needs {a['ml_breakeven']:.0%}; historical base rate long "
                f"{a.get('ml_base_rate_long', float('nan')):.0%} / short {a.get('ml_base_rate_short', float('nan')):.0%})")
    else:
        conf = "N/A - no ML model (too little data or ML gate switched off)"

    prob_bits = []
    if a["hist_up_prob"] is not None:
        prob_bits.append(f"in {a['hist_n']} similar past bars price was higher 5 bars later "
                         f"{a['hist_up_prob']:.0%} of the time")
    prob_bits.append(f"indicator votes {m['bull_votes']} bullish / {m['bear_votes']} bearish")

    lines = [
        f"INSTRUMENT: {a['instrument']}" + ("  [SYNTHETIC DEMO DATA]" if a["source"] == "synthetic" else ""),
        f"CURRENT PRICE: {f(a['price'])} (as of {a['price_time']}, source: {a['data_source']}; may be delayed - verify with your broker)",
        f"MARKET TREND: {m['direction']}  (buying pressure: {m['buying_pressure']}; selling pressure: {m['selling_pressure']})",
        f"MARKET CONDITION: {m['regime']} (ADX {m['adx']:.1f})" if np.isfinite(m["adx"]) else "MARKET CONDITION: UNKNOWN",
        f"SIGNAL: {a['signal']}",
        f"ENTRY PRICE: {f(plan['entry']) if plan else 'N/A (no trade)'}",
        f"STOP LOSS: {f(plan['stop']) if plan else 'N/A (no trade)'}",
        f"TARGET PRICE: {f(plan['target']) if plan else 'N/A (no trade)'}",
        f"RISK-REWARD: {'1:' + format(plan['rr'], 'g') if plan else 'N/A (no trade)'}",
        f"MODEL CONFIDENCE: {conf}",
        f"TIMEFRAME: {a['timeframe']} bars" + (f"; hold {a['holding']}" if a["holding"] else ""),
        "REASONS:",
        *[f"  - {r}" for r in a["reasons"]],
        f"  - Movement odds (not guarantees): {'; '.join(prob_bits)}",
        "RISK WARNINGS:",
        *[f"  - {w}" for w in a["warnings"]],
    ]
    if plan and a["size"]:
        z = a["size"]
        lines += ["ADDITIONAL TRADE DETAILS:",
                  f"  - Direction: {plan['direction']}",
                  f"  - Position size: {z['qty']:g} units (value {z['notional']:,.2f}); "
                  f"max loss if stopped about {z['risk_amount']:,.2f} "
                  f"({100 * z['risk_amount'] / max(a['equity'], 1):.2f}% of account equity {a['equity']:,.2f})",
                  f"  - {z['note']}" if z["note"] else "  - Leverage within cap"]
    return "\n".join(lines)
