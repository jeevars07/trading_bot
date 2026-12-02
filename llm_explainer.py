"""
llm_explainer.py - plain-English explanations written by Claude.

Claude is used ONLY to EXPLAIN a result that the deterministic code already produced.
It never supplies prices, never decides the signal, and never touches risk limits.
Without an API key (or if the call fails) a built-in template explanation is shown instead,
so the app works fine without Claude.
"""
from __future__ import annotations

import json

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

SYSTEM_PROMPT = (
    "You are a cautious trading-education assistant inside a paper-trading app. "
    "You receive a JSON object of facts computed by deterministic code. Explain it in plain English "
    "for a beginner in at most 170 words. Rules: use ONLY the facts in the JSON; never invent or "
    "alter prices, indicator values, news or probabilities; never promise or imply guaranteed "
    "profit; treat the ML scores as uncalibrated model outputs, not win probabilities; if the signal "
    "is HOLD, explain why waiting is the disciplined choice; mention the single biggest risk; "
    "finish with one short sentence that this is educational, not financial advice."
)


def _facts(a: dict) -> dict:
    keys = ["instrument", "timeframe", "signal", "last_close", "market", "plan", "size",
            "p_long", "p_short", "ml_base_rate_long", "ml_base_rate_short", "ml_breakeven",
            "hist_up_prob", "hist_n", "reasons", "warnings", "data_source"]
    return {k: a.get(k) for k in keys}


def template_explanation(a: dict) -> str:
    m = a["market"]
    if a["signal"] == "HOLD":
        head = (f"HOLD: the evidence is not strong enough. The market looks {m['direction'].lower()} "
                f"and {m['regime'].lower()}.")
        why = " ".join(r for r in a["reasons"] if r.startswith("BLOCKED") or r.startswith("No ")) or \
            "Too few indicators agree, so the bot stays out."
        return f"{head} {why} Waiting is a valid decision - capital protection comes first. Educational only, not financial advice."
    p = a["plan"]
    return (f"{a['signal']}: {m['bull_votes']} bullish vs {m['bear_votes']} bearish indicator groups, "
            f"market is {m['regime'].lower()}. Plan: enter near {p['entry']:.2f}, stop {p['stop']:.2f}, "
            f"target {p['target']:.2f} (reward:risk 1:{p['rr']:g}). The stop limits the loss to about "
            f"{a['settings']['risk_per_trade']*100:.0f}% of capital; the trade can still lose. "
            "Educational only, not financial advice.")


def explain(a: dict) -> tuple[str, str]:
    """Returns (text, who_wrote_it) where who_wrote_it is 'Claude' or 'template'."""
    if not ANTHROPIC_API_KEY:
        return template_explanation(a), "template (no ANTHROPIC_API_KEY set)"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=500, system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(_facts(a), default=str)}])
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text").strip()
        return (text or template_explanation(a)), "Claude"
    except Exception as exc:  # bad key, no internet, wrong model name ...
        return template_explanation(a), f"template (Claude call failed: {type(exc).__name__})"
