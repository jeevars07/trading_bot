"""
app.py - the Streamlit dashboard.   Start it with:   streamlit run app.py

PAPER TRADING ONLY. Nothing here can place a real order.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import database as db
import paper_trader as pt
from analyzer import analyze, fmt_price, report_text
from backtest import compute_metrics, run_backtest
from config import ANTHROPIC_API_KEY, MAX_PERIOD_FOR_INTERVAL, Settings
from data_feed import fetch_yahoo, make_synthetic_data
from indicators import add_indicators
from llm_explainer import explain, template_explanation
from ml_model import train_latest, walk_forward_scores
from strategy import generate_signals

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AI Quant Trading Bot (Paper)", page_icon="📈", layout="wide")
db.init_db()

COLORS = {"BUY": "#16a34a", "SELL": "#dc2626", "HOLD": "#d97706"}
st.markdown("""
<style>
.sigbox {padding: 14px 18px; border-radius: 12px; border: 2px solid; text-align: center;}
.sigbox .big {font-size: 2.2rem; font-weight: 800; line-height: 1.1;}
.sigbox .small {font-size: .85rem; opacity: .8;}
</style>""", unsafe_allow_html=True)


# =============================================================== cached helpers
@st.cache_data(ttl=120, show_spinner=False)
def load_data(source: str, symbol: str, interval: str, include_forming: bool):
    if source == "Demo (synthetic, offline)":
        return make_synthetic_data(1500, seed=7, interval=interval)
    return fetch_yahoo(symbol, interval, include_forming_bar=include_forming)


@st.cache_resource(show_spinner=False)
def get_model(_df, symbol, interval, last_bar, model_name, rr, atr_mult, hold):
    s = Settings(ml_model=model_name, rr_target=rr, atr_stop_mult=atr_mult, max_hold_bars=hold)
    return train_latest(add_indicators(_df), s)


def pct(x, d=1):
    return "N/A" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}%"


# =============================================================== sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    source = st.radio("Data source", ["Yahoo Finance (real)", "Demo (synthetic, offline)"])
    symbol = st.text_input("Symbol", "RELIANCE.NS",
                           help="Indian stocks: RELIANCE.NS (NSE) or .BO (BSE). Index: ^NSEI. US: AAPL. "
                                "Crypto: BTC-USD. Forex: EURUSD=X").strip().upper()
    interval = st.selectbox("Timeframe", ["1d", "1h", "30m", "15m", "5m"], index=0)
    include_forming = st.checkbox("Include the still-forming bar", False,
                                  help="Off = signals use only COMPLETED bars (recommended).")
    news_block = st.checkbox("🗞️ Major news event today (pause new entries)", False)

    with st.expander("Strategy"):
        min_votes = st.slider("Indicator groups that must agree (of 7)", 4, 7, 5)
        adx_min = st.slider("Minimum ADX (trend strength)", 10, 35, 20)
        atr_mult = st.slider("Stop distance (× ATR)", 1.0, 3.0, 1.5, 0.1)
        rr_target = st.slider("Reward : risk (minimum 2)", 2.0, 4.0, 2.0, 0.5)
        max_hold = st.slider("Max bars to hold", 5, 60, 20)
        long_only = st.checkbox("Long only (no SELL signals)", False)
        whole_units = st.checkbox("Whole units only (shares / lots)", False)
    with st.expander("Machine-learning gate"):
        use_ml = st.checkbox("Require ML approval", True)
        ml_name = st.selectbox("Model", ["random_forest", "logistic", "xgboost"])
        ml_margin = st.slider("Margin above break-even", 0.0, 0.15, 0.03, 0.01)
    with st.expander("Risk limits (hard caps)"):
        risk_pct = st.slider("Risk per trade (% of capital, max 1)", 0.1, 1.0, 1.0, 0.1)
        daily_pct = st.slider("Daily loss limit (% , max 2)", 0.5, 2.0, 2.0, 0.5)
        max_lev = st.slider("Max leverage (×)", 1.0, 2.0, 1.0, 0.5)
        commission = st.number_input("Commission per side (%)", 0.0, 1.0, 0.05, 0.01)
        slippage = st.number_input("Slippage per side (%)", 0.0, 1.0, 0.05, 0.01)
    use_claude = st.checkbox("Explain with Claude", bool(ANTHROPIC_API_KEY),
                             help="Needs ANTHROPIC_API_KEY in the .env file. Without it a built-in explanation is used.")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()

S = Settings(risk_per_trade=risk_pct / 100, max_daily_loss=daily_pct / 100, max_leverage=max_lev,
             allow_fractional=not whole_units, atr_stop_mult=atr_mult, rr_target=rr_target,
             max_hold_bars=max_hold, min_votes=min_votes, adx_min=adx_min, use_ml_gate=use_ml,
             ml_model=ml_name, ml_margin=ml_margin, commission_pct=commission / 100,
             slippage_pct=slippage / 100, long_only=long_only)

# =============================================================== header
st.title("📈 AI Quant Trading Bot — Paper Trading")
st.caption("Educational software. **No real orders are ever placed.** Not financial advice. "
           "Markets involve risk; no result is guaranteed.")

# =============================================================== load + analyse
try:
    with st.spinner("Downloading price data…"):
        market = load_data(source, symbol, interval, include_forming)
except Exception as exc:
    st.error(str(exc))
    st.stop()

bundle = None
if S.use_ml_gate:
    with st.spinner("Training the ML model on past data…"):
        bundle = get_model(market.df, market.symbol, interval, str(market.df.index[-1]),
                           ml_name, rr_target, atr_mult, max_hold)

real = market.source == "yahoo"
acct = pt.account_summary(S)
equity = acct["balance"] if real else S.initial_capital
A = analyze(market, S, bundle, equity, news_block)

signal_id = None
if real:                                   # log every prediction, then update outcomes
    signal_id = db.log_signal(A)
    for msg in pt.update_open_trades(market.df, S, market.symbol, interval):
        st.toast(msg, icon="💼")
    pt.resolve_signals(market.df, S, market.symbol, interval)
    acct = pt.account_summary(S)

for w in market.warnings[:2]:
    st.warning(w)

tab_dash, tab_chart, tab_bt, tab_paper, tab_log, tab_bot = st.tabs(
    ["📊 Dashboard", "📈 Chart", "🧪 Backtest", "💼 Paper trading", "📜 Signal log", "🤖 Automation"])

# =============================================================== DASHBOARD
with tab_dash:
    m, plan, sz = A["market"], A["plan"], A["size"]
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
    c1.markdown(f"<div class='sigbox' style='border-color:{COLORS[A['signal']]};color:{COLORS[A['signal']]}'>"
                f"<div class='small'>{A['instrument']} · {A['timeframe']}</div>"
                f"<div class='big'>{A['signal']}</div>"
                f"<div class='small'>{'Plan below' if plan else 'No trade — waiting is a position'}</div></div>",
                unsafe_allow_html=True)
    c2.metric("Current price", fmt_price(A["price"]), help=f"As of {A['price_time']} ({A['data_source']}). May be delayed.")
    c3.metric("Market direction", m["direction"])
    c4.metric("Market condition", m["regime"], help=f"ADX {m['adx']:.1f}" if np.isfinite(m["adx"]) else None)

    r1, r2, r3, r4, r5, r6 = st.columns(6)
    r1.metric("Entry", fmt_price(plan["entry"]) if plan else "—")
    r2.metric("Stop-loss", fmt_price(plan["stop"]) if plan else "—")
    r3.metric("Target", fmt_price(plan["target"]) if plan else "—")
    r4.metric("Risk : reward", f"1 : {plan['rr']:g}" if plan else "—")
    r5.metric("Position size", f"{sz['qty']:g}" if sz else "—",
              help=f"Max loss if stopped ≈ {sz['risk_amount']:,.2f}" if sz else None)
    r6.metric("Model score", (f"L {A['p_long']:.0%} / S {A['p_short']:.0%}" if A["p_long"] is not None else "N/A"),
              help="Uncalibrated model output — NOT a probability of winning. "
                   f"Break-even at 1:{S.rr_target:g} needs {A['ml_breakeven']:.0%}.")
    if plan:
        st.caption(f"Direction: **{plan['direction']}** · Hold: {A['holding']} · "
                   f"Max loss if stopped ≈ **{sz['risk_amount']:,.2f}** ({100 * sz['risk_amount'] / equity:.2f}% of equity)")

    left, right = st.columns(2)
    with left:
        st.subheader("Why this signal")
        for r in A["reasons"]:
            st.markdown(f"- {r}")
        st.markdown(f"**Buying pressure:** {m['buying_pressure']} · **Selling pressure:** {m['selling_pressure']}")
        up = f"{A['hist_up_prob']:.0%} (n={A['hist_n']})" if A["hist_up_prob"] is not None else "not enough history"
        st.markdown(f"**Movement odds:** votes {m['bull_votes']} bullish / {m['bear_votes']} bearish · "
                    f"historically higher 5 bars later in similar setups: {up}")
        if A.get("ml_base_rate_long") is not None:
            st.caption(f"ML check: trained on {A['ml_n_train']} bars · hold-out AUC long "
                       f"{A['ml_auc_long']:.2f} / short {A['ml_auc_short']:.2f} (0.50 = coin flip)"
                       if A["ml_auc_long"] and A["ml_auc_short"] else "ML hold-out check unavailable.")
    with right:
        st.subheader("Indicators")
        ind = A["indicators"]
        if ind:
            tbl = pd.DataFrame({"Indicator": ["Close", "EMA 9 / 21 / 50", "RSI (14)", "MACD / signal / hist",
                                              "Bollinger low / mid / high", "VWAP", "ATR (% of price)", "ADX",
                                              "Volume vs 20-bar avg", "Money flow (CMF)"],
                                "Value": [fmt_price(ind["close"]),
                                          f"{ind['ema9']:.2f} / {ind['ema21']:.2f} / {ind['ema50']:.2f}",
                                          f"{ind['rsi']:.1f}",
                                          f"{ind['macd']:.3f} / {ind['macd_signal']:.3f} / {ind['macd_hist']:+.3f}",
                                          f"{ind['bb_lower']:.2f} / {ind['bb_mid']:.2f} / {ind['bb_upper']:.2f}",
                                          f"{ind['vwap']:.2f}" if ind["vwap"] else "N/A",
                                          f"{ind['atr']:.3f} ({ind['atr_pct']:.2f}%)", f"{ind['adx']:.1f}",
                                          f"{ind['vol_ratio']:.2f}×" if ind["vol_ratio"] == ind["vol_ratio"] else "N/A",
                                          f"{ind['cmf']:+.2f}" if ind["cmf"] == ind["cmf"] else "N/A"]})
            st.dataframe(tbl, hide_index=True, width="stretch")
        vt = pd.DataFrame({"Indicator group": list(A["votes"].keys()),
                           "Vote": ["▲ bullish" if v == 1 else "▼ bearish" if v == -1 else "• neutral"
                                    for v in A["votes"].values()]})
        st.dataframe(vt, hide_index=True, width="stretch")

    with st.expander("⚠️ Risk warnings", expanded=True):
        for w in A["warnings"]:
            st.markdown(f"- {w}")

    st.subheader("Explanation")
    if st.button("📝 Explain this signal"):
        with st.spinner("Writing explanation…"):
            text, who = explain(A) if use_claude else (template_explanation(A), "built-in template")
        st.info(text)
        st.caption(f"Written by: {who}. Numbers come from the code above, not from the language model.")

    with st.expander("Plain-text report"):
        st.code(report_text(A), language="text")

    st.divider()
    b1, b2 = st.columns([1, 3])
    can_trade = real and A["signal"] in ("BUY", "SELL") and not acct["daily_limit_hit"]
    if b1.button("➕ Open PAPER trade", disabled=not can_trade, type="primary"):
        ok, msg = pt.open_paper_trade(A, S, signal_id)
        (st.success if ok else st.error)(msg)
        if ok:
            st.rerun()
    if not real:
        b2.caption("Paper trades are disabled for synthetic demo data.")
    elif acct["daily_limit_hit"]:
        b2.error("Daily loss limit reached — no new entries today.")
    elif A["signal"] == "HOLD":
        b2.caption("HOLD — there is nothing to trade. The bot never forces a trade.")

# =============================================================== CHART
with tab_chart:
    d = A["frame"]
    n_show = st.slider("Bars to show", 60, min(600, len(d)), min(160, len(d)))
    x = d.iloc[-n_show:]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.5, 0.12, 0.17, 0.21])
    fig.add_trace(go.Candlestick(x=x.index, open=x["open"], high=x["high"], low=x["low"], close=x["close"],
                                 name="Price", increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), 1, 1)
    for col, color in [("ema9", "#2563eb"), ("ema21", "#f59e0b"), ("ema50", "#7c3aed"), ("vwap", "#0891b2")]:
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name=col.upper(), line=dict(width=1.2, color=color)), 1, 1)
    for col in ("bb_upper", "bb_lower"):
        fig.add_trace(go.Scatter(x=x.index, y=x[col], name="Bollinger", showlegend=(col == "bb_upper"),
                                 line=dict(width=1, color="rgba(120,120,120,.6)", dash="dot")), 1, 1)
    if A["plan"]:
        for lab, val, col in [("Entry", A["plan"]["entry"], "#2563eb"), ("Stop", A["plan"]["stop"], "#dc2626"),
                              ("Target", A["plan"]["target"], "#16a34a")]:
            fig.add_hline(y=val, line=dict(color=col, dash="dash", width=1), annotation_text=lab, row=1, col=1)
    for lab, val in [("Support", A["support"]), ("Resistance", A["resistance"])]:
        if val:
            fig.add_hline(y=val, line=dict(color="gray", dash="longdash", width=1), annotation_text=lab, row=1, col=1)
    fig.add_trace(go.Bar(x=x.index, y=x["volume"], name="Volume", marker_color="rgba(100,116,139,.6)"), 2, 1)
    fig.add_trace(go.Scatter(x=x.index, y=x["rsi"], name="RSI", line=dict(color="#7c3aed", width=1.3)), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color="gray", dash="dot", width=1), row=3, col=1)
    fig.add_trace(go.Bar(x=x.index, y=x["macd_hist"], name="MACD hist",
                         marker_color=np.where(x["macd_hist"] >= 0, "#16a34a", "#dc2626")), 4, 1)
    fig.add_trace(go.Scatter(x=x.index, y=x["macd"], name="MACD", line=dict(color="#2563eb", width=1)), 4, 1)
    fig.add_trace(go.Scatter(x=x.index, y=x["macd_signal"], name="Signal", line=dict(color="#f59e0b", width=1)), 4, 1)
    fig.update_layout(height=820, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.03))
    st.plotly_chart(fig, width="stretch")
    st.caption("Intraday charts show gaps overnight/weekends (markets are closed).")

# =============================================================== BACKTEST
with tab_bt:
    st.subheader("Backtest with costs, slippage and walk-forward ML")
    st.markdown(
        "Replays the exact same rules over history. Signals are decided at a bar's close and filled at the **next open**; "
        "commission and slippage are charged; if stop and target hit in the same bar the **stop** is assumed first. "
        "With the ML gate on, the model is **retrained as time moves forward and only scores bars it has never seen** "
        "(walk-forward, with a purge gap so no future labels leak in).")
    if st.button("▶️ Run backtest", type="primary"):
        with st.spinner("Running… (walk-forward ML can take a minute)"):
            d_bt = add_indicators(market.df)
            pl = ps = None
            if S.use_ml_gate:
                pl, ps = walk_forward_scores(d_bt, S)
            sig_bt = generate_signals(d_bt, S, pl, ps)
            st.session_state["bt"] = (run_backtest(d_bt, sig_bt, S, interval), d_bt, market.symbol, interval)
    bt = st.session_state.get("bt")
    if bt:
        res, d_bt, bt_sym, bt_int = bt
        mt = res.metrics
        if (bt_sym, bt_int) != (market.symbol, interval):
            st.warning(f"Showing a previous run for {bt_sym} ({bt_int}). Press Run to refresh.")
        k = st.columns(5)
        k[0].metric("Strategy return", pct(mt["total_return_pct"], 2))
        k[1].metric("Buy & hold", pct(mt["buy_hold_pct"], 2))
        k[2].metric("Win rate", pct(mt["win_rate_pct"]))
        k[3].metric("Profit factor", f"{mt['profit_factor']:.2f}" if np.isfinite(mt["profit_factor"]) else "∞")
        k[4].metric("Expectancy", f"{mt['expectancy_r']:+.2f} R")
        k = st.columns(5)
        k[0].metric("Max drawdown", pct(mt["max_drawdown_pct"], 2))
        k[1].metric("Sharpe (rough)", f"{mt['sharpe']:.2f}")
        k[2].metric("Trades", mt["n_trades"])
        k[3].metric("Time in market", pct(mt["exposure_pct"], 0))
        k[4].metric("Total fees paid", f"{mt['total_fees']:,.0f}")
        for w in mt["warnings"]:
            st.warning(w)
        if market.source == "synthetic":
            st.error("These results come from SYNTHETIC random data and prove nothing about real markets.")

        eq = res.equity
        bh = S.initial_capital * d_bt["close"] / d_bt["close"].iloc[0]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Strategy equity", line=dict(width=2, color="#2563eb")))
        fig.add_trace(go.Scatter(x=bh.index, y=bh, name="Buy & hold", line=dict(width=1.2, color="gray", dash="dot")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")

        t = res.trades
        if len(t):
            cut = d_bt.index[int(len(d_bt) * 0.7)]
            recent = t[t["entry_time"] >= cut]
            rows = []
            for lab, tt in (("Full period", t), ("Most recent 30% of bars", recent)):
                if len(tt):
                    gl = -tt.loc[tt["pnl"] <= 0, "pnl"].sum()
                    rows.append({"Period": lab, "Trades": len(tt),
                                 "Win rate": f"{100 * (tt['pnl'] > 0).mean():.0f}%",
                                 "Expectancy (R)": f"{tt['r_multiple'].mean():+.2f}",
                                 "Profit factor": f"{tt.loc[tt['pnl'] > 0, 'pnl'].sum() / gl:.2f}" if gl > 0 else "∞",
                                 "Net P&L": f"{tt['pnl'].sum():,.0f}"})
            st.markdown("**Consistency check** — a strategy that only works in one slice of history is suspect:")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.markdown("**Trades**")
            st.dataframe(t.round(4), hide_index=True, width="stretch")
        st.caption("If you keep adjusting sliders until the backtest looks good, you are fitting the past "
                   "(overfitting). Good past results never guarantee future results.")

# =============================================================== PAPER TRADING
with tab_paper:
    st.subheader("Paper trading account (simulated)")
    k = st.columns(6)
    k[0].metric("Balance", f"{acct['balance']:,.2f}")
    k[1].metric("Realised P&L", f"{acct['realized_pnl']:+,.2f}", pct(acct["return_pct"], 2))
    k[2].metric("Win rate", pct(acct["win_rate_pct"], 0))
    k[3].metric("Closed trades", acct["n_closed"])
    k[4].metric("Today's P&L", f"{acct['pnl_today']:+,.2f}")
    k[5].metric("Daily limit", "HIT — no new trades" if acct["daily_limit_hit"] else "OK",
                help=f"New entries stop at -{S.max_daily_loss:.0%} for the day.")
    open_t, closed_t = db.get_trades("OPEN"), db.get_trades("CLOSED")
    st.markdown("**Open position**")
    st.dataframe(open_t, hide_index=True, width="stretch") if len(open_t) else st.caption("None.")
    st.markdown("**Trading history**")
    if len(closed_t):
        st.dataframe(closed_t, hide_index=True, width="stretch")
        cum = closed_t.sort_values("id")["pnl"].cumsum() + acct["initial"]
        st.line_chart(pd.DataFrame({"Balance": cum.values}))
    else:
        st.caption("No closed trades yet. Open a paper trade from a BUY/SELL signal on the Dashboard; it is "
                   "checked against new bars each time you open or refresh the app.")
    with st.expander("Reset paper account"):
        new_cap = st.number_input("New starting balance", 1000.0, 1e9, float(acct["initial"]), 1000.0)
        if st.checkbox("I understand this deletes all paper trades") and st.button("Reset account"):
            db.reset_paper_account(new_cap)
            st.rerun()

# =============================================================== SIGNAL LOG
with tab_log:
    st.subheader("Every prediction, and how it turned out")
    st.caption("Each analysis of real data is saved automatically (one row per bar). Outcomes are filled in "
               "when later bars show whether the target or stop was reached.")
    if st.button("🔎 Check outcomes now") and real:
        n = pt.resolve_signals(market.df, S, market.symbol, interval)
        st.success(f"{n} prediction(s) resolved.")
    sc = pt.prediction_scorecard()
    if sc["n"]:
        k = st.columns(3)
        k[0].metric("Resolved BUY/SELL calls", sc["n"])
        k[1].metric("Hit target first", pct(sc["win_rate_pct"], 0))
        k[2].metric("Average result", f"{sc['avg_r']:+.2f} R")
        if sc["n"] < 30:
            st.caption("Fewer than 30 resolved calls — too few to judge the model.")
    logs = db.get_signals(limit=500)
    if len(logs):
        show = logs.drop(columns=["reasons"]).rename(columns={"ml_long": "ml_long_score", "ml_short": "ml_short_score"})
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("⬇️ Download log (CSV)", logs.to_csv(index=False).encode(), "signal_log.csv", "text/csv")
    else:
        st.caption("No predictions logged yet (demo data is never logged).")

# =============================================================== AUTOMATION
with tab_bot:
    from config import LOG_PATH, STOP_FILE, WATCHLIST_PATH
    st.subheader("Automation bot (paper mode)")
    st.caption("The bot runs separately: double-click `run_bot.bat` (or `python bot.py`). This tab only shows its status.")
    hb = db.get_kv("bot_heartbeat")
    alive = False
    if hb:
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(hb).tz_convert("UTC")).total_seconds()
        alive = age < 900
    halted = db.get_kv("bot_halt") == "1"
    k = st.columns(3)
    k[0].metric("Bot", "RUNNING" if alive else "not running", help=f"Last heartbeat: {hb or 'never'}")
    k[1].metric("Entries", "HALTED" if halted else "allowed", help=db.get_kv("bot_halt_reason") or "")
    k[2].metric("Open positions", acct["n_open"])
    c1, c2 = st.columns(2)
    if halted:
        if c1.button("▶️ Resume new entries"):
            db.set_kv("bot_halt", "0"); st.rerun()
    elif c1.button("⏸️ Halt new entries (exits still managed)"):
        db.set_kv("bot_halt", "1"); db.set_kv("bot_halt_reason", "halted manually from dashboard"); st.rerun()
    if c2.button("🛑 Create STOP file (bot exits)"):
        STOP_FILE.write_text("stop"); st.warning("STOP file created. Delete it before starting the bot again.")
    if STOP_FILE.exists():
        st.error("A STOP file exists - the bot will not run until you delete it.")
    with st.expander("Watchlist (watchlist.json)"):
        st.code(WATCHLIST_PATH.read_text(encoding="utf-8") if WATCHLIST_PATH.exists() else "missing", language="json")
    with st.expander("Recent bot log", expanded=True):
        if LOG_PATH.exists():
            st.code("\n".join(LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]), language="text")
        else:
            st.caption("No log yet.")
