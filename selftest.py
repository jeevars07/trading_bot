"""
selftest.py - checks that the safety-critical parts behave. Run:  python selftest.py
Uses synthetic data and a temporary database (your real trading_bot.db is not touched).
"""
import dataclasses
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import database as db  # noqa: E402

db.DB_PATH = Path(tempfile.mkdtemp()) / "test.db"       # redirect to a throw-away database

import paper_trader as pt  # noqa: E402
from analyzer import analyze  # noqa: E402
from backtest import run_backtest  # noqa: E402
from config import Settings  # noqa: E402
from data_feed import make_synthetic_data  # noqa: E402
from indicators import add_indicators  # noqa: E402
from ml_model import triple_barrier, walk_forward_scores  # noqa: E402
from risk import daily_loss_limit_hit, position_size  # noqa: E402
from strategy import generate_signals  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


market = make_synthetic_data(1500, seed=7)
d = add_indicators(market.df)
S = Settings(use_ml_gate=False)

# 1 ---- no look-ahead: indicators on a truncated history equal the full-history values --------
k = 1000
d_cut = add_indicators(market.df.iloc[:k])
cols = ["ema50", "rsi", "macd_hist", "bb_pctb", "atr", "adx", "cmf", "vwap", "struct", "don_high20"]
same = all(np.isclose(d_cut[c].iloc[-1], d[c].iloc[k - 1], equal_nan=True) for c in cols)
check("Indicators use no future data", same)

# 2 ---- labels need future bars: the last H bars must be unlabeled --------------------------
lab = triple_barrier(d, 1, S)
check("Newest bars are never given an ML label", lab.iloc[-S.max_hold_bars:].isna().all())

# 3 ---- walk-forward scores only appear after the minimum training window ------------------
S_ml = Settings()
pl, ps = walk_forward_scores(d.iloc[:700], S_ml)
check("Walk-forward leaves early bars unscored", pl.iloc[:S_ml.ml_min_train_bars].isna().all() and pl.notna().any())

# 4 ---- position sizing: never more than 1% risk, never above leverage cap -------------------
rng = np.random.default_rng(1)
ok_risk = ok_lev = True
for _ in range(500):
    entry = rng.uniform(5, 5000)
    stop = entry * (1 - rng.uniform(0.002, 0.08))
    z = position_size(100_000, entry, stop, S)
    ok_risk &= z["risk_amount"] <= 100_000 * S.risk_per_trade * 1.0001
    ok_lev &= z["notional"] <= 100_000 * S.max_leverage * 1.0001
check("Position size never risks more than 1% of capital", ok_risk)
check("Position size respects the leverage cap", ok_lev)

# 5 ---- daily loss limit ---------------------------------------------------------------------
check("Daily loss limit trips at -2%", daily_loss_limit_hit(-2000, 100_000, S) and not daily_loss_limit_hit(-1999, 100_000, S))

# 6 ---- backtest invariants ---------------------------------------------------------------
sig = generate_signals(d, S)
res = run_backtest(d, sig, S, "1d")
t = res.trades
no_overlap = bool((t["entry_time"].iloc[1:].values >= t["exit_time"].iloc[:-1].values).all()) if len(t) > 1 else True
check("Backtest never holds two positions at once", no_overlap, f"({len(t)} trades)")
worst_r = t["r_multiple"].min() if len(t) else 0
check("Worst single trade is about -1R or better (gaps can add a little)", worst_r > -1.6, f"(worst {worst_r:.2f}R)")
check("Equity curve is finite", np.isfinite(res.equity).all())
check("Costs were charged", (t["fees"] > 0).all() if len(t) else True)

# 7 ---- signal rules: HOLD when ML gate is on but there is no model --------------------------
S_gate = Settings(use_ml_gate=True)
sig_gate = generate_signals(d, S_gate, None, None)
check("No ML model -> bot refuses to trade (HOLD)", (sig_gate["signal"] == 0).all())

# 8 ---- paper trading end-to-end ---------------------------------------------------------
db.init_db(100_000)
found = None
for cut in range(1400, 900, -3):   # leave 100+ later bars so the trade can resolve
    m = dataclasses.replace(market.__class__(**{**market.__dict__, "source": "yahoo", "symbol": "TEST.NS"}),
                            df=market.df.iloc[:cut])
    a = analyze(m, S, None, 100_000)
    if a["signal"] in ("BUY", "SELL"):
        found = (cut, a)
        break
check("Found a BUY/SELL example to paper-trade", found is not None)
if found:
    cut, a = found
    sid = db.log_signal(a)
    check("Prediction is logged", sid > 0 and db.log_signal(a) == sid, "(and not duplicated)")
    ok, msg = pt.open_paper_trade(a, S, sid)
    check("Paper trade opens", ok, msg[:60])
    ok2, msg2 = pt.open_paper_trade(a, S, sid)
    check("Second simultaneous trade is refused (no stacking)", not ok2)
    full = market.df.copy()
    pt.update_open_trades(full, S, "TEST.NS", "1d")
    closed = db.get_trades("CLOSED")
    check("Open trade is closed by later bars (stop/target/time)", len(closed) == 1,
          f"({closed['exit_reason'].iloc[0] if len(closed) else 'still open'})")
    n_res = pt.resolve_signals(full, S, "TEST.NS", "1d")
    check("Logged prediction outcome is recorded", n_res == 1 or len(db.get_signals(only_open=True)) == 0)
    synth, _ = a.copy(), None
    synth["source"] = "synthetic"
    check("Synthetic data cannot be paper-traded", not pt.open_paper_trade(synth, S)[0])

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
