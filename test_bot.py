"""
test_bot.py - tests the automation runner with fake (synthetic) data and a throw-away database.
Run:  python test_bot.py
"""
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")
import database as db  # noqa: E402

db.DB_PATH = Path(tempfile.mkdtemp()) / "bot_test.db"

import bot as botmod  # noqa: E402
from data_feed import MarketData, make_synthetic_data  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


full = make_synthetic_data(1500, seed=7).df
state = {"cut": 1311, "now": datetime(2026, 11, 22, 4, 30, tzinfo=timezone.utc)}  # Sunday


def fake_fetch(symbol, interval):
    df = full.iloc[:state["cut"]]
    return MarketData(df=df, latest_price=float(df["close"].iloc[-1]), latest_time=df.index[-1],
                      source="yahoo", symbol=symbol, interval=interval, warnings=[])


cfg = {**botmod.DEFAULTS, "symbols": [{"symbol": "TEST.NS", "interval": "1d", "market": "NSE"}],
       "settings": {"use_ml_gate": False}}
b = botmod.Bot(cfg, fetch=fake_fetch, now_fn=lambda: state["now"])

# market-hours logic (NSE = 09:15-15:30 IST, Mon-Fri)
mon = lambda h, m: datetime(2026, 11, 23, h, m, tzinfo=timezone.utc)
check("NSE open at 10:00 IST Monday", botmod.is_market_open("NSE", mon(4, 30)))
check("NSE closed at 16:00 IST Monday", not botmod.is_market_open("NSE", mon(10, 30)))
check("NSE closed on Sunday", not botmod.is_market_open("NSE", state["now"]))
check("24x7 market always open", botmod.is_market_open("24x7", state["now"]))
check("Unknown market name is treated as closed (safe)", not botmod.is_market_open("MARS", mon(4, 30)))

# 1) signal arrives while the market is closed -> logged, NOT traded, kept pending
b.run_cycle()
sigs, trades = db.get_signals(), db.get_trades()
check("Signal is logged", len(sigs) == 1 and sigs["signal"].iloc[0] == "BUY", f"({sigs['signal'].tolist()})")
check("No trade while market is closed", len(trades) == 0)
check("Bar stays pending for retry", db.get_kv("last_bar:TEST.NS:1d") is None)

# 2) market opens -> the pending signal is taken
state["now"] = datetime(2026, 11, 23, 4, 30, tzinfo=timezone.utc)
b.run_cycle()
trades = db.get_trades()
check("Trade opens once the market is open", len(trades) == 1 and trades["status"].iloc[0] == "OPEN")
check("Bar is now marked processed", db.get_kv("last_bar:TEST.NS:1d") is not None)

# 3) same bar again -> nothing duplicated
b.run_cycle()
check("No duplicate signal/trade on the same bar", len(db.get_signals()) == 1 and len(db.get_trades()) == 1)

# 4) time passes -> open trade is managed (stop / target / time exit)
state["cut"] = 1400
b.run_cycle()
check("Open trade is closed by later bars", (db.get_trades("OPEN").empty) and len(db.get_trades("CLOSED")) >= 1,
      f"({db.get_trades('CLOSED')['exit_reason'].tolist()})")
check("Heartbeat written", db.get_kv("bot_heartbeat") is not None)

# 5) halting blocks new entries but not exits
b.halt("test halt")
acct = b.broker.account()
check("Halt blocks entries", b.entry_block("NSE", acct) is not None and "halted" in b.entry_block("NSE", acct))
db.set_kv("bot_halt", "0")
check("Resume clears the block", b.entry_block("NSE", acct) is None)

# 6) live mode is refused
try:
    botmod.Bot({**cfg, "mode": "live"}, fetch=fake_fetch)
    check("Live mode refused", False)
except NotImplementedError:
    check("Live mode refused", True)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
