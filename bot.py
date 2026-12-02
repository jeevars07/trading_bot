"""
bot.py - the unattended automation runner (PAPER trading).

    python bot.py            run forever (Ctrl+C or a file named STOP stops it)
    python bot.py --once     run a single cycle and exit (handy for testing)

Every cycle, for each symbol in watchlist.json, the bot:
  1. downloads fresh data and manages open paper trades (stop / target / time exits),
  2. checks whether a NEW completed bar has arrived (each bar is analysed once),
  3. runs the same analysis as the dashboard and logs the prediction,
  4. opens a paper trade only if every safety gate passes.

Safety gates (all enforced in code):
  * market must be open (per exchange hours) before a NEW entry
  * not halted (manual halt, drawdown halt, repeated errors) and no blackout date
  * daily loss limit, max open positions, max total risk, one trade per symbol
  * entry price must still be close to the signal price
Exits are always managed, even when halted.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, time as dtime, timezone
from zoneinfo import ZoneInfo

import database as db
import notify
import paper_trader as pt
from analyzer import analyze
from broker import get_broker
from config import STOP_FILE, TRADING_MODE, WATCHLIST_PATH, Settings
from data_feed import fetch_yahoo
from indicators import add_indicators
from ml_model import train_latest

DEFAULTS = {
    "mode": "paper", "poll_seconds": 300, "symbols": [], "blackout_dates": [],
    "max_open_positions": 3, "max_drawdown_halt": 0.10, "max_consecutive_error_cycles": 5,
    "settings": {},   # any Settings field, e.g. {"use_ml_gate": false, "min_votes": 5}
}

MARKETS = {  # name: (timezone, open, close) ; None = trades around the clock
    "NSE": ("Asia/Kolkata", dtime(9, 15), dtime(15, 30)),
    "BSE": ("Asia/Kolkata", dtime(9, 15), dtime(15, 30)),
    "US": ("America/New_York", dtime(9, 30), dtime(16, 0)),
    "24x7": None,
}


def load_config(path=WATCHLIST_PATH) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(json.loads(open(path, encoding="utf-8").read()))
    return cfg


def is_market_open(market: str, now_utc: datetime) -> bool:
    spec = MARKETS.get(market)
    if spec is None:
        return market in MARKETS or market == "24x7"
    tz, o, c = spec
    local = now_utc.astimezone(ZoneInfo(tz))
    return local.weekday() < 5 and o <= local.time() < c


class Bot:
    def __init__(self, cfg: dict, fetch=fetch_yahoo, now_fn=None):
        self.cfg = cfg
        self.fetch = fetch
        self.now = now_fn or (lambda: datetime.now(timezone.utc))
        self.settings = Settings(**{**cfg["settings"], "max_open_positions": cfg["max_open_positions"]})
        self.broker = get_broker(cfg["mode"], self.settings)   # refuses anything but paper
        self.models: dict = {}
        self.said: set = set()
        self.error_cycles = 0
        db.init_db(self.settings.initial_capital)

    # ------------------------------------------------------------------ halting
    def halted(self) -> str | None:
        return db.get_kv("bot_halt_reason") if db.get_kv("bot_halt") == "1" else None

    def halt(self, reason: str):
        db.set_kv("bot_halt", "1")
        db.set_kv("bot_halt_reason", reason)
        notify.alert(f"HALTED: {reason}. Open positions are still managed; no new entries until resumed.",
                     "warning")

    def check_drawdown(self):
        closed = db.get_trades("CLOSED")
        if closed.empty:
            return
        eq = db.get_initial_capital() + closed.sort_values("id")["pnl"].cumsum()
        peak = max(db.get_initial_capital(), float(eq.max()))
        dd = (peak - float(eq.iloc[-1])) / peak
        if dd >= self.cfg["max_drawdown_halt"] and not self.halted():
            self.halt(f"drawdown {dd:.1%} reached the {self.cfg['max_drawdown_halt']:.0%} limit")

    # ------------------------------------------------------------------ helpers
    def _once(self, key: str, msg: str, push: bool = False):
        if key not in self.said:
            self.said.add(key)
            (notify.alert if push else notify.log)(msg)

    def _bundle(self, market, sym, itv):
        if not self.settings.use_ml_gate:
            return None
        cached = self.models.get((sym, itv))
        n = len(market.df)
        if cached is None or n - cached[1] >= 20:          # retrain after ~20 new bars
            notify.log(f"{sym}: training {self.settings.ml_model} on {n} bars…")
            self.models[(sym, itv)] = (train_latest(add_indicators(market.df), self.settings), n)
        return self.models[(sym, itv)][0]

    def entry_block(self, market_name: str, acct: dict) -> str | None:
        if reason := self.halted():
            return f"bot halted: {reason}"
        if not is_market_open(market_name, self.now()):
            return "market closed"
        if acct["daily_limit_hit"]:
            return "daily loss limit reached"
        return None

    # ------------------------------------------------------------------ one symbol
    def process(self, item: dict):
        sym, itv, mk = item["symbol"], item.get("interval", "1d"), item.get("market", "24x7")
        md = self.fetch(sym, itv)
        for msg in self.broker.manage_exits(md.df, sym, itv):
            notify.alert(msg)
        pt.resolve_signals(md.df, self.settings, sym, itv)

        key, last_bar = f"last_bar:{sym}:{itv}", str(md.df.index[-1])
        if db.get_kv(key) == last_bar:
            return
        acct = self.broker.account()
        today = self.now().astimezone(ZoneInfo(MARKETS[mk][0] if MARKETS.get(mk) else "UTC")).date().isoformat()
        a = analyze(md, self.settings, self._bundle(md, sym, itv), acct["balance"],
                    news_block=today in self.cfg["blackout_dates"])
        sid = db.log_signal(a)
        notify.log(f"{sym} {itv} bar {last_bar[:16]}: {a['signal']}")

        if a["signal"] in ("BUY", "SELL"):
            block = self.entry_block(mk, acct)
            if block == "market closed":                 # keep the bar pending; retry when open
                self._once(f"closed:{sym}:{last_bar}", f"{sym}: {a['signal']} signal waiting for the market to open.")
                return
            if block:
                notify.alert(f"{sym}: {a['signal']} signal NOT taken ({block})")
            else:
                ok, msg = self.broker.open(a, sid, md.latest_price)
                notify.alert(msg if ok else f"{sym}: {a['signal']} signal NOT taken ({msg})")
        db.set_kv(key, last_bar)

    # ------------------------------------------------------------------ one cycle
    def run_cycle(self):
        failures = 0
        for item in self.cfg["symbols"]:
            try:
                self.process(item)
            except Exception as exc:
                failures += 1
                notify.log(f"{item['symbol']}: {type(exc).__name__}: {str(exc)[:200]}", "error")
        self.error_cycles = self.error_cycles + 1 if (self.cfg["symbols"] and failures == len(self.cfg["symbols"])) else 0
        if self.error_cycles >= self.cfg["max_consecutive_error_cycles"] and not self.halted():
            self.halt(f"{self.error_cycles} consecutive cycles failed (data feed/network?)")
        self.check_drawdown()
        db.set_kv("bot_heartbeat", self.now().isoformat(timespec="seconds"))

    def run_forever(self):
        notify.alert(f"Bot started in {self.broker.name.upper()} mode, watching "
                     f"{', '.join(i['symbol'] for i in self.cfg['symbols'])}.")
        try:
            while not STOP_FILE.exists():
                self.run_cycle()
                for _ in range(int(self.cfg["poll_seconds"])):       # sleep, but wake for STOP
                    if STOP_FILE.exists():
                        break
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        notify.alert("Bot stopped. Open paper positions remain in the database.")


def main():
    ap = argparse.ArgumentParser(description="Paper-trading automation bot")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    args = ap.parse_args()
    cfg = load_config()
    if TRADING_MODE != "paper" or cfg["mode"] != "paper":
        raise SystemExit("Refusing to start: only paper mode is supported. Live trading needs your explicit "
                         "authorisation and a broker adapter (see README).")
    bot = Bot(cfg)
    if STOP_FILE.exists():
        raise SystemExit("A file named STOP exists - delete it to start the bot.")
    bot.run_cycle() if args.once else bot.run_forever()


if __name__ == "__main__":
    main()
