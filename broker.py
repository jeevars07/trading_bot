"""
broker.py - the ONLY place where "doing a trade" happens.

PaperBroker  : simulated account in SQLite. This is all the bot uses.
LiveBroker   : intentionally NOT implemented. Real-money orders need (1) your explicit written
               go-ahead, (2) a chosen broker/API (e.g. Zerodha Kite, Angel One, Alpaca, IBKR),
               (3) months of paper results you have reviewed. Until then it refuses to run.
"""
from __future__ import annotations

import paper_trader as pt
from config import Settings


class PaperBroker:
    name = "paper"

    def __init__(self, settings: Settings):
        self.s = settings

    def account(self) -> dict:
        return pt.account_summary(self.s)

    def open(self, analysis: dict, signal_id: int | None, fill_price: float | None):
        return pt.open_paper_trade(analysis, self.s, signal_id, fill_price=fill_price)

    def manage_exits(self, df, symbol: str, interval: str) -> list[str]:
        return pt.update_open_trades(df, self.s, symbol, interval)


class LiveBroker:
    name = "live"

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "Live trading is not implemented in this project. Real orders require your explicit "
            "authorisation and a broker adapter written and reviewed for your account.")


def get_broker(mode: str, settings: Settings):
    if mode == "paper":
        return PaperBroker(settings)
    return LiveBroker()
