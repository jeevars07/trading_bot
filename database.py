"""
database.py - SQLite storage (one file: trading_bot.db, created automatically).

Tables
  signals : EVERY prediction the bot makes (BUY / SELL / HOLD) and, later, how it turned out
  trades  : paper trades (simulated - no real money)
  account : small key/value store (starting paper balance)
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

from config import DB_PATH, Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    bar_time TEXT NOT NULL,
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    signal TEXT NOT NULL,
    price REAL, entry REAL, stop REAL, target REAL, rr REAL,
    ml_long REAL, ml_short REAL,
    bull_votes INTEGER, bear_votes INTEGER,
    reasons TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN',
    outcome TEXT, resolved_at TEXT, r_multiple REAL, fwd_return REAL,
    UNIQUE(instrument, timeframe, bar_time)
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER,
    instrument TEXT NOT NULL, timeframe TEXT NOT NULL, direction TEXT NOT NULL,
    opened_at TEXT NOT NULL, opened_bar_time TEXT NOT NULL,
    qty REAL NOT NULL, entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
    risk_amount REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    closed_at TEXT, exit REAL, exit_reason TEXT, fees REAL, pnl REAL, r_multiple REAL
);
CREATE TABLE IF NOT EXISTS account (key TEXT PRIMARY KEY, value TEXT);
"""


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(initial_capital: float | None = None):
    with connect() as con:
        con.executescript(SCHEMA)
        row = con.execute("SELECT value FROM account WHERE key='initial_capital'").fetchone()
        if row is None:
            con.execute("INSERT INTO account(key, value) VALUES('initial_capital', ?)",
                        (str(initial_capital or Settings().initial_capital),))


def get_initial_capital() -> float:
    init_db()
    with connect() as con:
        return float(con.execute("SELECT value FROM account WHERE key='initial_capital'").fetchone()[0])


def set_initial_capital(value: float):
    init_db()
    with connect() as con:
        con.execute("REPLACE INTO account(key, value) VALUES('initial_capital', ?)", (str(float(value)),))


def reset_paper_account(initial_capital: float):
    """Deletes all paper trades and sets a fresh starting balance. Signal log is kept."""
    init_db()
    with connect() as con:
        con.execute("DELETE FROM trades")
    set_initial_capital(initial_capital)


# ----------------------------------------------------------------------------- signals
def log_signal(a: dict) -> int:
    """Store one prediction. The same bar is never logged twice for the same instrument."""
    init_db()
    plan = a.get("plan") or {}
    with connect() as con:
        con.execute(
            """INSERT OR IGNORE INTO signals
               (created_at, bar_time, instrument, timeframe, signal, price, entry, stop, target, rr,
                ml_long, ml_short, bull_votes, bear_votes, reasons)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (pd.Timestamp.now().isoformat(timespec="seconds"), a["bar_time"], a["instrument"],
             a["timeframe"], a["signal"], a["last_close"], plan.get("entry"), plan.get("stop"),
             plan.get("target"), plan.get("rr"), a.get("p_long"), a.get("p_short"),
             a["market"]["bull_votes"], a["market"]["bear_votes"], json.dumps(a["reasons"])))
        row = con.execute("SELECT id FROM signals WHERE instrument=? AND timeframe=? AND bar_time=?",
                          (a["instrument"], a["timeframe"], a["bar_time"])).fetchone()
        return int(row[0])


def get_signals(limit: int = 500, only_open: bool = False, instrument: str | None = None,
                timeframe: str | None = None) -> pd.DataFrame:
    init_db()
    q, params = "SELECT * FROM signals WHERE 1=1", []
    if only_open:
        q += " AND status='OPEN'"
    if instrument:
        q += " AND instrument=?"; params.append(instrument)
    if timeframe:
        q += " AND timeframe=?"; params.append(timeframe)
    q += " ORDER BY id DESC LIMIT ?"; params.append(limit)
    with connect() as con:
        return pd.read_sql_query(q, con, params=params)


def resolve_signal_row(sig_id: int, outcome: str, r_multiple: float | None, fwd_return: float | None):
    with connect() as con:
        con.execute("UPDATE signals SET status='RESOLVED', outcome=?, resolved_at=?, r_multiple=?, "
                    "fwd_return=? WHERE id=?",
                    (outcome, pd.Timestamp.now().isoformat(timespec="seconds"), r_multiple, fwd_return, sig_id))


# ----------------------------------------------------------------------------- trades
def insert_trade(t: dict) -> int:
    init_db()
    with connect() as con:
        cur = con.execute(
            """INSERT INTO trades (signal_id, instrument, timeframe, direction, opened_at, opened_bar_time,
                                   qty, entry, stop, target, risk_amount)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (t.get("signal_id"), t["instrument"], t["timeframe"], t["direction"],
             pd.Timestamp.now().isoformat(timespec="seconds"), t["opened_bar_time"], t["qty"],
             t["entry"], t["stop"], t["target"], t["risk_amount"]))
        return int(cur.lastrowid)


def get_trades(status: str | None = None) -> pd.DataFrame:
    init_db()
    q = "SELECT * FROM trades" + (" WHERE status=?" if status else "") + " ORDER BY id DESC"
    with connect() as con:
        return pd.read_sql_query(q, con, params=[status] if status else [])


def close_trade_row(trade_id: int, closed_at: str, exit_price: float, reason: str,
                    fees: float, pnl: float, r_multiple: float):
    with connect() as con:
        con.execute("UPDATE trades SET status='CLOSED', closed_at=?, exit=?, exit_reason=?, fees=?, "
                    "pnl=?, r_multiple=? WHERE id=?",
                    (closed_at, exit_price, reason, fees, pnl, r_multiple, trade_id))


# ----------------------------------------------------------------------------- bot state
def get_kv(key: str, default: str | None = None) -> str | None:
    init_db()
    with connect() as con:
        row = con.execute("SELECT value FROM account WHERE key=?", (key,)).fetchone()
        return row[0] if row else default


def set_kv(key: str, value: str):
    init_db()
    with connect() as con:
        con.execute("REPLACE INTO account(key, value) VALUES(?, ?)", (key, str(value)))
