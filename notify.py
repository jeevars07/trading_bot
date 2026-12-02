"""
notify.py - logging plus optional Telegram alerts (uses only the standard library).

Setup (optional): create a Telegram bot with @BotFather, put TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID in your .env file. Without them, messages go to the console and bot.log only.
"""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from logging.handlers import RotatingFileHandler

from config import LOG_PATH, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

_logger = logging.getLogger("tradingbot")
if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    _logger.addHandler(fh)
    _logger.addHandler(sh)


def log(msg: str, level: str = "info"):
    getattr(_logger, level, _logger.info)(msg)


def alert(msg: str, level: str = "info"):
    """Log it, and push it to Telegram if configured. Never raises."""
    log(msg, level)
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": f"[paper bot] {msg}"}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage", data=data)
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as exc:  # alerts must never crash the bot
        log(f"Telegram alert failed: {type(exc).__name__}", "warning")
