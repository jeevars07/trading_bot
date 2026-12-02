"""
config.py - every adjustable setting lives here.

Change numbers here (or in the dashboard sidebar) instead of hunting through code.
The risk limits are enforced in code (risk.py), not left to an AI model.
"""
import os
from dataclasses import dataclass, asdict
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()  # reads the .env file (where your optional Claude API key lives)
except ImportError:  # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "trading_bot.db"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TRADING_MODE = os.getenv("TRADING_MODE", "paper").strip().lower()   # only "paper" is supported
WATCHLIST_PATH = BASE_DIR / "watchlist.json"
STOP_FILE = BASE_DIR / "STOP"            # create this empty file to stop the bot
LOG_PATH = BASE_DIR / "bot.log"

# Bars per year, used only to scale the Sharpe ratio in backtests.
BARS_PER_YEAR = {"1d": 252, "1h": 252 * 7, "30m": 252 * 13, "15m": 252 * 25, "5m": 252 * 75}

# How long one bar lasts, used to decide whether the newest bar is still forming.
INTERVAL_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "1d": 1440}

# Yahoo Finance only keeps limited intraday history.
MAX_PERIOD_FOR_INTERVAL = {"5m": "60d", "15m": "60d", "30m": "60d", "1h": "730d", "1d": "max"}


@dataclass
class Settings:
    # ---- account & risk (hard rules) -----------------------------------
    initial_capital: float = 100_000.0   # paper-trading starting balance
    risk_per_trade: float = 0.01         # NEVER risk more than 1% of capital per trade
    max_daily_loss: float = 0.02         # stop new entries after -2% in a day
    max_leverage: float = 1.0            # position value may not exceed capital x this
    max_open_positions: int = 1          # automation bot raises this via watchlist.json
    max_total_risk: float = 0.03         # all open trades together risk at most 3% of capital
    allow_fractional: bool = True        # False = whole units only (shares/lots)

    # ---- trade plan -----------------------------------------------------
    atr_stop_mult: float = 1.5           # stop distance = 1.5 x ATR
    rr_target: float = 2.0               # target distance = rr x stop distance (min 1:2)
    max_hold_bars: int = 20              # time-exit if neither stop nor target hit

    # ---- signal rules -----------------------------------------------------
    min_votes: int = 5                   # of 7 indicator groups must agree
    max_opposing_votes: int = 1
    adx_min: float = 20.0                # below this the market is "sideways" -> HOLD
    rsi_overbought: float = 75.0         # no new BUY above this
    rsi_oversold: float = 25.0           # no new SELL below this
    max_atr_pct: float = 8.0             # skip when volatility is extreme (ATR as % of price)

    # ---- machine learning gate ---------------------------------------------
    use_ml_gate: bool = True
    ml_model: str = "random_forest"      # random_forest | logistic | xgboost
    ml_margin: float = 0.03              # score must beat break-even (1/(1+RR)) by this much
    ml_min_train_bars: int = 400
    retrain_every: int = 100             # walk-forward: retrain every N bars

    # ---- realistic costs ------------------------------------------------------
    commission_pct: float = 0.0005       # 0.05% per side
    slippage_pct: float = 0.0005         # 0.05% adverse fill per side

    # ---- behaviour --------------------------------------------------------------
    flat_at_session_end: bool = True     # intraday only: close before the day ends
    long_only: bool = False              # True = never generate SELL (e.g. cash equity)

    def to_dict(self):
        return asdict(self)

    @property
    def breakeven_prob(self) -> float:
        """Win rate needed to break even at the chosen reward:risk (before costs)."""
        return 1.0 / (1.0 + self.rr_target)
