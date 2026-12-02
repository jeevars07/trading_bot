# AI Quant Trading Bot — Paper Trading Edition

A Python program that analyses a market, produces a **BUY / SELL / HOLD** signal with entry, stop-loss,
target, position size and a plain-English reason, tests the idea on history, and tracks simulated
("paper") trades in a dashboard.

> **Paper trading only.** This program contains no broker connection and cannot place real orders.
> It is educational software, not financial advice. No strategy is guaranteed to make money.

---

## 1. One-time setup on Windows 11

### Step 1 — Install Python
1. Go to <https://www.python.org/downloads/> and download **Python 3.12** (3.11 or 3.13 also work).
2. Run the installer. **Tick "Add python.exe to PATH"** on the first screen, then click *Install Now*.
3. Open **Terminal** (Start menu → type "Terminal") and check:
   ```
   py --version
   ```
   You should see something like `Python 3.12.x`.

### Step 2 — Put the project in a folder
Copy the `trading_bot` folder somewhere simple, e.g. `C:\Users\YourName\trading_bot`.
In Terminal, go into it:
```
cd C:\Users\YourName\trading_bot
```

### Step 3 — Create a virtual environment (a private box for this project's libraries)
```
py -m venv venv
venv\Scripts\activate
```
Your prompt now starts with `(venv)`. If PowerShell says *"running scripts is disabled"*, run this once and
try again, or simply use **Command Prompt** instead of PowerShell:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Step 4 — Install the libraries
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This downloads pandas, scikit-learn, Streamlit, yfinance and the rest. It takes a few minutes.
(Optional extra model: `pip install xgboost`.)

### Step 5 — (Optional) add a Claude API key for AI explanations
1. Copy `.env.example` to a new file named `.env` (in File Explorer, or `copy .env.example .env`).
2. Open `.env` in Notepad and paste your key after `ANTHROPIC_API_KEY=`. Keys come from <https://console.anthropic.com/>.
3. Skip this step if you like — the dashboard then uses a built-in explanation. The signal itself never depends on Claude.

### Step 6 — Check everything works
```
python selftest.py
```
You should see `18/18 + 16 checks passed`. (This uses fake data and a temporary database.)

### Step 7 — Start the dashboard
```
streamlit run app.py
```
Your browser opens at <http://localhost:8501>. Next time you can just double-click **`run_dashboard.bat`**.
Press `Ctrl+C` in the terminal to stop it.

**Try it safely first:** in the sidebar choose **Demo (synthetic, offline)** — fake prices, for learning the screens.
Then switch to **Yahoo Finance (real)** and enter a symbol such as `RELIANCE.NS`, `^NSEI`, `AAPL`, `BTC-USD`, `EURUSD=X`.

Command-line alternative (prints the text report):
```
python analyze.py RELIANCE.NS
python analyze.py AAPL --interval 1h
python analyze.py --demo
```

---

## 1b. Automation bot (runs by itself, paper money)

`bot.py` watches the symbols in `watchlist.json`, checks every few minutes for a newly completed bar, runs the
same analysis as the dashboard, logs every prediction, and opens/closes **paper** trades automatically.

```
python bot.py --once     # one test cycle, then exit
python bot.py            # run continuously (or double-click run_bot.bat)
```
Stop it with Ctrl+C, or create an empty file named `STOP` in the folder (delete it before the next start).

**Edit `watchlist.json`** to choose symbols. `market` is `NSE`, `BSE`, `US` or `24x7` (crypto/forex) and controls trading hours;
new entries are only taken while that market is open (a signal that appears after hours waits for the open).
`blackout_dates` (e.g. `["2026-12-05"]`) pauses new entries on news days. `settings` overrides any value in `config.py`.

**Safety gates the bot enforces in code:** market hours, 1% risk per trade, 2% daily loss limit, max open positions (default 3),
max 3% total open risk, one trade per symbol, no averaging down, skip if price ran away from the signal, auto-halt at
10% drawdown or after 5 failed data cycles. When halted, exits are still managed. The dashboard's **Automation** tab shows
status and lets you halt/resume.

**Keep it running on Windows 11:** open *Task Scheduler* -> *Create Basic Task* -> trigger *At log on* -> action *Start a program*
-> program `C:\\path\\to\\trading_bot\\run_bot.bat`. The PC must be on and online; if it sleeps, the bot pauses and resumes safely
(each bar is processed once, and state lives in the database). Optional phone alerts: fill the Telegram lines in `.env`.

**Live trading is deliberately not included.** `broker.py` refuses any mode except paper. Turning this into a real-money bot
requires your explicit authorisation, a broker/API choice (Zerodha Kite, Angel One, Alpaca, IBKR...), and an adapter written and reviewed
for your account. Run paper mode for several months and judge the Signal log scorecard first. Exits are checked only when the bot polls
(candle-close strategy), so a real broker would need server-side stop orders.

---

## 2. What each file does

| File | Purpose |
|---|---|
| `config.py` | Every setting in one place: risk limits (1% per trade, 2% daily loss), stop/target multiples, costs. Also reads your `.env`. |
| `data_feed.py` | Downloads price history (OHLCV) from Yahoo Finance. Marks the newest bar as incomplete if it is still forming. Also has a clearly-labelled **fake** data generator used only for demos/tests. |
| `indicators.py` | Calculates EMA 9/21/50, RSI(14), MACD, Bollinger Bands, ATR, ADX, VWAP, volume ratio, money flow, support/resistance, market structure and candlestick patterns — with no look-ahead. Written in plain pandas, so no TA-Lib install headaches. |
| `strategy.py` | Turns indicators into 7 votes (trend, MACD, RSI, VWAP, volume, Bollinger, structure) and the BUY/SELL/HOLD rule. Builds the trade plan (entry, stop = 1.5×ATR, target = 2× the stop distance). Answers the "bullish? trending? buying pressure? breakout?" questions. |
| `ml_model.py` | Random Forest / Logistic Regression / XGBoost "second opinion". Learns whether a trade with this exact stop and target would have hit the target first. Includes **walk-forward** training with a purge gap so it never sees the future. |
| `risk.py` | Hard rules in plain code: position size from the stop distance (≤1% risk, costs included), leverage cap, 2% daily loss limit. |
| `backtest.py` | Replays the strategy on history with commission, slippage, gaps, next-bar-open fills, one position at a time, and the same risk rules. |
| `database.py` | SQLite storage (`trading_bot.db`): every prediction, paper trades, account. |
| `paper_trader.py` | The simulated account: opens/closes paper trades, enforces limits, fills in the outcome of past predictions. |
| `llm_explainer.py` | Asks Claude to explain a result in plain English. Claude only explains numbers the code already produced. |
| `analyzer.py` | Runs the full pipeline for one instrument and prints the report in the required format. |
| `app.py` | The Streamlit dashboard (5 tabs: Dashboard, Chart, Backtest, Paper trading, Signal log). |
| `analyze.py` | Command-line version of the analysis. |
| `bot.py` | The automation runner: loops over `watchlist.json`, market-hours and halt gates, drawdown/error auto-halt. |
| `broker.py` | Where trades are executed. `PaperBroker` only; `LiveBroker` is locked and refuses to start. |
| `notify.py` | Log file (`bot.log`) and optional Telegram alerts. |
| `watchlist.json`, `run_bot.bat` | Which symbols/markets to watch; double-click launcher. |
| `selftest.py`, `test_bot.py` | 18 + 16 automatic checks of the safety-critical logic and the runner. |
| `requirements.txt`, `.env.example`, `run_dashboard.bat` | Library list, template for your key, double-click launcher. |

---

## 3. How to read the dashboard

* **Signal box** — BUY, SELL or HOLD. **HOLD is the default**: it appears whenever evidence is thin, the
  market is sideways, volatility is extreme, the ML gate disagrees, or you tick the news box.
* **Entry / Stop / Target / Risk:Reward / Position size** — shown only when a trade is proposed. Entry is the
  last completed bar's close; you would act after that bar closes.
* **Model score** — the ML output for long and short. It is **not** a win probability. At 1:2 reward:risk a
  trade needs to win about 33% of the time just to break even *before costs*; the gate requires the score to clear that bar plus a margin.
* **Movement odds** — plain frequencies from history: how often price was higher 5 bars later in similar setups.
* **Paper trading tab** — balance, P&L, win rate, open trade, full history. Reset anytime.
* **Signal log tab** — every prediction ever made and whether it hit target, stop, or expired.

### Rules the code enforces (not Claude, not the ML model)
1. Max 1% of capital risked per trade (slider cannot go above 1%).
2. Stop opening new trades after a 2% daily loss.
3. Leverage cap (default 1×). No averaging down. One open position at a time.
4. Minimum reward:risk of 1:2.
5. BUY/SELL only when ≥5 of 7 indicator groups agree, ≤1 disagree, ADX shows a trend, RSI isn't extreme, and the ML gate approves.
6. Bot refuses to trade when it has no validated model, or when you flag a news event.

---

## 4. Honest limitations (please read)

* **Data:** Yahoo Finance is free but can be **delayed (~15 min on some exchanges)**, and intraday history is limited
  (about 60 days for 5/15/30-minute bars). Always confirm live prices with your broker.
* **Indicator "agreement" is not independence.** All 7 groups are derived from the same price series, so they are correlated.
* **The strategy is unproven.** Backtests are estimates, can overfit, and say nothing certain about the future.
  Treat <30 trades as meaningless; aim for 100+. If you keep changing sliders until the equity curve looks good, you are fitting the past.
* **News:** the bot cannot read the economic calendar. Use the sidebar news checkbox on event days (earnings, RBI/Fed meetings, budget).
* **Indices and forex** often have no volume on Yahoo, so volume signals switch off automatically.
* **Fractional units:** crypto/CFDs allow them; cash equities don't — tick *Whole units only* for shares.
* **Going live** is deliberately NOT included. If you ever want it, run paper trading for months first, review the Signal log
  scorecard, and add a broker connection only as a separate, explicit step with your own authorisation and small size.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `'py' is not recognized` | Re-run the Python installer, tick **Add python.exe to PATH**, reopen Terminal. |
| Activation blocked in PowerShell | Use Command Prompt, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| "No data returned" | Check the symbol (`.NS` for NSE, `.BO` for BSE), your internet, and that the market has history for that timeframe. |
| Intraday gives few bars | Yahoo limits intraday history; use `1h` or `1d` for more. |
| Claude explanation says "template" | Missing/invalid key in `.env`, or no internet. The app still works. |
| `ModuleNotFoundError` | The virtual environment isn't active — run `venv\Scripts\activate` first. |
