"""
analyze.py - command-line version: prints the full text report for one instrument.

    python analyze.py RELIANCE.NS
    python analyze.py AAPL --interval 1h
    python analyze.py BTC-USD --no-ml
    python analyze.py --demo            (fake offline data, for testing only)
"""
import argparse
import warnings

warnings.filterwarnings("ignore")

import database as db
import paper_trader as pt
from analyzer import analyze, report_text
from config import Settings
from data_feed import fetch_yahoo, make_synthetic_data
from indicators import add_indicators
from ml_model import train_latest


def main():
    p = argparse.ArgumentParser(description="AI quant analysis (paper trading only)")
    p.add_argument("symbol", nargs="?", default="RELIANCE.NS")
    p.add_argument("--interval", default="1d", choices=["1d", "1h", "30m", "15m", "5m"])
    p.add_argument("--no-ml", action="store_true", help="rules only, skip the ML gate")
    p.add_argument("--demo", action="store_true", help="use synthetic offline data")
    p.add_argument("--news", action="store_true", help="a major news event is due: pause new entries")
    args = p.parse_args()

    s = Settings(use_ml_gate=not args.no_ml)
    db.init_db()
    market = make_synthetic_data(interval=args.interval) if args.demo else fetch_yahoo(args.symbol, args.interval)
    bundle = train_latest(add_indicators(market.df), s) if s.use_ml_gate else None
    equity = pt.account_summary(s)["balance"] if market.source == "yahoo" else s.initial_capital
    a = analyze(market, s, bundle, equity, args.news)
    print(report_text(a))
    if market.source == "yahoo":
        db.log_signal(a)
        print("\n(Prediction saved to the signal log.)")


if __name__ == "__main__":
    main()
