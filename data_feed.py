"""
data_feed.py - get OHLCV price data.

* Real data comes from Yahoo Finance through the `yfinance` library (free, no key).
  Yahoo data can be DELAYED (often ~15 minutes for some exchanges, e.g. NSE/BSE) and is
  not suitable for ultra-fast trading. We always report the timestamp of the last bar so
  you can see how fresh it is.
* `make_synthetic_data` creates FAKE random prices. It exists ONLY so you can test the
  program offline. Everything built from it is labelled SYNTHETIC in the dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import INTERVAL_MINUTES, MAX_PERIOD_FOR_INTERVAL

OHLCV = ["open", "high", "low", "close", "volume"]


@dataclass
class MarketData:
    df: pd.DataFrame          # completed bars (used for signals)
    latest_price: float       # last traded price Yahoo gave us (may include the forming bar)
    latest_time: pd.Timestamp
    source: str               # "yahoo" or "synthetic"
    symbol: str
    interval: str
    warnings: list


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise whatever yfinance returns into lower-case open/high/low/close/volume."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=OHLCV)
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    df = df[[c for c in OHLCV if c in df.columns]].copy()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["volume"] = df["volume"].fillna(0.0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # sanity: high must be >= low
    df = df[df["high"] >= df["low"]]
    return df


def _bar_is_complete(ts: pd.Timestamp, interval: str, now_utc: datetime) -> bool:
    minutes = INTERVAL_MINUTES.get(interval, 1440)
    end = ts + timedelta(minutes=minutes)
    if end.tzinfo is None:
        return end <= pd.Timestamp(now_utc).tz_localize(None)
    return end <= pd.Timestamp(now_utc).tz_convert(end.tzinfo)


def fetch_yahoo(symbol: str, interval: str = "1d", period: str | None = None,
                include_forming_bar: bool = False) -> MarketData:
    """Download real historical prices from Yahoo Finance."""
    import yfinance as yf  # imported here so the demo mode works without it

    warnings: list[str] = []
    period = period or ("2y" if interval == "1d" else MAX_PERIOD_FOR_INTERVAL.get(interval, "60d"))
    try:
        raw = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                          progress=False, threads=False)
    except Exception as exc:  # network down, symbol rejected, etc.
        raise RuntimeError(f"Could not download '{symbol}' from Yahoo Finance: {exc}") from exc

    df = _clean(raw)
    if df.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for '{symbol}' ({interval}, {period}). "
            "Check the symbol (Indian stocks need .NS or .BO, e.g. RELIANCE.NS) and your internet."
        )

    latest_price = float(df["close"].iloc[-1])
    latest_time = df.index[-1]

    now = datetime.now(timezone.utc)
    if not include_forming_bar and not _bar_is_complete(df.index[-1], interval, now):
        df = df.iloc[:-1]
        warnings.append("Newest bar is still forming, so signals use the last COMPLETED bar. "
                        "The 'current price' shown is the latest Yahoo quote.")
    if len(df) < 120:
        warnings.append(f"Only {len(df)} bars available - indicators and ML will be unreliable.")

    age = pd.Timestamp(now) - (latest_time if latest_time.tzinfo else latest_time.tz_localize("UTC"))
    if interval != "1d" and age > pd.Timedelta(minutes=INTERVAL_MINUTES.get(interval, 5) * 3 + 20):
        warnings.append(f"Latest data point is {age} old - market may be closed or the feed delayed.")
    warnings.append("Yahoo Finance data can be delayed (up to ~15 min on some exchanges). "
                    "Always confirm the live price with your broker before acting.")

    return MarketData(df=df, latest_price=latest_price, latest_time=latest_time,
                      source="yahoo", symbol=symbol, interval=interval, warnings=warnings)


def make_synthetic_data(n_bars: int = 1500, seed: int = 7, start_price: float = 100.0,
                        interval: str = "1d") -> MarketData:
    """FAKE data with trending / sideways regimes. For offline testing only - NOT real."""
    rng = np.random.default_rng(seed)
    regime_len = 80
    drift = np.zeros(n_bars)
    vol = np.zeros(n_bars)
    for s in range(0, n_bars, regime_len):
        kind = rng.choice(["up", "down", "flat"])
        d = {"up": 0.0008, "down": -0.0007, "flat": 0.0}[kind]
        drift[s:s + regime_len] = d
        vol[s:s + regime_len] = rng.uniform(0.006, 0.014)
    rets = drift + vol * rng.standard_normal(n_bars)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.r_[start_price, close[:-1]] * (1 + 0.001 * rng.standard_normal(n_bars))
    rng_hl = np.abs(rets) + vol * np.abs(rng.standard_normal(n_bars)) * 0.6
    high = np.maximum(open_, close) * (1 + rng_hl * 0.5)
    low = np.minimum(open_, close) * (1 - rng_hl * 0.5)
    volume = (1e6 * (1 + 0.5 * np.abs(rets) / vol.mean() + 0.3 * rng.standard_normal(n_bars))).clip(1e5)

    if interval == "1d":
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_bars)
    else:
        idx = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=n_bars,
                            freq=f"{INTERVAL_MINUTES.get(interval, 60)}min")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return MarketData(df=df, latest_price=float(close[-1]), latest_time=df.index[-1],
                      source="synthetic", symbol="DEMO-SYNTHETIC", interval=interval,
                      warnings=["SYNTHETIC DEMO DATA - random prices, NOT a real market. "
                                "For testing the software only. Do not trade on it."])
