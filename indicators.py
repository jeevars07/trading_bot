"""
indicators.py - technical indicators written with plain pandas/numpy.

Why not TA-Lib? TA-Lib is notoriously hard to install on Windows. These formulas are the
standard ones (Wilder smoothing for RSI/ATR/ADX), so results match TA-Lib closely and there
is nothing extra to install.

Rule used everywhere: an indicator value on bar i may only use information up to bar i
(no look-ahead). Swing-point detection is therefore "confirmed" k bars late on purpose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- basic building blocks
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (alpha = 1/n) used by RSI, ATR and ADX."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = wilder(delta.clip(lower=0), n)
    loss = wilder(-delta.clip(upper=0), n)
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(100.0).where(gain.notna())  # loss==0 -> RSI 100


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    pctb = (close - lower) / (upper - lower).replace(0, np.nan)
    width = (upper - lower) / mid
    return mid, upper, lower, pctb, width


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
                     axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr_s = wilder(true_range(df), n)
    plus_di = 100 * wilder(plus_dm, n) / tr_s
    minus_di = 100 * wilder(minus_dm, n) / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return wilder(dx.fillna(0), n), plus_di, minus_di


def vwap(df: pd.DataFrame, rolling: int = 20) -> pd.Series:
    """
    Intraday data  -> true session VWAP (resets every day).
    Daily data     -> a rolling VWAP over `rolling` bars (a session VWAP is meaningless there).
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = tp * df["volume"]
    idx = df.index
    intraday = len(idx) > 2 and (idx[1:] - idx[:-1]).min() < pd.Timedelta(hours=20)
    if intraday:
        day = pd.Series(idx.date, index=idx)
        cum_pv = pv.groupby(day).cumsum()
        cum_v = df["volume"].groupby(day).cumsum()
        return cum_pv / cum_v.replace(0, np.nan)
    return pv.rolling(rolling).sum() / df["volume"].rolling(rolling).sum().replace(0, np.nan)


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Chaikin Money Flow: >0 buying pressure, <0 selling pressure."""
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    mfv = clv.fillna(0) * df["volume"]
    return mfv.rolling(n).sum() / df["volume"].rolling(n).sum().replace(0, np.nan)


# ----------------------------------------------------------------- price structure
def swing_levels(df: pd.DataFrame, k: int = 3):
    """
    A swing high is a bar whose high is the highest of the surrounding 2k+1 bars.
    It can only be KNOWN k bars later, so we shift by k (no look-ahead).
    Returns (confirmed_swing_high_series, confirmed_swing_low_series); NaN where none.
    """
    win = 2 * k + 1
    sh = df["high"].where(df["high"] == df["high"].rolling(win, center=True).max())
    sl = df["low"].where(df["low"] == df["low"].rolling(win, center=True).min())
    return sh.shift(k), sl.shift(k)


def market_structure(df: pd.DataFrame, k: int = 3) -> pd.Series:
    """+1 higher-highs & higher-lows, -1 lower-highs & lower-lows, 0 mixed."""
    sh, sl = swing_levels(df, k)

    def last_two(s):
        v = s.dropna()
        return v.reindex(df.index, method="ffill"), v.shift(1).reindex(df.index, method="ffill")

    h1, h0 = last_two(sh)
    l1, l0 = last_two(sl)
    up = (h1 > h0) & (l1 > l0)
    down = (h1 < h0) & (l1 < l0)
    return pd.Series(np.where(up, 1, np.where(down, -1, 0)), index=df.index)


def nearest_levels(df: pd.DataFrame, k: int = 3, lookback: int = 150):
    """Nearest support below and resistance above the latest close (for display & targets)."""
    sh, sl = swing_levels(df, k)
    price = df["close"].iloc[-1]
    highs = sh.iloc[-lookback:].dropna().values
    lows = sl.iloc[-lookback:].dropna().values
    res = highs[highs > price]
    sup = lows[lows < price]
    return (float(sup.max()) if len(sup) else None, float(res.min()) if len(res) else None)


# ----------------------------------------------------------------- candlestick patterns
def candle_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    prev_o, prev_c = o.shift(1), c.shift(1)

    bull_engulf = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
    bear_engulf = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
    hammer = (lower >= 2 * body) & (upper <= body) & (body / rng > 0.05)
    shooting = (upper >= 2 * body) & (lower <= body) & (body / rng > 0.05)
    doji = (body / rng) < 0.1
    return pd.DataFrame({"bull_engulf": bull_engulf, "bear_engulf": bear_engulf,
                         "hammer": hammer, "shooting_star": shooting, "doji": doji},
                        index=df.index).fillna(False)


# ----------------------------------------------------------------- everything at once
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    d["ema9"], d["ema21"], d["ema50"] = ema(c, 9), ema(c, 21), ema(c, 50)
    d["rsi"] = rsi(c, 14)
    d["macd"], d["macd_signal"], d["macd_hist"] = macd(c)
    d["bb_mid"], d["bb_upper"], d["bb_lower"], d["bb_pctb"], d["bb_width"] = bollinger(c)
    d["atr"] = atr(d, 14)
    d["atr_pct"] = 100 * d["atr"] / c
    d["adx"], d["plus_di"], d["minus_di"] = adx(d, 14)
    d["vwap"] = vwap(d)
    d["vol_ma20"] = d["volume"].rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["vol_ma20"].replace(0, np.nan)
    d["cmf"] = cmf(d, 20)
    d["struct"] = market_structure(d)
    d["don_high20"] = d["high"].rolling(20).max().shift(1)   # prior 20-bar high (resistance)
    d["don_low20"] = d["low"].rolling(20).min().shift(1)     # prior 20-bar low (support)
    pats = candle_patterns(d)
    for col in pats.columns:
        d[col] = pats[col]
    return d
