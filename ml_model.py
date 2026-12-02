"""
ml_model.py - machine-learning "second opinion" for the rule-based signal.

WHAT THE MODEL PREDICTS
For every bar we ask: "If I entered a LONG (or SHORT) at the next open with a stop of
1.5 x ATR and a target of 2 x that distance, would the target be hit BEFORE the stop within
the holding window?"  That is the "triple-barrier" label. It matches the trade plan exactly,
so the score means something practical.

IMPORTANT HONESTY POINTS
* The score is a model OUTPUT, not a calibrated probability of winning. Compare it with the
  base rate (how often such trades won historically) and the break-even rate (1/(1+RR)).
* We never train on data the model could not have known: labels need `horizon` future bars,
  so training rows stop `horizon` bars before the prediction point (a "purge" gap).
* Walk-forward testing retrains the model as time moves on and only scores unseen bars.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import Settings

FEATURES = ["ret1", "ret5", "ret10", "rsi", "macd_h", "macd_h_chg", "bb_pctb", "bb_width",
            "atr_pct", "d_ema9", "d_ema21", "d_ema50", "ema9_21", "ema21_50", "adx", "di_diff",
            "d_vwap", "vol_ratio", "cmf", "struct", "body", "upper_wick", "lower_wick",
            "d_don_high", "d_don_low", "pat_bull", "pat_bear"]


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    c, a = d["close"], d["atr"]
    has_vol = d["vol_ma20"].fillna(0) > 0
    f = pd.DataFrame(index=d.index)
    f["ret1"], f["ret5"], f["ret10"] = c.pct_change(1), c.pct_change(5), c.pct_change(10)
    f["rsi"] = d["rsi"]
    f["macd_h"] = d["macd_hist"] / a
    f["macd_h_chg"] = d["macd_hist"].diff() / a
    f["bb_pctb"], f["bb_width"], f["atr_pct"] = d["bb_pctb"], d["bb_width"], d["atr_pct"]
    f["d_ema9"], f["d_ema21"], f["d_ema50"] = (c - d["ema9"]) / a, (c - d["ema21"]) / a, (c - d["ema50"]) / a
    f["ema9_21"], f["ema21_50"] = d["ema9"] / d["ema21"] - 1, d["ema21"] / d["ema50"] - 1
    f["adx"], f["di_diff"] = d["adx"], d["plus_di"] - d["minus_di"]
    f["d_vwap"] = (c - d["vwap"]) / a
    f["vol_ratio"] = d["vol_ratio"].where(has_vol, 1.0)
    f["cmf"] = d["cmf"].where(has_vol, 0.0)
    f["struct"] = d["struct"]
    f["body"] = (c - d["open"]) / a
    f["upper_wick"] = (d["high"] - np.maximum(d["open"], c)) / a
    f["lower_wick"] = (np.minimum(d["open"], c) - d["low"]) / a
    f["d_don_high"], f["d_don_low"] = (c - d["don_high20"]) / a, (c - d["don_low20"]) / a
    f["pat_bull"] = (d["bull_engulf"] | d["hammer"]).astype(int)
    f["pat_bear"] = (d["bear_engulf"] | d["shooting_star"]).astype(int)
    return f[FEATURES].replace([np.inf, -np.inf], np.nan)


def triple_barrier(d: pd.DataFrame, direction: int, s: Settings) -> pd.Series:
    """1 = target hit first, 0 = stopped out / expired, NaN = outcome not yet knowable."""
    n, H = len(d), s.max_hold_bars
    o, hi, lo, a = d["open"].values, d["high"].values, d["low"].values, d["atr"].values
    entry = np.r_[o[1:], np.nan]                      # enter at next bar's open
    dist = s.atr_stop_mult * a
    stop = entry - direction * dist
    target = entry + direction * s.rr_target * dist
    valid = np.isfinite(entry) & np.isfinite(a)
    resolved = np.zeros(n, dtype=bool)
    win = np.zeros(n, dtype=float)
    for k in range(1, H + 1):
        m = n - k
        if m <= 0:
            break
        h_k, l_k = hi[k:], lo[k:]
        if direction == 1:
            hit_stop, hit_tgt = l_k <= stop[:m], h_k >= target[:m]
        else:
            hit_stop, hit_tgt = h_k >= stop[:m], l_k <= target[:m]
        active = ~resolved[:m] & valid[:m]
        tgt_now = active & hit_tgt & ~hit_stop        # both in one bar -> assume stop first
        stop_now = active & hit_stop
        win[:m][tgt_now] = 1.0
        resolved[:m] |= tgt_now | stop_now
    full_window = (np.arange(n) + H) < n
    return pd.Series(np.where(valid & full_window, win, np.nan), index=d.index)


def build_model(name: str, seed: int = 42):
    if name == "logistic":
        return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.3, max_iter=500))])
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", n_jobs=2, random_state=seed)
        except ImportError:
            pass  # fall through to random forest
    return RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=25,
                                  max_features="sqrt", n_jobs=-1, random_state=seed)


def _fit(model_name: str, X: pd.DataFrame, y: pd.Series):
    ok = X.notna().all(axis=1) & y.notna()
    if ok.sum() < 150 or y[ok].nunique() < 2:
        return None
    m = build_model(model_name)
    m.fit(X[ok].values, y[ok].astype(int).values)
    return m


def _predict(model, X: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=X.index)
    ok = X.notna().all(axis=1)
    if model is not None and ok.any():
        out[ok] = model.predict_proba(X[ok].values)[:, 1]
    return out


@dataclass
class ModelBundle:
    model_long: object
    model_short: object
    base_long: float
    base_short: float
    auc_long: float | None
    auc_short: float | None
    n_train: int
    model_name: str
    notes: list = field(default_factory=list)


def walk_forward_scores(d: pd.DataFrame, s: Settings):
    """
    Out-of-sample scores for every bar: at each step we train ONLY on the past (minus a purge
    gap) and score the next `retrain_every` bars. Returns (p_long, p_short) Series.
    """
    X = make_features(d)
    yl, ys = triple_barrier(d, 1, s), triple_barrier(d, -1, s)
    n, H = len(d), s.max_hold_bars
    p_long, p_short = pd.Series(np.nan, index=d.index), pd.Series(np.nan, index=d.index)
    t = s.ml_min_train_bars + H
    while t < n:
        end = min(t + s.retrain_every, n)
        cut = t - H                                   # purge: labels there peek into the future
        ml = _fit(s.ml_model, X.iloc[:cut], yl.iloc[:cut])
        ms = _fit(s.ml_model, X.iloc[:cut], ys.iloc[:cut])
        p_long.iloc[t:end] = _predict(ml, X.iloc[t:end]).values
        p_short.iloc[t:end] = _predict(ms, X.iloc[t:end]).values
        t = end
    return p_long, p_short


def train_latest(d: pd.DataFrame, s: Settings) -> ModelBundle | None:
    """Fit on all labelled history; also report a quick honest hold-out check (last 25%)."""
    X = make_features(d)
    yl, ys = triple_barrier(d, 1, s), triple_barrier(d, -1, s)
    labelled = yl.notna() & X.notna().all(axis=1)
    if labelled.sum() < s.ml_min_train_bars:
        return None
    H = s.max_hold_bars
    split = int(len(d) * 0.75)

    def holdout_auc(y):
        m = _fit(s.ml_model, X.iloc[:split - H], y.iloc[:split - H])
        te_ok = X.iloc[split:].notna().all(axis=1) & y.iloc[split:].notna()
        if m is None or te_ok.sum() < 50 or y.iloc[split:][te_ok].nunique() < 2:
            return None
        p = m.predict_proba(X.iloc[split:][te_ok].values)[:, 1]
        return float(roc_auc_score(y.iloc[split:][te_ok].astype(int), p))

    auc_l, auc_s = holdout_auc(yl), holdout_auc(ys)
    ml, ms = _fit(s.ml_model, X, yl), _fit(s.ml_model, X, ys)
    if ml is None or ms is None:
        return None
    notes = []
    for lab, a in (("long", auc_l), ("short", auc_s)):
        if a is None:
            notes.append(f"Hold-out AUC ({lab}) unavailable.")
        elif a < 0.55:
            notes.append(f"Hold-out AUC ({lab}) = {a:.2f}: little or no predictive skill out-of-sample.")
    return ModelBundle(ml, ms, float(yl.dropna().mean()), float(ys.dropna().mean()), auc_l, auc_s,
                       int(labelled.sum()), s.ml_model, notes)


def score_last(bundle: ModelBundle | None, d: pd.DataFrame):
    """(p_long, p_short) for the newest bar, or (None, None) if unavailable."""
    if bundle is None:
        return None, None
    x = make_features(d).iloc[[-1]]
    if x.isna().any(axis=1).iloc[0]:
        return None, None
    return (float(bundle.model_long.predict_proba(x.values)[0, 1]),
            float(bundle.model_short.predict_proba(x.values)[0, 1]))
