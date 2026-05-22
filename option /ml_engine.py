"""
ML Signal Engine v2 — High Frequency + High Win Rate
XGBoost with 60+ features including time-based patterns
Goal: Back-to-back signals like Atom AI bot
"""

import sqlite3
import pandas as pd
import numpy as np
import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from datetime import datetime

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
def build_features(df):
    df = df.copy().reset_index(drop=True)

    # ── Time features ──
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    df["hour"] = df["datetime"].dt.hour
    df["minute"] = df["datetime"].dt.minute
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["is_asian_session"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    df["is_london_session"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    df["is_ny_session"] = ((df["hour"] >= 13) & (df["hour"] < 21)).astype(int)
    df["is_overlap"] = ((df["hour"] >= 13) & (df["hour"] < 16)).astype(int)

    # ── Basic candle features ──
    df["body"] = df["close"] - df["open"]
    df["body_abs"] = df["body"].abs()
    df["range"] = df["high"] - df["low"]
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["wick_total"] = df["upper_wick"] + df["lower_wick"]
    df["wick_ratio"] = df["wick_total"] / (df["body_abs"] + 1e-10)
    df["upper_lower_ratio"] = df["upper_wick"] / (df["lower_wick"] + 1e-10)
    df["body_range_ratio"] = df["body_abs"] / (df["range"] + 1e-10)
    df["is_bull"] = (df["close"] > df["open"]).astype(int)
    df["is_doji"] = (df["body_abs"] < df["range"] * 0.1).astype(int)

    # ── RSI variants ──
    for period in [3, 4, 7, 14]:
        delta = df["close"].diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        df[f"rsi_{period}"] = 100 - (100 / (1 + rs))

    # RSI momentum
    df["rsi_4_change"] = df["rsi_4"].diff()
    df["rsi_4_change2"] = df["rsi_4"].diff(2)

    # ── Moving averages ──
    for period in [3, 5, 8, 13, 21, 34]:
        df[f"ema_{period}"] = df["close"].ewm(span=period).mean()

    # EMA distances
    for period in [5, 13, 21]:
        df[f"dist_ema_{period}"] = (df["close"] - df[f"ema_{period}"]) / (df[f"ema_{period}"] + 1e-10)

    # EMA crossovers
    df["ema_3_8_cross"] = (df["ema_3"] - df["ema_8"]).apply(np.sign)
    df["ema_5_13_cross"] = (df["ema_5"] - df["ema_13"]).apply(np.sign)
    df["ema_8_21_cross"] = (df["ema_8"] - df["ema_21"]).apply(np.sign)

    # ── Momentum ──
    for lag in [1, 2, 3, 5, 8]:
        df[f"return_{lag}"] = df["close"].pct_change(lag)
        df[f"momentum_{lag}"] = df["close"] - df["close"].shift(lag)

    # ── Volatility ──
    for period in [5, 10, 20]:
        df[f"volatility_{period}"] = df["close"].rolling(period).std()
        df[f"atr_{period}"] = df["range"].rolling(period).mean()

    df["vol_ratio_5_20"] = df["volatility_5"] / (df["volatility_20"] + 1e-10)
    df["vol_ratio_10_20"] = df["volatility_10"] / (df["volatility_20"] + 1e-10)
    df["vol_contraction"] = (df["volatility_5"] < df["volatility_20"]).astype(int)

    # ── Streaks ──
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df.loc[i, "is_bull"] == df.loc[i-1, "is_bull"]:
            streak[i] = streak[i-1] + 1
        else:
            streak[i] = 0
    df["streak"] = streak
    df["streak_bull"] = streak * df["is_bull"]
    df["streak_bear"] = streak * (1 - df["is_bull"])

    # ── Lagged features (last 6 candles) ──
    for lag in range(1, 7):
        df[f"prev_bull_{lag}"] = df["is_bull"].shift(lag)
        df[f"prev_body_{lag}"] = df["body_abs"].shift(lag)
        df[f"prev_return_{lag}"] = df["return_1"].shift(lag)
        df[f"prev_rsi_{lag}"] = df["rsi_4"].shift(lag)

    # ── MACD ──
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_cross"] = np.sign(df["macd_hist"])
    df["macd_cross_change"] = df["macd_cross"].diff().fillna(0)

    # ── Bollinger Bands ──
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-10)
    df["bb_squeeze"] = (df["bb_width"] < df["bb_width"].rolling(20).mean()).astype(int)

    # ── Stochastic ──
    low_14 = df["low"].rolling(14).min()
    high_14 = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (df["close"] - low_14) / (high_14 - low_14 + 1e-10)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()
    df["stoch_cross"] = np.sign(df["stoch_k"] - df["stoch_d"])

    # ── Candlestick patterns ──
    df["hammer"] = ((df["lower_wick"] > 2 * df["body_abs"]) & (df["upper_wick"] < df["body_abs"])).astype(int)
    df["shooting_star"] = ((df["upper_wick"] > 2 * df["body_abs"]) & (df["lower_wick"] < df["body_abs"])).astype(int)
    df["bullish_engulf"] = ((df["is_bull"] == 1) & (df["is_bull"].shift(1) == 0) & (df["body_abs"] > df["body_abs"].shift(1))).astype(int)
    df["bearish_engulf"] = ((df["is_bull"] == 0) & (df["is_bull"].shift(1) == 1) & (df["body_abs"] > df["body_abs"].shift(1))).astype(int)
    df["inside_bar"] = ((df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))).astype(int)
    df["outside_bar"] = ((df["high"] > df["high"].shift(1)) & (df["low"] < df["low"].shift(1))).astype(int)

    # ── Price position ──
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    df["price_position_20"] = (df["close"] - df["low_20"]) / (df["high_20"] - df["low_20"] + 1e-10)

    # ── Target ──
    df["target"] = df["is_bull"].shift(-1)

    return df


# ─────────────────────────────────────────────
# LOAD ALL PAIRS COMBINED
# ─────────────────────────────────────────────
def load_combined(timeframe, min_rows=500):
    """Load all pairs and combine for more training data"""
    conn = sqlite3.connect(DB_PATH)
    pairs = pd.read_sql_query(
        "SELECT DISTINCT pair FROM candles WHERE timeframe=?",
        conn, params=(timeframe,)
    )["pair"].tolist()
    conn.close()

    all_dfs = []
    for pair in pairs:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("""
            SELECT * FROM candles
            WHERE pair=? AND timeframe=?
            ORDER BY timestamp ASC
        """, conn, params=(pair, timeframe))
        conn.close()

        if len(df) < min_rows:
            continue

        df = build_features(df)
        df = df.dropna()
        df["pair_id"] = pairs.index(pair)
        all_dfs.append(df)

    if not all_dfs:
        return None, None, None

    combined = pd.concat(all_dfs, ignore_index=True)

    exclude = ["id", "pair", "timeframe", "timestamp", "open", "high", "low",
               "close", "volume", "direction", "body_size", "upper_wick",
               "lower_wick", "created_at", "target", "is_bull", "datetime"]

    feature_cols = [c for c in combined.columns if c not in exclude]
    X = combined[feature_cols].values
    y = combined["target"].values.astype(int)

    print(f"  Combined: {len(pairs)} pairs → {len(X):,} training samples, {len(feature_cols)} features")
    return X, y, feature_cols


# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train(X, y, feature_cols, timeframe):
    tscv = TimeSeriesSplit(n_splits=5)
    fold_scores = []
    best_model = None
    best_scaler = None
    best_score = 0

    print(f"\n  ⚙️  Training XGBoost...")

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        model = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=10,
            gamma=0.2,
            reg_alpha=0.2,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=42,
            verbosity=0
        )

        model.fit(X_train_s, y_train,
                  eval_set=[(X_val_s, y_val)],
                  verbose=False)

        preds = model.predict(X_val_s)
        score = accuracy_score(y_val, preds)
        fold_scores.append(score)

        if score > best_score:
            best_score = score
            best_model = model
            best_scaler = scaler

        print(f"    Fold {fold+1}: {score*100:.1f}%")

    avg = np.mean(fold_scores)
    print(f"  📊 Average: {avg*100:.1f}%")

    # Save model
    path = os.path.join(MODELS_DIR, f"model_{timeframe}s.pkl")
    with open(path, "wb") as f:
        pickle.dump({"model": best_model, "scaler": best_scaler,
                     "features": feature_cols, "score": avg}, f)
    print(f"  💾 Model saved to {path}")

    return best_model, best_scaler, avg


# ─────────────────────────────────────────────
# CONFIDENCE ANALYSIS
# ─────────────────────────────────────────────
def confidence_analysis(model, scaler, X, y):
    X_s = scaler.transform(X)
    proba = model.predict_proba(X_s)

    print(f"\n  {'Threshold':>10} | {'Signals/hr est':>14} | {'Win Rate':>10}")
    print(f"  {'─'*40}")

    best = {"win_rate": 0, "threshold": 0}
    for thresh in [0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70]:
        bull_conf = proba[:, 1]
        bear_conf = proba[:, 0]
        mask = (bull_conf > thresh) | (bear_conf > thresh)
        if mask.sum() < 10:
            continue

        preds = (bull_conf[mask] > thresh).astype(int)
        actual = y[mask]
        wr = accuracy_score(actual, preds)
        freq = mask.sum()

        marker = " ⭐" if wr >= 0.60 else ""
        print(f"  {thresh*100:>9.0f}% | {freq:>14,} | {wr*100:>9.1f}%{marker}")

        if wr > best["win_rate"] and freq >= 50:
            best = {"win_rate": wr, "threshold": thresh, "signals": freq}

    return best


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🤖 ML Engine v2 — High Frequency Signal Training")
    print("=" * 55)

    for tf_label, tf in [("5-second", 5), ("1-minute", 60)]:
        print(f"\n{'='*55}")
        print(f"📈 Training on ALL pairs combined — {tf_label} candles")
        print(f"{'='*55}")

        X, y, feature_cols = load_combined(tf)
        if X is None:
            print("  ❌ Not enough data")
            continue

        model, scaler, avg_score = train(X, y, feature_cols, tf)
        best = confidence_analysis(model, scaler, X, y)

        print(f"\n  ✅ Best result: {best.get('win_rate', 0)*100:.1f}% win rate "
              f"at {best.get('threshold', 0)*100:.0f}% confidence threshold")

    print(f"\n{'='*55}")
    print("✅ Training complete! Run signal_generator_v2.py to go live")
    print(f"{'='*55}")
