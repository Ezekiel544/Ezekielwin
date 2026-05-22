"""
Live Signal Generator v2 - Final Version
Suppresses reconnect errors, keeps signals flowing
"""

import time
import pickle
import sqlite3
import pandas as pd
import numpy as np
import os
import sys
import logging
import warnings
warnings.filterwarnings("ignore")

# ── Suppress ALL error logs from iqoptionapi ──
logging.disable(logging.CRITICAL)

from datetime import datetime
from iqoptionapi.stable_api import IQ_Option
from ml_engine import build_features

EMAIL = "chikezieezekiel3@gmail.com"
PASSWORD = "Nechec@12"

MODELS_DIR = "models"
DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")
MIN_CONFIDENCE = 0.62
TIMEFRAME = 60

PAIR_FLAGS = {
    "EURUSD": "🇪🇺/🇺🇸", "GBPUSD": "🇬🇧/🇺🇸", "AUDUSD": "🇦🇺/🇺🇸",
    "USDJPY": "🇺🇸/🇯🇵", "USDCHF": "🇺🇸/🇨🇭", "USDCAD": "🇺🇸/🇨🇦",
    "EURJPY": "🇪🇺/🇯🇵", "GBPJPY": "🇬🇧/🇯🇵", "EURGBP": "🇪🇺/🇬🇧",
    "AUDCAD": "🇦🇺/🇨🇦", "NZDUSD": "🇳🇿/🇺🇸", "GBPCAD": "🇬🇧/🇨🇦",
    "USDHKD": "🇺🇸/🇭🇰", "USDSGD": "🇺🇸/🇸🇬", "USDINR": "🇺🇸/🇮🇳",
    "USDZAR": "🇺🇸/🇿🇦",
}

def fresh_connect():
    try:
        api = IQ_Option(EMAIL, PASSWORD)
        check, reason = api.connect()
        if check:
            api.change_balance("PRACTICE")
            return api
        return None
    except:
        return None

def fetch_candles(pair, count=50):
    for attempt in range(3):
        try:
            api = fresh_connect()
            if not api:
                time.sleep(2)
                continue
            candles = api.get_candles(pair, TIMEFRAME, count, time.time())
            if candles and len(candles) > 0:
                rows = [{
                    "timestamp": c["from"],
                    "open": c["open"], "high": c["max"],
                    "low": c["min"], "close": c["close"],
                    "volume": c.get("volume", 0),
                    "is_bull": 1 if c["close"] > c["open"] else 0,
                    "body_size": abs(c["close"] - c["open"]),
                } for c in candles]
                return pd.DataFrame(rows)
        except:
            time.sleep(2)
    return None

def load_model():
    path = os.path.join(MODELS_DIR, f"model_{TIMEFRAME}s.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        print(f"  ✅ Model loaded (CV: {data['score']*100:.1f}%)")
        return data
    print("  ❌ No model — run ml_engine.py first!")
    return None

def format_signal(pair, direction, confidence):
    now = datetime.now()
    entry_time = now.strftime("%I:%M %p")
    tf_mins = TIMEFRAME // 60
    levels = [datetime.fromtimestamp(now.timestamp() + (i * TIMEFRAME)).strftime("%I:%M %p") for i in range(1, 4)]
    base = pair.replace("-OTC", "")
    flag = next((v for k, v in PAIR_FLAGS.items() if k in base), "📊")
    dir_icon = "🟢 BUY" if direction == "BUY" else "🔴 SELL"

    return f"""
╔══════════════════════════════════╗
   🤖 AI SIGNAL ALERT
╚══════════════════════════════════╝
📊 {flag} {base} (OTC)
⏱️  Timeframe: {tf_mins}-min expiry
🎯 Confidence: {round(confidence * 100)}%
🕰️  Entry Window: {entry_time}
📉 Direction: {dir_icon}

📊 Martingale Levels:
  • Level 1 → {levels[0]}
  • Level 2 → {levels[1]}
  • Level 3 → {levels[2]}
══════════════════════════════════"""

def predict_signal(df, model_data, pair_index):
    try:
        df_feat = build_features(df)
        df_feat["pair_id"] = pair_index
        df_feat = df_feat.dropna()
        if len(df_feat) < 5:
            return None
        feature_cols = model_data["features"]
        if any(f not in df_feat.columns for f in feature_cols):
            return None
        X = df_feat[feature_cols].iloc[-1:].values
        X_scaled = model_data["scaler"].transform(X)
        proba = model_data["model"].predict_proba(X_scaled)[0]
        bull_conf, bear_conf = proba[1], proba[0]
        if bull_conf > MIN_CONFIDENCE:
            return {"direction": "BUY", "confidence": bull_conf}
        elif bear_conf > MIN_CONFIDENCE:
            return {"direction": "SELL", "confidence": bear_conf}
        return None
    except:
        return None

def run_live(duration_minutes=120):
    model_data = load_model()
    if not model_data:
        return

    conn = sqlite3.connect(DB_PATH)
    all_pairs = pd.read_sql_query("SELECT DISTINCT pair FROM candles", conn)["pair"].tolist()
    conn.close()

    print(f"\n🔴 LIVE — {len(all_pairs)} pairs | Confidence: {MIN_CONFIDENCE*100:.0f}%")
    print(f"🔄 Scanning every 60 seconds | Signals printing below\n")
    print("─" * 40)

    last_signal_time = {}
    signal_count = 0
    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    scan_count = 0

    while time.time() < end_time:
        scan_count += 1
        scan_signals = 0

        for i, pair in enumerate(all_pairs):
            if time.time() - last_signal_time.get(pair, 0) < TIMEFRAME:
                continue
            try:
                df = fetch_candles(pair, count=50)
                if df is None or len(df) < 40:
                    continue
                signal = predict_signal(df, model_data, i)
                if signal:
                    last_signal_time[pair] = time.time()
                    signal_count += 1
                    scan_signals += 1
                    print(format_signal(pair, signal["direction"], signal["confidence"]))
            except:
                continue
            time.sleep(1)

        elapsed = int((time.time() - start_time) / 60)
        print(f"  📡 Scan #{scan_count} | {scan_signals} new signals | "
              f"Total: {signal_count} | {elapsed}min elapsed | Next in 60s...")
        time.sleep(60)

if __name__ == "__main__":
    # Redirect stderr to suppress library errors
    stderr_backup = sys.stderr
    sys.stderr = open(os.devnull, 'w')

    print("🚀 AI Signal Generator — Final Version")
    print("=" * 45)
    print("🔌 Testing connection...")

    sys.stderr = stderr_backup
    test = fresh_connect()
    sys.stderr = open(os.devnull, 'w')

    if not test:
        sys.stderr = stderr_backup
        print("❌ Cannot connect — check credentials")
        exit(1)

    sys.stderr = stderr_backup
    print("✅ Connected!\n")

    mins = int(input("Run for how many minutes (default 120): ") or "120")

    # Suppress stderr during live running
    sys.stderr = open(os.devnull, 'w')
    run_live(duration_minutes=mins)
    sys.stderr = stderr_backup
