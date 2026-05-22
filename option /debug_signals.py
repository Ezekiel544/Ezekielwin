"""
Debug script - finds exactly why signals aren't firing
"""
import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = "models"
DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")

print("🔍 DIAGNOSING SIGNAL ISSUE...")
print("="*50)

# Step 1 - Check model exists
model_path = os.path.join(MODELS_DIR, "model_60s.pkl")
if not os.path.exists(model_path):
    print("❌ Model file missing! Run ml_engine.py again")
    exit(1)

with open(model_path, "rb") as f:
    model_data = pickle.load(f)

print(f"✅ Model loaded | Features expected: {len(model_data['features'])}")

# Step 2 - Load real candle data and test prediction
conn = sqlite3.connect(DB_PATH)
pairs = pd.read_sql_query(
    "SELECT DISTINCT pair FROM candles WHERE timeframe=60", conn
)["pair"].tolist()
conn.close()

print(f"✅ Pairs in DB: {len(pairs)}")
print(f"   {pairs}")

# Step 3 - Test feature building on real data
from ml_engine import build_features

print(f"\n🧪 Testing prediction on each pair...")
print("-"*50)

signal_count = 0
for pair in pairs:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT * FROM candles
        WHERE pair=? AND timeframe=60
        ORDER BY timestamp DESC
        LIMIT 60
    """, conn, params=(pair,))
    conn.close()

    df = df.sort_values("timestamp").reset_index(drop=True)

    try:
        df_feat = build_features(df)
        df_feat = df_feat.dropna()

        if len(df_feat) < 5:
            print(f"  ⚠️  {pair}: Not enough rows after dropna ({len(df_feat)})")
            continue

        feature_cols = model_data["features"]
        missing = [f for f in feature_cols if f not in df_feat.columns]
        if missing:
            print(f"  ❌ {pair}: Missing {len(missing)} features: {missing[:3]}...")
            continue

        X = df_feat[feature_cols].iloc[-1:].values
        X_scaled = model_data["scaler"].transform(X)
        proba = model_data["model"].predict_proba(X_scaled)[0]

        bull_conf = proba[1]
        bear_conf = proba[0]
        max_conf = max(bull_conf, bear_conf)
        direction = "BUY" if bull_conf > bear_conf else "SELL"

        signal_count += 1
        marker = " ✅ SIGNAL!" if max_conf > 0.62 else ""
        print(f"  {pair}: {direction} @ {max_conf*100:.1f}% confidence{marker}")

    except Exception as e:
        print(f"  ❌ {pair}: Error — {e}")

print(f"\n{'='*50}")
print(f"✅ Successfully predicted on {signal_count}/{len(pairs)} pairs")
print(f"\n💡 DIAGNOSIS:")
if signal_count == 0:
    print("  ❌ Feature building is broken — that's why no signals fire")
    print("  Fix: We need to update signal_generator_v2.py imports")
elif signal_count > 0:
    print("  ✅ Prediction works fine on historical data")
    print("  ❌ Problem is in the LIVE streaming buffer")
    print("  Fix: The live candle format is different from stored format")

