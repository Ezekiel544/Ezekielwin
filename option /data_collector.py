"""
IQ Option Data Collector - Fixed Version
Uses known pairs from database, no discovery needed
"""

import time
import csv
import os
import sqlite3
import logging
import sys
logging.disable(logging.CRITICAL)

import pandas as pd
from iqoptionapi.stable_api import IQ_Option

EMAIL = "chikezieezekiel3@gmail.com"
PASSWORD = "Nechec@12"

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")
CANDLE_SIZES = [5, 60]

# Known working pairs from our database
KNOWN_PAIRS = [
    "AUDCAD-OTC", "EURGBP-OTC", "EURJPY-OTC", "EURUSD-OTC",
    "GBPJPY-OTC", "GBPUSD-OTC", "NZDUSD-OTC", "USDCHF-OTC",
    "USDHKD-OTC", "USDINR-OTC", "USDJPY-OTC", "USDSGD-OTC", "USDZAR-OTC"
]

def setup_storage():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pair TEXT NOT NULL,
            timeframe INTEGER NOT NULL,
            timestamp INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL DEFAULT 0,
            direction TEXT,
            body_size REAL,
            upper_wick REAL,
            lower_wick REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(pair, timeframe, timestamp)
        )
    """)
    conn.commit()
    conn.close()
    print("✅ Storage ready")

def connect(email, password):
    sys.stderr = open(os.devnull, 'w')
    print(f"🔌 Connecting to IQ Option...")
    api = IQ_Option(email, password)
    check, reason = api.connect()
    sys.stderr = sys.__stderr__
    if check:
        print("✅ Connected successfully!")
        api.change_balance("PRACTICE")
        return api
    else:
        print(f"❌ Connection failed: {reason}")
        return None

def enrich_candle(candle):
    o, h, l, c = candle["open"], candle["max"], candle["min"], candle["close"]
    direction = "BULL" if c > o else "BEAR" if c < o else "DOJI"
    body_size = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    return {
        "timestamp": candle["from"],
        "open": o, "high": h, "low": l, "close": c,
        "volume": candle.get("volume", 0),
        "direction": direction,
        "body_size": round(body_size, 6),
        "upper_wick": round(upper_wick, 6),
        "lower_wick": round(lower_wick, 6),
    }

def collect_historical(api, pair, timeframe, count=1000):
    print(f"📥 Collecting {count} x {timeframe}s candles for {pair}...")
    try:
        candles = api.get_candles(pair, timeframe, count, time.time())
        if not candles:
            print(f"  ⚠️  No data for {pair}")
            return []
        enriched = [enrich_candle(c) for c in candles]
        print(f"  ✅ Got {len(enriched)} candles")
        return enriched
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return []

def save_to_db(pair, timeframe, candles):
    if not candles:
        return 0
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    saved = 0
    for c in candles:
        try:
            cursor.execute("""
                INSERT OR IGNORE INTO candles
                (pair, timeframe, timestamp, open, high, low, close, volume,
                 direction, body_size, upper_wick, lower_wick)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (pair, timeframe, c["timestamp"],
                  c["open"], c["high"], c["low"], c["close"], c["volume"],
                  c["direction"], c["body_size"], c["upper_wick"], c["lower_wick"]))
            saved += cursor.rowcount
        except:
            pass
    conn.commit()
    conn.close()
    return saved

def run_full_collection(api, pairs):
    print(f"\n{'='*50}")
    print(f"📊 COLLECTING DATA FOR {len(pairs)} PAIRS")
    print(f"{'='*50}\n")
    total_saved = 0
    for pair in pairs:
        for tf in CANDLE_SIZES:
            candles = collect_historical(api, pair, tf, count=1000)
            if candles:
                saved = save_to_db(pair, tf, candles)
                total_saved += saved
                print(f"  💾 Saved {saved} new candles")
            time.sleep(1)
    print(f"\n✅ Done! Total new candles saved: {total_saved}")

    # Show DB totals
    conn = sqlite3.connect(DB_PATH)
    total = pd.read_sql_query("SELECT COUNT(*) as total FROM candles", conn).iloc[0,0]
    conn.close()
    print(f"📦 Total candles in database: {total:,}")
    return total_saved

if __name__ == "__main__":
    print("🚀 IQ Option Data Collector")
    print("="*40)
    setup_storage()
    api = connect(EMAIL, PASSWORD)
    if not api:
        exit(1)

    # Check what's in DB
    conn = sqlite3.connect(DB_PATH)
    try:
        db_pairs = pd.read_sql_query(
            "SELECT DISTINCT pair FROM candles", conn
        )["pair"].tolist()
    except:
        db_pairs = []
    conn.close()

    pairs_to_use = db_pairs if db_pairs else KNOWN_PAIRS
    print(f"\n📊 Using {len(pairs_to_use)} known pairs from database")

    print("\nWhat do you want to do?")
    print("1. Collect more data for all pairs (recommended)")
    print("2. Show current database stats")
    choice = input("\nEnter 1 or 2: ").strip()

    if choice == "1":
        run_full_collection(api, pairs_to_use)
        print("\n✅ Now retrain the model:")
        print("   python3 ml_engine.py")

    elif choice == "2":
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("""
            SELECT pair, timeframe, COUNT(*) as candles
            FROM candles GROUP BY pair, timeframe
            ORDER BY candles DESC
        """, conn)
        total = pd.read_sql_query("SELECT COUNT(*) as t FROM candles", conn).iloc[0,0]
        conn.close()
        print(f"\nTotal candles: {total:,}")
        print(df.to_string(index=False))
