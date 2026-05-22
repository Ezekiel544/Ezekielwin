"""
Live Signal Generator
Monitors pairs in real time and generates formatted signals
like the ones from the mentor's Telegram channel
"""

import time
import sqlite3
import pandas as pd
import os
from datetime import datetime
from iqoptionapi.stable_api import IQ_Option
from pattern_analyzer import add_rsi, generate_signal

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EMAIL = "chikezieezekiel3@gmail.com"
PASSWORD = "Nechec@12"

MIN_CONFIDENCE = 75  # Only signal above this threshold

OTC_PAIRS = [
    "EURUSD-OTC",
    "GBPUSD-OTC",
    "AUDJPY-OTC",
    "NZDJPY-OTC",
    "EURGBP-OTC",
    "USDJPY-OTC",
]

PAIR_FLAGS = {
    "EURUSD-OTC": "🇪🇺/🇺🇸",
    "GBPUSD-OTC": "🇬🇧/🇺🇸",
    "AUDJPY-OTC": "🇦🇺/🇯🇵",
    "NZDJPY-OTC": "🇳🇿/🇯🇵",
    "EURGBP-OTC": "🇪🇺/🇬🇧",
    "USDJPY-OTC": "🇺🇸/🇯🇵",
}

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")


# ─────────────────────────────────────────────
# SIGNAL FORMATTER
# ─────────────────────────────────────────────
def format_signal(pair, direction, confidence, timeframe, signals):
    """Format signal exactly like the mentor's Telegram messages"""
    now = datetime.now()
    entry_time = now.strftime("%I:%M %p")

    # Martingale levels (next 2-3 minutes)
    martingale_times = []
    for i in range(1, 4):
        mt = datetime.fromtimestamp(now.timestamp() + (i * 60))
        martingale_times.append(mt.strftime("%I:%M %p"))

    flag = PAIR_FLAGS.get(pair, "📊")
    pair_display = pair.replace("-OTC", " (OTC)")
    tf_display = f"{timeframe}s expiry" if timeframe < 60 else f"{timeframe//60}-min expiry"
    dir_icon = "🟢 BUY" if direction == "BUY" else "🔴 SELL"

    msg = f"""
🚨 SIGNAL ALERT!
{'='*30}
📊 {flag} {pair_display}
⏱️ Timeframe: {tf_display}
🤖 AI Confidence: {confidence}%
🕰 Entry Time: {entry_time}
📉 Direction: {dir_icon}

📊 Martingale Levels:
• Level 1 → {martingale_times[0]}
• Level 2 → {martingale_times[1]}
• Level 3 → {martingale_times[2]}

📝 Reasons:
"""
    for s in signals[:3]:
        msg += f"• {s}\n"

    return msg.strip()


# ─────────────────────────────────────────────
# CANDLE BUFFER
# ─────────────────────────────────────────────
class CandleBuffer:
    """Maintains a rolling window of recent candles per pair"""

    def __init__(self, size=20):
        self.size = size
        self.buffers = {}

    def add(self, pair, timeframe, candle):
        key = f"{pair}_{timeframe}"
        if key not in self.buffers:
            self.buffers[key] = []

        self.buffers[key].append(candle)

        # Keep only last N candles
        if len(self.buffers[key]) > self.size:
            self.buffers[key] = self.buffers[key][-self.size:]

    def get_df(self, pair, timeframe):
        key = f"{pair}_{timeframe}"
        candles = self.buffers.get(key, [])
        if len(candles) < 5:
            return None
        df = pd.DataFrame(candles)
        df = add_rsi(df, 4)
        return df


# ─────────────────────────────────────────────
# LIVE MONITOR
# ─────────────────────────────────────────────
def run_live_monitor(api, timeframe=60, duration_minutes=60):
    """
    Monitor all pairs in real time
    Generate and print signals when confidence is high enough
    """
    print(f"\n🔴 LIVE SIGNAL MONITOR")
    print(f"Timeframe: {timeframe}s | Min Confidence: {MIN_CONFIDENCE}%")
    print(f"Monitoring {len(OTC_PAIRS)} pairs")
    print("="*50)

    buffer = CandleBuffer(size=20)
    end_time = time.time() + (duration_minutes * 60)
    last_signal_time = {}

    # Start streams for all pairs
    for pair in OTC_PAIRS:
        api.start_candles_stream(pair, timeframe, 10)
        print(f"  📡 Streaming {pair}")
        time.sleep(0.3)

    print(f"\n✅ All streams active. Watching for signals...\n")

    try:
        while time.time() < end_time:
            for pair in OTC_PAIRS:
                candles = api.get_realtime_candles(pair, timeframe)
                if not candles:
                    continue

                for ts, c in candles.items():
                    candle = {
                        "timestamp": int(ts),
                        "open": c["open"],
                        "high": c["max"],
                        "low": c["min"],
                        "close": c["close"],
                        "volume": c.get("volume", 0),
                        "direction": "BULL" if c["close"] > c["open"] else "BEAR" if c["close"] < c["open"] else "DOJI",
                        "body_size": abs(c["close"] - c["open"]),
                        "upper_wick": c["max"] - max(c["open"], c["close"]),
                        "lower_wick": min(c["open"], c["close"]) - c["min"],
                        "wick_ratio": 0,
                        "upper_lower_ratio": 0,
                    }

                    # Calculate wick ratio
                    lower = candle["lower_wick"] + 0.00001
                    candle["upper_lower_ratio"] = candle["upper_wick"] / lower

                    buffer.add(pair, timeframe, candle)

                    # Get dataframe with indicators
                    df = buffer.get_df(pair, timeframe)
                    if df is None or len(df) < 5:
                        continue

                    df = df.reset_index(drop=True)

                    # Add prev direction columns
                    df["prev_direction"] = df["direction"].shift(1)
                    df["prev2_direction"] = df["direction"].shift(2)
                    df["prev3_direction"] = df["direction"].shift(3)
                    df = df.dropna()

                    if len(df) < 4:
                        continue

                    # Generate signal for latest candle
                    signal = generate_signal(df, len(df) - 1)

                    if not signal or not signal.get("direction"):
                        continue

                    if signal["confidence"] < MIN_CONFIDENCE:
                        continue

                    # Avoid spamming same pair
                    pair_key = f"{pair}_{timeframe}"
                    last_signal = last_signal_time.get(pair_key, 0)
                    if time.time() - last_signal < 60:  # 60s cooldown per pair
                        continue

                    last_signal_time[pair_key] = time.time()

                    # Format and print signal
                    formatted = format_signal(
                        pair,
                        signal["direction"],
                        signal["confidence"],
                        timeframe,
                        signal["signals"]
                    )
                    print(formatted)
                    print()

            time.sleep(2)

    except KeyboardInterrupt:
        print("\n⏹️  Monitor stopped")

    # Stop all streams
    for pair in OTC_PAIRS:
        api.stop_candles_stream(pair, timeframe)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from data_collector import connect

    print("🚀 Live Signal Generator")
    print("="*40)

    api = connect(EMAIL, PASSWORD)
    if not api:
        exit(1)

    tf = int(input("Timeframe (5 for 5s, 60 for 1m): ") or "60")
    mins = int(input("Run for how many minutes: ") or "60")

    run_live_monitor(api, timeframe=tf, duration_minutes=mins)
