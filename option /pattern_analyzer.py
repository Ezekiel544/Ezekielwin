"""
Candle Pattern Research Engine
Analyzes collected candle data to find high-probability setups
Phase 1: Pure statistics, no ML yet
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
from datetime import datetime

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "candles.db")
REPORTS_DIR = "reports"


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
def load_candles(pair, timeframe, limit=5000):
    """Load candles from SQLite into DataFrame"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT * FROM candles
        WHERE pair = ? AND timeframe = ?
        ORDER BY timestamp ASC
        LIMIT ?
    """, conn, params=(pair, timeframe, limit))
    conn.close()

    if df.empty:
        print(f"⚠️  No data found for {pair} @ {timeframe}s")
        return df

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    df["next_direction"] = df["direction"].shift(-1)  # What happens NEXT candle
    df["prev_direction"] = df["direction"].shift(1)
    df["prev2_direction"] = df["direction"].shift(2)
    df["prev3_direction"] = df["direction"].shift(3)

    # Price change
    df["price_change"] = df["close"] - df["open"]
    df["price_change_pct"] = (df["price_change"] / df["open"]) * 100

    # Candle ratios
    df["wick_ratio"] = (df["upper_wick"] + df["lower_wick"]) / (df["body_size"] + 0.00001)
    df["upper_lower_ratio"] = df["upper_wick"] / (df["lower_wick"] + 0.00001)

    print(f"✅ Loaded {len(df)} candles for {pair} @ {timeframe}s")
    return df.dropna()


# ─────────────────────────────────────────────
# BASIC STATISTICS
# ─────────────────────────────────────────────
def basic_stats(df, pair, timeframe):
    """Overall win/loss distribution"""
    print(f"\n{'='*50}")
    print(f"📊 BASIC STATS: {pair} @ {timeframe}s")
    print(f"{'='*50}")

    total = len(df)
    bulls = (df["direction"] == "BULL").sum()
    bears = (df["direction"] == "BEAR").sum()
    dojis = (df["direction"] == "DOJI").sum()

    print(f"Total candles: {total}")
    print(f"🟢 BULL: {bulls} ({bulls/total*100:.1f}%)")
    print(f"🔴 BEAR: {bears} ({bears/total*100:.1f}%)")
    print(f"⚪ DOJI: {dojis} ({dojis/total*100:.1f}%)")

    return {"total": total, "bull_pct": bulls/total, "bear_pct": bears/total}


# ─────────────────────────────────────────────
# SEQUENCE ANALYSIS
# ─────────────────────────────────────────────
def sequence_analysis(df):
    """
    Core analysis: given the last N candles, 
    what is the probability of the NEXT candle direction?
    """
    print(f"\n📈 SEQUENCE PROBABILITY ANALYSIS")
    print("-" * 40)

    results = {}

    # After 1 candle
    for prev in ["BULL", "BEAR"]:
        subset = df[df["prev_direction"] == prev]
        if len(subset) < 10:
            continue
        bull_prob = (subset["direction"] == "BULL").mean()
        results[f"After {prev}"] = {
            "BULL": round(bull_prob * 100, 1),
            "BEAR": round((1 - bull_prob) * 100, 1),
            "count": len(subset)
        }
        print(f"After {prev:4s}: 🟢 BULL {bull_prob*100:.1f}% | 🔴 BEAR {(1-bull_prob)*100:.1f}% (n={len(subset)})")

    # After 2 candles same direction (streak)
    print("\n  -- After streaks --")
    for dir in ["BULL", "BEAR"]:
        streak2 = df[(df["prev_direction"] == dir) & (df["prev2_direction"] == dir)]
        if len(streak2) < 5:
            continue
        bull_prob = (streak2["direction"] == "BULL").mean()
        results[f"After 2x {dir}"] = {
            "BULL": round(bull_prob * 100, 1),
            "BEAR": round((1 - bull_prob) * 100, 1),
            "count": len(streak2)
        }
        print(f"After 2x {dir:4s}: 🟢 BULL {bull_prob*100:.1f}% | 🔴 BEAR {(1-bull_prob)*100:.1f}% (n={len(streak2)})")

    # After 3 candles same direction
    for dir in ["BULL", "BEAR"]:
        streak3 = df[
            (df["prev_direction"] == dir) &
            (df["prev2_direction"] == dir) &
            (df["prev3_direction"] == dir)
        ]
        if len(streak3) < 5:
            continue
        bull_prob = (streak3["direction"] == "BULL").mean()
        results[f"After 3x {dir}"] = {
            "BULL": round(bull_prob * 100, 1),
            "BEAR": round((1 - bull_prob) * 100, 1),
            "count": len(streak3)
        }
        print(f"After 3x {dir:4s}: 🟢 BULL {bull_prob*100:.1f}% | 🔴 BEAR {(1-bull_prob)*100:.1f}% (n={len(streak3)})")

    return results


# ─────────────────────────────────────────────
# RSI CALCULATION
# ─────────────────────────────────────────────
def add_rsi(df, period=4):
    """Add RSI to dataframe (RSI 4 like in the screenshots)"""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / (avg_loss + 0.00001)
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df


def rsi_analysis(df, period=4):
    """
    Analyze win probability based on RSI zones
    Key insight: RSI extremes often signal reversals
    """
    print(f"\n📉 RSI({period}) ZONE ANALYSIS")
    print("-" * 40)

    df = add_rsi(df, period)
    rsi_col = f"rsi_{period}"

    zones = [
        ("Oversold (<20)", df[df[rsi_col] < 20]),
        ("Near Oversold (20-30)", df[(df[rsi_col] >= 20) & (df[rsi_col] < 30)]),
        ("Neutral (30-70)", df[(df[rsi_col] >= 30) & (df[rsi_col] < 70)]),
        ("Near Overbought (70-80)", df[(df[rsi_col] >= 70) & (df[rsi_col] < 80)]),
        ("Overbought (>80)", df[df[rsi_col] >= 80]),
    ]

    results = {}
    for label, subset in zones:
        if len(subset) < 5:
            continue
        bull_prob = (subset["next_direction"] == "BULL").mean()
        results[label] = {
            "BULL_next": round(bull_prob * 100, 1),
            "BEAR_next": round((1 - bull_prob) * 100, 1),
            "count": len(subset)
        }
        signal = "⬆️ BUY SIGNAL" if bull_prob > 0.6 else "⬇️ SELL SIGNAL" if bull_prob < 0.4 else "➡️ NEUTRAL"
        print(f"{label:30s}: Next BULL {bull_prob*100:.1f}% | {signal} (n={len(subset)})")

    return df, results


# ─────────────────────────────────────────────
# WICK ANALYSIS
# ─────────────────────────────────────────────
def wick_analysis(df):
    """
    Wicks show rejection — key for reversal signals
    Long lower wick = buyers stepped in = bullish
    Long upper wick = sellers stepped in = bearish
    """
    print(f"\n🕯️  WICK REJECTION ANALYSIS")
    print("-" * 40)

    # High wick imbalance (upper > 2x lower = bearish rejection)
    upper_dominant = df[df["upper_lower_ratio"] > 2]
    lower_dominant = df[df["upper_lower_ratio"] < 0.5]

    results = {}

    if len(upper_dominant) > 5:
        bull_prob = (upper_dominant["next_direction"] == "BULL").mean()
        results["upper_wick_dominant"] = round(bull_prob * 100, 1)
        print(f"Upper wick dominant (bearish pin): Next BULL {bull_prob*100:.1f}% (n={len(upper_dominant)})")

    if len(lower_dominant) > 5:
        bull_prob = (lower_dominant["next_direction"] == "BULL").mean()
        results["lower_wick_dominant"] = round(bull_prob * 100, 1)
        print(f"Lower wick dominant (bullish pin): Next BULL {bull_prob*100:.1f}% (n={len(lower_dominant)})")

    return results


# ─────────────────────────────────────────────
# SIGNAL ENGINE — THE CORE
# ─────────────────────────────────────────────
def generate_signal(df, idx):
    """
    Given candle at index idx, generate a signal for the NEXT candle
    Returns: direction, confidence, reasons
    """
    if idx < 4:
        return None

    row = df.iloc[idx]
    prev = df.iloc[idx - 1]
    prev2 = df.iloc[idx - 2]
    prev3 = df.iloc[idx - 3]

    signals = []
    bull_score = 0
    bear_score = 0

    # RSI signals
    if "rsi_4" in df.columns:
        rsi = row["rsi_4"]
        if rsi < 20:
            bull_score += 3
            signals.append("RSI oversold (<20) → BUY")
        elif rsi < 30:
            bull_score += 2
            signals.append("RSI near oversold (20-30) → BUY")
        elif rsi > 80:
            bear_score += 3
            signals.append("RSI overbought (>80) → SELL")
        elif rsi > 70:
            bear_score += 2
            signals.append("RSI near overbought (70-80) → SELL")

    # Streak reversal
    if prev["direction"] == prev2["direction"] == prev3["direction"]:
        if prev["direction"] == "BULL":
            bear_score += 2
            signals.append("3x BULL streak → reversal likely BEAR")
        elif prev["direction"] == "BEAR":
            bull_score += 2
            signals.append("3x BEAR streak → reversal likely BULL")

    # Wick rejection
    if row["upper_lower_ratio"] > 2:
        bear_score += 1
        signals.append("Upper wick dominant → BEAR pressure")
    elif row["upper_lower_ratio"] < 0.5:
        bull_score += 1
        signals.append("Lower wick dominant → BULL pressure")

    # Doji after trend = reversal
    if row["direction"] == "DOJI":
        if prev["direction"] == "BULL":
            bear_score += 1
            signals.append("Doji after BULL → hesitation → BEAR")
        elif prev["direction"] == "BEAR":
            bull_score += 1
            signals.append("Doji after BEAR → hesitation → BULL")

    # Calculate confidence
    total_score = bull_score + bear_score
    if total_score == 0:
        return {"direction": None, "confidence": 0, "signals": ["No clear signal"]}

    if bull_score > bear_score:
        confidence = (bull_score / total_score) * 100
        # Scale to realistic range (50-95)
        confidence = 50 + (confidence - 50) * 0.9
        return {
            "direction": "BUY",
            "confidence": round(confidence, 1),
            "signals": signals,
            "bull_score": bull_score,
            "bear_score": bear_score
        }
    elif bear_score > bull_score:
        confidence = (bear_score / total_score) * 100
        confidence = 50 + (confidence - 50) * 0.9
        return {
            "direction": "SELL",
            "confidence": round(confidence, 1),
            "signals": signals,
            "bull_score": bull_score,
            "bear_score": bear_score
        }
    else:
        return {"direction": None, "confidence": 50, "signals": ["Conflicting signals"]}


# ─────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────
def backtest(df, min_confidence=65):
    """
    Backtest the signal engine on historical data
    Only trade signals above min_confidence
    """
    print(f"\n🧪 BACKTEST (min confidence: {min_confidence}%)")
    print("-" * 40)

    df = add_rsi(df, 4)
    df = df.reset_index(drop=True)

    trades = []
    for i in range(4, len(df) - 1):
        signal = generate_signal(df, i)
        if not signal or not signal["direction"]:
            continue
        if signal["confidence"] < min_confidence:
            continue

        # What actually happened next candle
        next_candle = df.iloc[i + 1]
        actual = "BUY" if next_candle["direction"] == "BULL" else "SELL"
        win = signal["direction"] == actual

        trades.append({
            "timestamp": df.iloc[i]["timestamp"],
            "signal": signal["direction"],
            "confidence": signal["confidence"],
            "result": "WIN" if win else "LOSS",
            "actual": actual,
        })

    if not trades:
        print("No trades generated")
        return pd.DataFrame()

    trades_df = pd.DataFrame(trades)
    wins = (trades_df["result"] == "WIN").sum()
    total = len(trades_df)
    win_rate = wins / total * 100

    print(f"Total signals: {total}")
    print(f"Wins: {wins} | Losses: {total - wins}")
    print(f"Win Rate: {win_rate:.1f}%")

    # By confidence bucket
    print("\nWin rate by confidence level:")
    trades_df["conf_bucket"] = pd.cut(
        trades_df["confidence"],
        bins=[0, 60, 70, 80, 90, 100],
        labels=["<60%", "60-70%", "70-80%", "80-90%", "90%+"]
    )
    bucket_stats = trades_df.groupby("conf_bucket", observed=True).apply(
        lambda x: pd.Series({
            "count": len(x),
            "win_rate": (x["result"] == "WIN").mean() * 100
        })
    )
    print(bucket_stats.to_string())

    return trades_df


# ─────────────────────────────────────────────
# REPORT GENERATION
# ─────────────────────────────────────────────
def generate_report(pair, timeframe):
    """Run full analysis and generate report"""
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_candles(pair, timeframe)
    if df.empty:
        return

    print(f"\n{'='*60}")
    print(f"🔬 FULL ANALYSIS REPORT: {pair} @ {timeframe}s")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    stats = basic_stats(df, pair, timeframe)
    seq = sequence_analysis(df)
    df, rsi_res = rsi_analysis(df, 4)
    wick_res = wick_analysis(df)
    trades_df = backtest(df, min_confidence=65)

    print(f"\n✅ Analysis complete for {pair} @ {timeframe}s")

    if not trades_df.empty:
        report_path = os.path.join(REPORTS_DIR, f"{pair}_{timeframe}s_backtest.csv")
        trades_df.to_csv(report_path, index=False)
        print(f"💾 Backtest saved to {report_path}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🔬 Candle Pattern Research Engine")
    print("="*40)

    # List available data
    if not os.path.exists(DB_PATH):
        print("❌ No data found. Run data_collector.py first!")
        exit(1)

    conn = sqlite3.connect(DB_PATH)
    available = pd.read_sql_query(
        "SELECT pair, timeframe, COUNT(*) as count FROM candles GROUP BY pair, timeframe",
        conn
    )
    conn.close()

    if available.empty:
        print("❌ Database is empty. Run data_collector.py first!")
        exit(1)

    print("\nAvailable data:")
    print(available.to_string(index=False))

    print("\nRunning analysis on all available data...")
    for _, row in available.iterrows():
        generate_report(row["pair"], int(row["timeframe"]))
