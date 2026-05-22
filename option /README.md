# 🚀 IQ Option AI Scalping Engine
## Phase 1 — Data Collection + Pattern Analysis + Signal Generation

---

## What's in here

| File | Purpose |
|------|---------|
| `data_collector.py` | Connects to IQ Option, pulls candle data, stores to SQLite + CSV |
| `pattern_analyzer.py` | Analyzes candle patterns, RSI zones, sequences, backtests |
| `signal_generator.py` | Live monitor — generates formatted signals in real time |

---

## Setup

### 1. Install Python dependencies
```bash
pip install iqoptionapi pandas numpy matplotlib scikit-learn xgboost
```

### 2. Add your credentials
Open `data_collector.py` and `signal_generator.py`, update:
```python
EMAIL = "your_iqoption_email"
PASSWORD = "your_iqoption_password"
```

---

## How to use

### Step 1 — Collect Data
```bash
python data_collector.py
```
- Choose option 1 to collect historical data for all pairs
- This pulls 1000 candles per pair per timeframe
- Stored in `data/candles.db` and `data/*.csv`

### Step 2 — Analyze Patterns
```bash
python pattern_analyzer.py
```
- Analyzes all collected data
- Shows you:
  - Sequence probabilities (after 2x BULL, what happens?)
  - RSI zone win rates
  - Wick rejection patterns
  - Full backtest results

### Step 3 — Run Live Signals
```bash
python signal_generator.py
```
- Monitors all pairs in real time
- Only fires signals above your confidence threshold (default: 75%)
- Formats them exactly like Telegram signals

---

## Signal Format Output
```
🚨 SIGNAL ALERT!
==============================
📊 🇦🇺/🇯🇵 AUDJPY (OTC)
⏱️ Timeframe: 1-min expiry
🤖 AI Confidence: 81%
🕰 Entry Time: 8:39 PM
📉 Direction: 🟢 BUY

📊 Martingale Levels:
• Level 1 → 8:40 PM
• Level 2 → 8:41 PM
• Level 3 → 8:42 PM

📝 Reasons:
• RSI oversold (<20) → BUY
• 3x BEAR streak → reversal likely BULL
• Lower wick dominant → BULL pressure
```

---

## Phase Roadmap

- ✅ Phase 1: Data Collection
- ✅ Phase 2: Pattern Analysis + Backtest
- ✅ Phase 3: Basic Signal Engine
- 🔜 Phase 4: ML Probability Scoring (XGBoost)
- 🔜 Phase 5: Telegram Bot Integration
- 🔜 Phase 6: Dashboard + Auto Analytics

---

## Important Notes

- Use **PRACTICE account** for data collection (already set in code)
- The `min_confidence` threshold is your filter — higher = fewer but better signals
- Always track your own results to validate signal quality
- Never risk money you can't afford to lose on any signal system
