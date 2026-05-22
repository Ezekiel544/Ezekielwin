import pandas as pd
import numpy as np
import os
from datetime import datetime

# ─────────────────────────────────────────────────
# 1. SCORING LOGIC
# ─────────────────────────────────────────────────
# Score = Calmar x log10(max(N, 10)) x sqrt(min(max(PF,0.1), 3) / 3)
#   Calmar = AnnReturn / |MaxDD|  (balances reward & risk in one ratio)
#   log10(N) = statistical confidence (separate dimension)
#   sqrt(PF/3) = trade quality bonus (separate dimension)

def compute_score(metrics):
    calmar = metrics.get('Calmar', 0)
    if np.isnan(calmar) or calmar <= 0:
        return 0.0
    n = metrics.get('Num Trades', 0)
    pf = metrics.get('Profit Factor', 1.0)
    if np.isinf(pf) or pf > 10: pf = 3.0
    pf = max(pf, 0.1)
    return round(calmar * np.log10(max(n, 10)) * np.sqrt(min(pf, 3.0) / 3.0), 4)

# ─────────────────────────────────────────────────
# 2. DATA LOADER
# ─────────────────────────────────────────────────

DATA_DIR = '/Users/admin/Desktop/Ezekielwin/backtesttwo'

def load_m15_csv(path):
    raw = pd.read_csv(path, sep='\t', dtype=str)
    raw.columns = [c.strip('<>') for c in raw.columns]
    raw['Datetime'] = pd.to_datetime(raw['DATE'] + ' ' + raw['TIME'], format='%Y.%m.%d %H:%M:%S')
    df = pd.DataFrame()
    df['Date'] = raw['Datetime']
    for col in ['OPEN', 'HIGH', 'LOW', 'CLOSE']:
        df[col.capitalize()] = raw[col].astype(float)
    df['Price'] = df['Close']
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def discover_assets():
    assets = []
    for f in os.listdir(DATA_DIR):
        if not f.endswith('.csv'): continue
        if f.startswith('GBP-USD_15') and os.path.getsize(os.path.join(DATA_DIR, f)) < 100: continue
        if f.startswith('Bitcoin'): continue
        if   'AUDCAD' in f: name='AUDCAD'
        elif 'EURGBP' in f: name='EURGBP'
        elif 'EURUSD' in f: name='EURUSD'
        elif 'GBPCAD' in f: name='GBPCAD'
        elif 'GBPUSD' in f: name='GBPUSD'
        elif 'XAUUSD' in f: name='XAUUSD'
        else: continue
        assets.append({'name': name, 'file': f})
    return assets

# ─────────────────────────────────────────────────
# 3. INDICATORS (VECTORIZED)
# ─────────────────────────────────────────────────

def ema(series, period):
    return pd.Series(series).ewm(span=period, adjust=False).mean().values

def sma(series, period):
    return pd.Series(series).rolling(period).mean().values

def rsi(price, period=14):
    delta = np.diff(price, prepend=price[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = np.full_like(price, np.nan)
    avg_loss = np.full_like(price, np.nan)
    n = len(price)
    if n > period:
        avg_gain[period] = np.mean(gain[1:period+1])
        avg_loss[period] = np.mean(loss[1:period+1])
        for i in range(period+1, n):
            avg_gain[i] = (avg_gain[i-1] * (period - 1) + gain[i]) / period
            avg_loss[i] = (avg_loss[i-1] * (period - 1) + loss[i]) / period
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))

def atr_func(high, low, close, period=14):
    prev = np.roll(close, 1)
    prev[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    result = np.full_like(tr, np.nan)
    n = len(tr)
    if n > period:
        result[period] = np.mean(tr[1:period+1])
        for i in range(period+1, n):
            result[i] = (result[i-1] * (period - 1) + tr[i]) / period
    return result

def bollinger_bands(price, period=20, std_dev=2):
    mid = sma(price, period)
    std = pd.Series(price).rolling(period).std(ddof=0).values
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower

def stochastic(high, low, close, k_period=14, d_period=3):
    hh = pd.Series(high).rolling(k_period).max().values
    ll = pd.Series(low).rolling(k_period).min().values
    k = 100 * (close - ll) / (hh - ll + 1e-10)
    d = sma(k, d_period)
    return k, d

def macd(price, fast=12, slow=26, signal=9):
    ema_fast = ema(price, fast)
    ema_slow = ema(price, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def donchian(high, low, period=20):
    upper = pd.Series(high).rolling(period).max().values
    lower = pd.Series(low).rolling(period).min().values
    return upper, lower

# ─────────────────────────────────────────────────
# 4. BACKTEST ENGINE
# ─────────────────────────────────────────────────

def backtest(price, signal, init_capital=10000):
    n = len(price)
    position = np.zeros(n)
    position[1:] = signal[:-1]
    trades = []
    entry_price_val = 0
    in_pos = 0
    for i in range(n):
        pos = position[i]
        if pos != in_pos:
            if in_pos == 0 and pos != 0:
                entry_price_val = price[i]
                in_pos = pos
            else:
                pnl = (price[i] - entry_price_val) / entry_price_val * 100 * (1 if in_pos > 0 else -1)
                trades.append({
                    'Side': 'LONG' if in_pos > 0 else 'SHORT',
                    'Entry Price': entry_price_val, 'Exit Price': price[i],
                    'PnL %': round(pnl, 2)
                })
                if pos != 0 and pos != in_pos:
                    entry_price_val = price[i]
                    in_pos = pos
                else:
                    in_pos = 0
    if in_pos != 0:
        pnl = (price[-1] - entry_price_val) / entry_price_val * 100 * (1 if in_pos > 0 else -1)
        trades.append({
            'Side': 'LONG' if in_pos > 0 else 'SHORT',
            'Entry Price': entry_price_val, 'Exit Price': price[-1],
            'PnL %': round(pnl, 2)
        })
    returns = np.diff(price, prepend=price[0]) / price[0] * position
    returns[0] = 0
    equity = init_capital * np.cumprod(1 + returns)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak * 100
    return trades, returns, equity, dd

def compute_metrics(trades, returns, equity, dd):
    start = equity[0] if not np.isnan(equity[0]) else 10000
    total_ret = (equity[-1] / start - 1) * 100
    n_days = len(returns)
    ann_ret = (equity[-1] / start) ** (365 / max(n_days, 1)) - 1
    ann_ret_pct = ann_ret * 100
    sharpe = np.nan
    if np.std(returns) != 0 and n_days > 1:
        sharpe = np.sqrt(365) * np.mean(returns) / np.std(returns)
    max_dd = np.min(dd) if not np.all(np.isnan(dd)) else 0
    calmar = ann_ret_pct / abs(max_dd) if max_dd != 0 else np.nan
    win_t = [t for t in trades if t['PnL %'] > 0]
    loss_t = [t for t in trades if t['PnL %'] <= 0]
    avg_win = np.mean([t['PnL %'] for t in win_t]) if win_t else 0
    avg_loss = np.mean([t['PnL %'] for t in loss_t]) if loss_t else 0
    sum_win = sum(t['PnL %'] for t in win_t) if win_t else 0
    sum_loss = sum(t['PnL %'] for t in loss_t) if loss_t else 0
    pf = abs(sum_win / sum_loss) if loss_t and sum_loss != 0 else (999 if win_t else 0)
    best_t = max([t['PnL %'] for t in trades]) if trades else 0
    worst_t = min([t['PnL %'] for t in trades]) if trades else 0
    metrics = {
        'Total Return %': round(total_ret, 2),
        'Ann Return %': round(ann_ret_pct, 2),
        'Sharpe': round(sharpe, 4) if not np.isnan(sharpe) else 0,
        'Max DD %': round(max_dd, 2),
        'Calmar': round(calmar, 4) if not np.isnan(calmar) else 0,
        'Num Trades': len(trades),
        'Win Rate %': round(len(win_t) / max(len(trades), 1) * 100, 1),
        'Avg Win %': round(avg_win, 2),
        'Avg Loss %': round(avg_loss, 2),
        'Profit Factor': round(pf, 4) if pf != 999 else 999,
        'Best Trade %': round(best_t, 2),
        'Worst Trade %': round(worst_t, 2),
    }
    metrics['Score'] = compute_score(metrics)
    return metrics

# ─────────────────────────────────────────────────
# 5. STRATEGY DEFINITIONS
# ─────────────────────────────────────────────────
# Each strategy is a function(price, high, low, close) -> signal array
# signal: 1 = long, -1 = short, 0 = flat

STRATEGIES = []

# --- Mean Reversion: RSI ---
def make_rsi_mr(period, oversold, overbought):
    def strat(p, h, l, c):
        r = rsi(c, period)
        signal = np.zeros(len(c))
        for i in range(period, len(c)):
            if not np.isnan(r[i]):
                if r[i] < oversold: signal[i] = 1
                elif r[i] > overbought: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("RSI(14) <30/>70", make_rsi_mr(14, 30, 70)))
STRATEGIES.append(("RSI(14) <25/>75", make_rsi_mr(14, 25, 75)))
STRATEGIES.append(("RSI(7) <30/>70", make_rsi_mr(7, 30, 70)))
STRATEGIES.append(("RSI(7) <25/>75", make_rsi_mr(7, 25, 75)))

# --- RSI + SMA Trend Filter ---
def make_rsi_trend(period, oversold, overbought, sma_period):
    def strat(p, h, l, c):
        r = rsi(c, period)
        sp = sma(p, sma_period)
        signal = np.zeros(len(c))
        for i in range(max(period, sma_period), len(c)):
            if np.isnan(r[i]) or np.isnan(sp[i]): continue
            if r[i] < oversold and p[i] > sp[i]: signal[i] = 1
            elif r[i] > overbought and p[i] < sp[i]: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("RSI(14)+SMA96 <30/>70", make_rsi_trend(14, 30, 70, 96)))
STRATEGIES.append(("RSI(14)+SMA96 <25/>75", make_rsi_trend(14, 25, 75, 96)))
STRATEGIES.append(("RSI(7)+SMA48 <30/>70", make_rsi_trend(7, 30, 70, 48)))

# --- Bollinger Bands Mean Reversion ---
def make_bb(period, std):
    def strat(p, h, l, c):
        upper, mid, lower = bollinger_bands(c, period, std)
        signal = np.zeros(len(c))
        for i in range(period, len(c)):
            if np.isnan(upper[i]) or np.isnan(lower[i]): continue
            if c[i] < lower[i]: signal[i] = 1
            elif c[i] > upper[i]: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("BB(20,2)", make_bb(20, 2)))
STRATEGIES.append(("BB(20,2.5)", make_bb(20, 2.5)))
STRATEGIES.append(("BB(48,2)", make_bb(48, 2)))
STRATEGIES.append(("BB(96,2)", make_bb(96, 2)))

# --- Bollinger + RSI confirmation ---
def make_bb_rsi(bb_period, bb_std, rsi_period, rsi_thresh):
    def strat(p, h, l, c):
        upper, mid, lower = bollinger_bands(c, bb_period, bb_std)
        r = rsi(c, rsi_period)
        signal = np.zeros(len(c))
        for i in range(max(bb_period, rsi_period), len(c)):
            if np.isnan(upper[i]) or np.isnan(lower[i]) or np.isnan(r[i]): continue
            if c[i] < lower[i] and r[i] < 50: signal[i] = 1
            elif c[i] > upper[i] and r[i] > 50: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("BB(20,2)+RSI(14) conf", make_bb_rsi(20, 2, 14, 50)))

# --- Stochastic Mean Reversion ---
def make_stoch(k_period, d_period, oversold, overbought):
    def strat(p, h, l, c):
        k, d = stochastic(h, l, c, k_period, d_period)
        signal = np.zeros(len(c))
        for i in range(k_period + d_period, len(c)):
            if np.isnan(k[i]) or np.isnan(d[i]): continue
            if k[i] < oversold and d[i] < oversold: signal[i] = 1
            elif k[i] > overbought and d[i] > overbought: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("Stoch(14,3) <20/>80", make_stoch(14, 3, 20, 80)))
STRATEGIES.append(("Stoch(14,3) <15/>85", make_stoch(14, 3, 15, 85)))
STRATEGIES.append(("Stoch(7,3) <20/>80", make_stoch(7, 3, 20, 80)))

# --- Donchian Breakout ---
def make_donchian(period):
    def strat(p, h, l, c):
        upper, lower = donchian(h, l, period)
        signal = np.zeros(len(c))
        for i in range(period, len(c)):
            if np.isnan(upper[i]) or np.isnan(lower[i]): continue
            if c[i] > upper[i-1]: signal[i] = 1
            elif c[i] < lower[i-1]: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("Donchian(24) breakout", make_donchian(24)))
STRATEGIES.append(("Donchian(48) breakout", make_donchian(48)))
STRATEGIES.append(("Donchian(96) breakout", make_donchian(96)))
STRATEGIES.append(("Donchian(168) breakout", make_donchian(168)))

# --- Donchian + ATR filter (volatility-adjusted) ---
def make_donchian_atr(dc_period, atr_period, atr_mult):
    def strat(p, h, l, c):
        upper, lower = donchian(h, l, dc_period)
        atr = atr_func(h, l, c, atr_period)
        signal = np.zeros(len(c))
        for i in range(max(dc_period, atr_period), len(c)):
            if np.isnan(upper[i]) or np.isnan(lower[i]) or np.isnan(atr[i]): continue
            atr_pct = atr[i] / p[i]
            if c[i] > upper[i-1] and atr_pct > atr_mult * 0.001: signal[i] = 1
            elif c[i] < lower[i-1] and atr_pct > atr_mult * 0.001: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("Donchian(48)+ATR filter", make_donchian_atr(48, 14, 1)))

# --- EMA Crossover Trend Following ---
def make_ema_cross(fast, slow):
    def strat(p, h, l, c):
        ef = ema(c, fast)
        es = ema(c, slow)
        signal = np.zeros(len(c))
        for i in range(1, len(c)):
            if np.isnan(ef[i]) or np.isnan(es[i]): continue
            if not np.isnan(ef[i-1]) and not np.isnan(es[i-1]):
                if ef[i-1] <= es[i-1] and ef[i] > es[i]: signal[i] = 1
                elif ef[i-1] >= es[i-1] and ef[i] < es[i]: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("EMA(12)xEMA(26) cross", make_ema_cross(12, 26)))
STRATEGIES.append(("EMA(24)xEMA(50) cross", make_ema_cross(24, 50)))
STRATEGIES.append(("EMA(48)xEMA(96) cross", make_ema_cross(48, 96)))

# --- MACD Crossover ---
def make_macd(fast, slow, sig):
    def strat(p, h, l, c):
        macd_line, signal_line, hist = macd(c, fast, slow, sig)
        signal = np.zeros(len(c))
        for i in range(1, len(c)):
            if np.isnan(hist[i]) or np.isnan(hist[i-1]): continue
            if hist[i-1] < 0 and hist[i] > 0: signal[i] = 1
            elif hist[i-1] > 0 and hist[i] < 0: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("MACD(12,26,9) cross", make_macd(12, 26, 9)))
STRATEGIES.append(("MACD(24,52,18) cross", make_macd(24, 52, 18)))

# --- Keltner Channel Breakout ---
def make_keltner(ema_period, atr_period, atr_mult):
    def strat(p, h, l, c):
        mid = ema(c, ema_period)
        atr = atr_func(h, l, c, atr_period)
        signal = np.zeros(len(c))
        for i in range(max(ema_period, atr_period), len(c)):
            if np.isnan(mid[i]) or np.isnan(atr[i]): continue
            upper = mid[i] + atr_mult * atr[i]
            lower = mid[i] - atr_mult * atr[i]
            if c[i] > upper: signal[i] = 1
            elif c[i] < lower: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("Keltner(20,14,2)", make_keltner(20, 14, 2)))
STRATEGIES.append(("Keltner(48,14,2)", make_keltner(48, 14, 2)))

# --- RSI Divergence (simplified) + SMA Trend ---
def make_rsi_div_trend(rsi_period, sma_period):
    def strat(p, h, l, c):
        r = rsi(c, rsi_period)
        sp = sma(p, sma_period)
        signal = np.zeros(len(c))
        for i in range(max(rsi_period * 2, sma_period), len(c)):
            if np.isnan(r[i]) or np.isnan(sp[i]): continue
            if r[i] < 30 and c[i] > sp[i]: signal[i] = 1
            elif r[i] > 70 and c[i] < sp[i]: signal[i] = -1
        return signal
    return strat

STRATEGIES.append(("RSI(14)+SMA192 <30/>70", make_rsi_div_trend(14, 192)))

# ─────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────

assets = discover_assets()
print(f"Discovered {len(assets)} M15 assets:")
for a in assets:
    df = load_m15_csv(os.path.join(DATA_DIR, a['file']))
    print(f"  {a['name']:>8}  {df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()}  ({len(df):,} bars)")

per_asset_rows = []

for asset in assets:
    df = load_m15_csv(os.path.join(DATA_DIR, asset['file']))
    price = df['Price'].values
    high = df['High'].values
    low = df['Low'].values
    close = df['Price'].values

    print(f"\n  Running {len(STRATEGIES)} strategies on {asset['name']}...")

    for strat_name, strat_func in STRATEGIES:
        signal = strat_func(price, high, low, close)
        trades, returns, equity, dd = backtest(price, signal)
        metrics = compute_metrics(trades, returns, equity, dd)
        metrics['Strategy'] = strat_name
        metrics['Asset'] = asset['name']
        metrics['Timeframe'] = 'M15'
        per_asset_rows.append(metrics)

# Aggregate per strategy across assets
strat_names = list(set(r['Strategy'] for r in per_asset_rows))
ranking_rows = []
for sname in strat_names:
    srows = [r for r in per_asset_rows if r['Strategy'] == sname]
    scores = [r['Score'] for r in srows]
    row = {
        'Strategy': sname,
        'Timeframe': 'M15',
        'Num Assets': len(srows),
        'Score': round(np.mean(scores), 4),
        'Score Min': round(min(scores), 4),
        'Score Max': round(max(scores), 4),
        'Score Std': round(np.std(scores), 4),
    }
    for key in ['Total Return %', 'Ann Return %', 'Sharpe', 'Max DD %', 'Calmar',
                'Num Trades', 'Win Rate %', 'Profit Factor']:
        vals = [r[key] for r in srows]
        if key == 'Num Trades': row[key] = int(np.mean(vals))
        elif key in ('Sharpe', 'Profit Factor'): row[key] = round(np.mean(vals), 4)
        else: row[key] = round(np.mean(vals), 2)
    ranking_rows.append(row)

ranking_df = pd.DataFrame(ranking_rows)
ranking_df.sort_values('Score', ascending=False, inplace=True)
ranking_df.reset_index(drop=True, inplace=True)

per_asset_df = pd.DataFrame(per_asset_rows)
cols = ['Strategy', 'Timeframe', 'Asset', 'Score', 'Total Return %', 'Ann Return %',
        'Sharpe', 'Max DD %', 'Calmar', 'Num Trades', 'Win Rate %', 'Avg Win %',
        'Avg Loss %', 'Profit Factor', 'Best Trade %', 'Worst Trade %']
per_asset_df = per_asset_df[cols]

# ─────────────────────────────────────────────────
# 7. OUTPUT XLSX
# ─────────────────────────────────────────────────

xlsx_path = os.path.join(DATA_DIR, 'strategy_ranking.xlsx')
with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
    ranking_df.to_excel(writer, sheet_name='Ranking', index=True, index_label='Rank')
    per_asset_df.to_excel(writer, sheet_name='Per-Asset Details', index=False)

print(f"\n{'='*80}")
print(f"  RANKING SAVED: {xlsx_path}")
print(f"{'='*80}")
print(f"\n  {'Rank':<5} {'Score':<9} {'Strategy':<35} {'Ann%':>8} {'DD%':>8} {'Calmar':<8} {'Trades':<6} {'Win%':>6} {'PF':<7}")
print(f"  {'-'*95}")
for rank, (_, row) in enumerate(ranking_df.iterrows(), 1):
    print(f"  {rank:<5} {row['Score']:<9.4f} {row['Strategy']:<35} {row['Ann Return %']:>+7.2f}% {row['Max DD %']:>7.2f}% {row['Calmar']:<8.4f} {row['Num Trades']:<6} {row['Win Rate %']:>5.1f}% {row['Profit Factor']:<7.4f}")

print(f"\nTop 5 Strategies:")
for rank, (_, row) in enumerate(ranking_df.head(5).iterrows(), 1):
    print(f"  #{rank}: {row['Strategy']} — Score={row['Score']:.4f}, Calmar={row['Calmar']:.4f}, Ann={row['Ann Return %']:+.1f}%, DD={row['Max DD %']:.1f}%, PF={row['Profit Factor']:.2f}, Trades={row['Num Trades']}")
