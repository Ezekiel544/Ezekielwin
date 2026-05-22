import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path, parse_dates=['Date'], dayfirst=False)
    for col in ['Price', 'Open', 'High', 'Low']:
        df[col] = df[col].str.replace(',', '', regex=False).astype(float)
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def wilders_atr(df, period=14):
    high, low, close = df['High'], df['Low'], df['Price']
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    return atr

def true_range(df):
    high, low, close = df['High'], df['Low'], df['Price']
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def sma(series, period):
    return series.rolling(period).mean()

def adx(df, period=14):
    high, low, close = df['High'].values, df['Low'].values, df['Price'].values
    tr = true_range(df).values
    up_move = np.diff(high)
    down_move = np.diff(low)
    plus_dm = np.zeros(len(close))
    minus_dm = np.zeros(len(close))
    for i in range(1, len(close)):
        if up_move[i-1] > down_move[i-1] and up_move[i-1] > 0:
            plus_dm[i] = up_move[i-1]
        else:
            plus_dm[i] = 0
        if down_move[i-1] > up_move[i-1] and down_move[i-1] > 0:
            minus_dm[i] = down_move[i-1]
        else:
            minus_dm[i] = 0
    tr_series = pd.Series(tr)
    plus_dm_s = pd.Series(plus_dm)
    minus_dm_s = pd.Series(minus_dm)
    atr = tr_series.ewm(alpha=1/period, adjust=False).mean()
    pdi = 100 * plus_dm_s.ewm(alpha=1/period, adjust=False).mean() / atr
    ndi = 100 * minus_dm_s.ewm(alpha=1/period, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-10)
    adx_val = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx_val

def chopiness(df, period=14):
    high = df['High']
    low = df['Low']
    close = df['Price']
    tr_sum = true_range(df).rolling(period).sum()
    high_low_range = (high.rolling(period).max() - low.rolling(period).min())
    ratio = tr_sum / (high_low_range + 1e-10)
    ci = 100 * np.log10(ratio) / np.log10(period)
    ci = ci.clip(0, 100)
    return ci

def supertrend(df, period=10, multiplier=3, use_wilder_atr=True):
    df = df.copy()
    hl = (df['High'] + df['Low']) / 2
    if use_wilder_atr:
        atr = wilders_atr(df, period)
    else:
        atr = true_range(df).rolling(period).mean()
    upper_band = hl + multiplier * atr
    lower_band = hl - multiplier * atr
    supertrend = np.full(len(df), np.nan)
    direction = np.full(len(df), 1)
    for i in range(1, len(df)):
        if df['Price'].iloc[i-1] <= upper_band.iloc[i-1]:
            upper_band.iloc[i] = min(upper_band.iloc[i], upper_band.iloc[i-1])
        if df['Price'].iloc[i-1] >= lower_band.iloc[i-1]:
            lower_band.iloc[i] = max(lower_band.iloc[i], lower_band.iloc[i-1])
        if df['Price'].iloc[i] > upper_band.iloc[i]:
            direction[i] = 1
        elif df['Price'].iloc[i] < lower_band.iloc[i]:
            direction[i] = -1
        else:
            direction[i] = direction[i-1]
        supertrend[i] = lower_band.iloc[i] if direction[i] == 1 else upper_band.iloc[i]
    df['Direction'] = direction
    df['Supertrend'] = supertrend
    return df

def strategy_st(params, df):
    period = params.get('period', 10)
    multiplier = params.get('multiplier', 3)
    sma_filter = params.get('sma_filter', None)
    adx_filter = params.get('adx_filter', None)
    adx_period = params.get('adx_period', 14)
    adx_threshold = params.get('adx_threshold', 25)
    use_chop = params.get('use_chop', False)
    chop_period = params.get('chop_period', 14)
    chop_threshold = params.get('chop_threshold', 38.2)
    only_long = params.get('only_long', False)
    use_wilder = params.get('use_wilder_atr', True)
    df = supertrend(df, period, multiplier, use_wilder)
    if sma_filter:
        sma_val = sma(df['Price'], sma_filter)
    if adx_filter:
        adx_val = adx(df, adx_period)
    if use_chop:
        ci = chopiness(df, chop_period)
    df['Signal'] = 0
    for i in range(len(df)):
        if np.isnan(df['Direction'].iloc[i]):
            continue
        dir_val = df['Direction'].iloc[i]
        if only_long and dir_val == -1:
            continue
        if sma_filter and not np.isnan(sma_val.iloc[i]):
            if dir_val == 1 and df['Price'].iloc[i] < sma_val.iloc[i]:
                continue
            if dir_val == -1 and df['Price'].iloc[i] > sma_val.iloc[i]:
                continue
        if adx_filter and not np.isnan(adx_val.iloc[i]):
            if adx_val.iloc[i] < adx_threshold:
                continue
        if use_chop and not np.isnan(ci.iloc[i]):
            if ci.iloc[i] > chop_threshold:
                continue
        df.loc[df.index[i], 'Signal'] = dir_val
    return df

def backtest(df, initial_capital=10000, position_sizing=None):
    df = df.copy()
    df['Position'] = df['Signal'].shift(1).fillna(0)
    trades = []
    entry_price = 0
    entry_date = None
    in_position = 0
    equity = initial_capital
    equity_curve = np.full(len(df), np.nan)
    for i in range(len(df)):
        row = df.iloc[i]
        pos = row['Position']
        if position_sizing and position_sizing == 'volatility' and pos != 0:
            atr_val = wilders_atr(df.iloc[:i+1], 14).iloc[-1] if i > 14 else 0
            price = row['Price']
            if atr_val > 0 and price > 0:
                vol_pct = atr_val / price
                base_size = 1.0
                vol_size = base_size * (0.02 / max(vol_pct, 0.005))
                pos = pos * min(vol_size, 2.0)
        if pos != in_position:
            if in_position == 0 and pos != 0:
                entry_price = row['Price']
                entry_date = row['Date']
                in_position = pos
            elif in_position != 0 and pos == 0:
                exit_price = row['Price']
                pnl_pct = (exit_price - entry_price) / entry_price * 100 * (1 if in_position > 0 else -1)
                pnl_pct_actual = pnl_pct * abs(in_position) if abs(in_position) != 1 else pnl_pct
                trades.append({
                    'Entry': entry_date,
                    'Exit': row['Date'],
                    'Side': 'LONG' if in_position > 0 else 'SHORT',
                    'Entry Price': entry_price,
                    'Exit Price': exit_price,
                    'PnL %': round(pnl_pct_actual, 2),
                    'Size': abs(in_position)
                })
                in_position = 0
            elif in_position != 0 and pos != in_position:
                exit_price = row['Price']
                pnl_pct = (exit_price - entry_price) / entry_price * 100 * (1 if in_position > 0 else -1)
                pnl_pct_actual = pnl_pct * abs(in_position) if abs(in_position) != 1 else pnl_pct
                trades.append({
                    'Entry': entry_date,
                    'Exit': row['Date'],
                    'Side': 'LONG' if in_position > 0 else 'SHORT',
                    'Entry Price': entry_price,
                    'Exit Price': exit_price,
                    'PnL %': round(pnl_pct_actual, 2),
                    'Size': abs(in_position)
                })
                entry_price = row['Price']
                entry_date = row['Date']
                in_position = pos
    if in_position != 0:
        exit_price = df.iloc[-1]['Price']
        pnl_pct = (exit_price - entry_price) / entry_price * 100 * (1 if in_position > 0 else -1)
        trades.append({
            'Entry': entry_date,
            'Exit': df.iloc[-1]['Date'],
            'Side': 'LONG' if in_position > 0 else 'SHORT',
            'Entry Price': entry_price,
            'Exit Price': exit_price,
            'PnL %': round(pnl_pct, 2),
            'Size': abs(in_position)
        })
    df['Returns'] = df['Price'].pct_change().fillna(0) * df['Position']
    df['Equity'] = initial_capital * (1 + df['Returns']).cumprod()
    df['Peak'] = df['Equity'].cummax()
    df['Drawdown'] = (df['Equity'] - df['Peak']) / df['Peak'] * 100
    return df, trades

def compute_metrics(df, trades, label):
    equity_start = df['Equity'].iloc[0] if not np.isnan(df['Equity'].iloc[0]) else 10000
    total_return = (df['Equity'].iloc[-1] / equity_start - 1) * 100
    annual_return = (df['Equity'].iloc[-1] / equity_start) ** (365 / max(len(df), 1)) - 1
    annual_return_pct = annual_return * 100
    sharpe = np.nan
    if df['Returns'].std() != 0 and len(df) > 1:
        sharpe = np.sqrt(365) * df['Returns'].mean() / df['Returns'].std()
    max_dd = df['Drawdown'].min() if not df['Drawdown'].isna().all() else 0
    calmar = annual_return_pct / abs(max_dd) if max_dd != 0 else np.nan
    win_trades = [t for t in trades if t['PnL %'] > 0]
    loss_trades = [t for t in trades if t['PnL %'] <= 0]
    avg_win = np.mean([t['PnL %'] for t in win_trades]) if win_trades else 0
    avg_loss = np.mean([t['PnL %'] for t in loss_trades]) if loss_trades else 0
    profit_factor = abs(sum(t['PnL %'] for t in win_trades) / sum(t['PnL %'] for t in loss_trades)) if loss_trades and sum(t['PnL %'] for t in loss_trades) != 0 else float('inf')
    return {
        'label': label,
        'total_return': total_return,
        'annual_return': annual_return_pct,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'calmar': calmar,
        'num_trades': len(trades),
        'win_rate': len(win_trades) / max(len(trades), 1) * 100,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'best_trade': max([t['PnL %'] for t in trades]) if trades else 0,
        'worst_trade': min([t['PnL %'] for t in trades]) if trades else 0,
    }

def print_metrics(m):
    print(f"  {m['label']:<10} Return={m['total_return']:>+8.2f}%  Ann={m['annual_return']:>+6.2f}%  "
          f"Sharpe={m['sharpe']:.2f}  DD={m['max_dd']:>6.2f}%  "
          f"Calmar={m['calmar']:.2f}  Trades={m['num_trades']:>3d}  "
          f"Win={m['win_rate']:>5.1f}%  PF={m['profit_factor']:>6.2f}")

# Load data
df1 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (1).csv')
df2 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (2).csv')
df_all = pd.concat([df1, df2], ignore_index=True)
df_all.drop_duplicates(subset='Date', keep='first', inplace=True)
df_all.sort_values('Date', inplace=True)
df_all.reset_index(drop=True, inplace=True)

# Split: train = 2017-2021, test = 2022-2026
train_mask = (df_all['Date'] >= '2017-01-01') & (df_all['Date'] < '2022-01-01')
test_mask = (df_all['Date'] >= '2022-01-01') & (df_all['Date'] <= '2026-12-31')
df_train = df_all[train_mask].copy().reset_index(drop=True)
df_test = df_all[test_mask].copy().reset_index(drop=True)

print(f"\n{'='*130}")
print("  SUPERTREND STRATEGY OPTIMIZATION — In/Out of Sample")
print(f"  Train: {df_train['Date'].iloc[0].date()} to {df_train['Date'].iloc[-1].date()} ({len(df_train)} bars)")
print(f"  Test:  {df_test['Date'].iloc[0].date()} to {df_test['Date'].iloc[-1].date()} ({len(df_test)} bars)")
print(f"{'='*130}")

configs = [
    # (name, params)
    ("ST(10,3)", {'period': 10, 'multiplier': 3}),
    ("ST(7,2)", {'period': 7, 'multiplier': 2}),
    ("ST(10,2)", {'period': 10, 'multiplier': 2}),
    ("ST(14,3)", {'period': 14, 'multiplier': 3}),
    ("ST(7,3)", {'period': 7, 'multiplier': 3}),
    ("ST(20,3)", {'period': 20, 'multiplier': 3}),
    ("ST(10,1.5)", {'period': 10, 'multiplier': 1.5}),
    ("ST(10,4)", {'period': 10, 'multiplier': 4}),
    # Trend filter variants
    ("ST(10,3)+SMA200", {'period': 10, 'multiplier': 3, 'sma_filter': 200}),
    ("ST(7,2)+SMA200", {'period': 7, 'multiplier': 2, 'sma_filter': 200}),
    ("ST(10,2)+SMA200", {'period': 10, 'multiplier': 2, 'sma_filter': 200}),
    ("ST(14,3)+SMA200", {'period': 14, 'multiplier': 3, 'sma_filter': 200}),
    # ADX filter variants
    ("ST(10,3)+ADX25", {'period': 10, 'multiplier': 3, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(7,2)+ADX25", {'period': 7, 'multiplier': 2, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(10,2)+ADX25", {'period': 10, 'multiplier': 2, 'adx_filter': True, 'adx_threshold': 25}),
    # Combined filters
    ("ST(10,3)+SMA200+ADX25", {'period': 10, 'multiplier': 3, 'sma_filter': 200, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(7,2)+SMA200+ADX25", {'period': 7, 'multiplier': 2, 'sma_filter': 200, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(10,2)+SMA200+ADX25", {'period': 10, 'multiplier': 2, 'sma_filter': 200, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(14,3)+SMA200+ADX25", {'period': 14, 'multiplier': 3, 'sma_filter': 200, 'adx_filter': True, 'adx_threshold': 25}),
    # Choppiness filter (avoid sideways)
    ("ST(10,3)+CHOP38", {'period': 10, 'multiplier': 3, 'use_chop': True, 'chop_threshold': 38.2}),
    ("ST(7,2)+CHOP38", {'period': 7, 'multiplier': 2, 'use_chop': True, 'chop_threshold': 38.2}),
    ("ST(10,2)+CHOP38", {'period': 10, 'multiplier': 2, 'use_chop': True, 'chop_threshold': 38.2}),
    # Choppiness + SMA200
    ("ST(10,3)+SMA200+CHOP38", {'period': 10, 'multiplier': 3, 'sma_filter': 200, 'use_chop': True, 'chop_threshold': 38.2}),
    ("ST(7,2)+SMA200+CHOP38", {'period': 7, 'multiplier': 2, 'sma_filter': 200, 'use_chop': True, 'chop_threshold': 38.2}),
    # Only long variants (avoid short-side losses)
    ("ST(10,3) LONG-ONLY", {'period': 10, 'multiplier': 3, 'only_long': True}),
    ("ST(10,3)+SMA200 LONG-ONLY", {'period': 10, 'multiplier': 3, 'sma_filter': 200, 'only_long': True}),
    ("ST(7,2) LONG-ONLY", {'period': 7, 'multiplier': 2, 'only_long': True}),
    ("ST(7,2)+SMA200 LONG-ONLY", {'period': 7, 'multiplier': 2, 'sma_filter': 200, 'only_long': True}),
    # Additional: SMA100 filter (faster trend)
    ("ST(7,2)+SMA100", {'period': 7, 'multiplier': 2, 'sma_filter': 100}),
    ("ST(10,3)+SMA100", {'period': 10, 'multiplier': 3, 'sma_filter': 100}),
    ("ST(7,2)+SMA100+ADX25", {'period': 7, 'multiplier': 2, 'sma_filter': 100, 'adx_filter': True, 'adx_threshold': 25}),
    ("ST(10,2)+SMA100+ADX25", {'period': 10, 'multiplier': 2, 'sma_filter': 100, 'adx_filter': True, 'adx_threshold': 25}),
    # Volatility position sizing
    ("ST(10,3)+VOL-SIZE", {'period': 10, 'multiplier': 3, 'position_sizing': 'volatility'}),
    ("ST(7,2)+VOL-SIZE", {'period': 7, 'multiplier': 2, 'position_sizing': 'volatility'}),
]

results = []
for name, params in configs:
    pos_size = params.pop('position_sizing', None)
    df_train_result = strategy_st(params, df_train)
    df_train_back, trades_train = backtest(df_train_result, position_sizing=pos_size)
    m_train = compute_metrics(df_train_back, trades_train, f"Train")
    df_test_result = strategy_st(params, df_test)
    df_test_back, trades_test = backtest(df_test_result, position_sizing=pos_size)
    m_test = compute_metrics(df_test_back, trades_test, f"Test ")
    params['position_sizing'] = pos_size
    results.append((name, m_train, m_test, trades_train, trades_test, df_test_back))

print(f"\n{'='*130}")
print("  TRAINING SET RESULTS (2017-2021)")
print(f"{'='*130}")
print(f"  {'Strategy':<32} {'Return':>10} {'Ann':>8} {'Sharpe':>7} {'DD':>8} {'Calmar':>7} {'Trades':>7} {'Win%':>6} {'PF':>7}")
print(f"  {'-'*97}")
for name, m_train, m_test, _, _, _ in sorted(results, key=lambda x: x[2]['sharpe'] if not np.isnan(x[2]['sharpe']) else -999, reverse=True):
    print_metrics(m_train)

print(f"\n{'='*130}")
print("  TEST SET RESULTS (2022-2026) — SORTED BY SHARPE")
print(f"{'='*130}")
print(f"  {'Strategy':<32} {'Return':>10} {'Ann':>8} {'Sharpe':>7} {'DD':>8} {'Calmar':>7} {'Trades':>7} {'Win%':>6} {'PF':>7}")
print(f"  {'-'*97}")
for name, m_train, m_test, _, _, _ in sorted(results, key=lambda x: x[2]['sharpe'] if not np.isnan(x[2]['sharpe']) else -999, reverse=True):
    print(f"  {name:<32}", end="")
    print_metrics(m_test)

# Also sort by Calmar ratio
print(f"\n{'='*130}")
print("  TEST SET RESULTS (2022-2026) — SORTED BY CALMAR")
print(f"{'='*130}")
print(f"  {'Strategy':<32} {'Return':>10} {'Ann':>8} {'Sharpe':>7} {'DD':>8} {'Calmar':>7} {'Trades':>7} {'Win%':>6} {'PF':>7}")
print(f"  {'-'*97}")
for name, m_train, m_test, _, _, _ in sorted(results, key=lambda x: x[2]['calmar'] if not np.isnan(x[2]['calmar']) else -999, reverse=True):
    print(f"  {name:<32}", end="")
    print_metrics(m_test)

# Also sort by total return with reasonable drawdown (DD > -50%)
print(f"\n{'='*130}")
print("  TEST SET RESULTS (2022-2026) — SORTED BY RETURN (DD > -50% filter)")
print(f"{'='*130}")
print(f"  {'Strategy':<32} {'Return':>10} {'Ann':>8} {'Sharpe':>7} {'DD':>8} {'Calmar':>7} {'Trades':>7} {'Win%':>6} {'PF':>7}")
print(f"  {'-'*97}")
filtered_results = [(name, m_train, m_test, tt, lt, dfb) for name, m_train, m_test, tt, lt, dfb in results if m_test['max_dd'] > -50]
for name, m_train, m_test, _, _, _ in sorted(filtered_results, key=lambda x: x[2]['total_return'], reverse=True):
    print(f"  {name:<32}", end="")
    print_metrics(m_test)

print(f"\n{'='*130}")
print("  BEST STRATEGY — DETAILED REPORT")
print(f"{'='*130}")

# Pick the best strategy: highest Calmar on test, or highest Sharpe, or best combined
best_calmar = sorted(results, key=lambda x: x[2]['calmar'] if not np.isnan(x[2]['calmar']) else -999, reverse=True)[0]
best_sharpe = sorted(results, key=lambda x: x[2]['sharpe'] if not np.isnan(x[2]['sharpe']) else -999, reverse=True)[0]
best_return = sorted(filtered_results, key=lambda x: x[2]['total_return'], reverse=True)[0]

print(f"\n  Best by Calmar: {best_calmar[0]}")
print_metrics(best_calmar[2])
print(f"\n  Best by Sharpe: {best_sharpe[0]}")
print_metrics(best_sharpe[2])
print(f"\n  Best by Return (DD>-50%): {best_return[0]}")
print_metrics(best_return[2])

# Detailed trade analysis for best strategy
best_name = best_calmar[0]
best_trades = best_calmar[4]
print(f"\n{'='*130}")
print(f"  BEST STRATEGY DETAILED TRADE LOG: {best_name}")
print(f"{'='*130}")
if best_trades:
    print(f"  {'Entry':<14} {'Exit':<14} {'Side':<6} {'Entry $':<12} {'Exit $':<12} {'PnL%':<8} {'Size':<6}")
    print(f"  {'-'*70}")
    for t in best_trades:
        print(f"  {str(t['Entry'])[:10]:<14} {str(t['Exit'])[:10]:<14} {t['Side']:<6} {t['Entry Price']:<12,.0f} {t['Exit Price']:<12,.0f} {t['PnL %']:<+8.2f} {t.get('Size', 1.0):<6.1f}")
    win_t = [t for t in best_trades if t['PnL %'] > 0]
    loss_t = [t for t in best_trades if t['PnL %'] <= 0]
    print(f"\n  WINNING TRADES: {len(win_t)}")
    for t in win_t:
        print(f"    {str(t['Entry'])[:10]} → {str(t['Exit'])[:10]} {t['Side']:<6} {t['PnL %']:<+8.2f}%")
    print(f"\n  LOSING TRADES: {len(loss_t)}")
    for t in loss_t:
        print(f"    {str(t['Entry'])[:10]} → {str(t['Exit'])[:10]} {t['Side']:<6} {t['PnL %']:<+8.2f}%")
