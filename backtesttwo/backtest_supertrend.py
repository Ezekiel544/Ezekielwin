import pandas as pd
import numpy as np

def load_data(path):
    df = pd.read_csv(path, parse_dates=['Date'], dayfirst=False)
    for col in ['Price', 'Open', 'High', 'Low']:
        df[col] = df[col].str.replace(',', '', regex=False).astype(float)
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def supertrend(df, period=10, multiplier=3):
    hl = (df['High'] + df['Low']) / 2
    atr = df['High'].rolling(period).max() - df['Low'].rolling(period).min()
    atr = atr.ewm(span=period, adjust=False).mean()
    # atr = df['High'].sub(df['Low']).rolling(period).mean()  # simpler ATR

    # ATR-based bands
    upper_band = hl + multiplier * atr
    lower_band = hl - multiplier * atr

    supertrend = np.full(len(df), np.nan)
    direction = np.full(len(df), 1)  # 1 = uptrend, -1 = downtrend

    for i in range(period, len(df)):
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

    df['Supertrend'] = supertrend
    df['Direction'] = direction
    return df

def backtest(df, initial_capital=10000):
    df['Signal'] = 0
    df.loc[df['Direction'] == 1, 'Signal'] = 1
    df.loc[df['Direction'] == -1, 'Signal'] = -1

    df['Position'] = df['Signal'].shift(1)
    df['Position'].fillna(0, inplace=True)

    df['Returns'] = df['Price'].pct_change() * df['Position']

    # Trade log
    trades = []
    entry_price = 0
    entry_date = None
    in_position = 0

    for i in range(len(df)):
        row = df.iloc[i]
        pos = row['Position']

        if pos != in_position:
            if in_position == 0 and pos != 0:
                entry_price = row['Price']
                entry_date = row['Date']
                in_position = pos
            elif in_position != 0 and pos == 0:
                exit_price = row['Price']
                pnl = (exit_price - entry_price) / entry_price * 100 * in_position
                trades.append({
                    'Entry': entry_date,
                    'Exit': row['Date'],
                    'Side': 'LONG' if in_position == 1 else 'SHORT',
                    'Entry Price': entry_price,
                    'Exit Price': exit_price,
                    'PnL %': round(pnl, 2)
                })
                in_position = 0
            elif in_position != 0 and pos != in_position:
                exit_price = row['Price']
                pnl = (exit_price - entry_price) / entry_price * 100 * in_position
                trades.append({
                    'Entry': entry_date,
                    'Exit': row['Date'],
                    'Side': 'LONG' if in_position == 1 else 'SHORT',
                    'Entry Price': entry_price,
                    'Exit Price': exit_price,
                    'PnL %': round(pnl, 2)
                })
                entry_price = row['Price']
                entry_date = row['Date']
                in_position = pos

    if in_position != 0:
        exit_price = df.iloc[-1]['Price']
        pnl = (exit_price - entry_price) / entry_price * 100 * in_position
        trades.append({
            'Entry': entry_date,
            'Exit': df.iloc[-1]['Date'],
            'Side': 'LONG' if in_position == 1 else 'SHORT',
            'Entry Price': entry_price,
            'Exit Price': exit_price,
            'PnL %': round(pnl, 2)
        })

    df['Equity'] = initial_capital * (1 + df['Returns']).cumprod()
    df['Peak'] = df['Equity'].cummax()
    df['Drawdown'] = (df['Equity'] - df['Peak']) / df['Peak'] * 100

    return df, trades

def report(df, trades, label):
    total_returns = (df['Equity'].iloc[-1] / 10000 - 1) * 100
    sharpe = np.nan
    if df['Returns'].std() != 0:
        sharpe = np.sqrt(365) * df['Returns'].mean() / df['Returns'].std()

    win_trades = [t for t in trades if t['PnL %'] > 0]
    loss_trades = [t for t in trades if t['PnL %'] <= 0]
    total_pnl = sum(t['PnL %'] for t in trades)
    avg_win = np.mean([t['PnL %'] for t in win_trades]) if win_trades else 0
    avg_loss = np.mean([t['PnL %'] for t in loss_trades]) if loss_trades else 0
    profit_factor = abs(sum(t['PnL %'] for t in win_trades) / sum(t['PnL %'] for t in loss_trades)) if loss_trades and sum(t['PnL %'] for t in loss_trades) != 0 else float('inf')

    print(f"\n{'='*60}")
    print(f"  SUPERTREND BACKTEST RESULTS — {label}")
    print(f"{'='*60}")
    print(f"  Period:          {df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()}")
    print(f"  Total Return:    {total_returns:+.2f}%")
    print(f"  Sharpe Ratio:    {sharpe:.2f}" if not np.isnan(sharpe) else "  Sharpe Ratio:    N/A")
    print(f"  Max Drawdown:    {df['Drawdown'].min():.2f}%")
    print(f"  Total Trades:    {len(trades)}")
    print(f"  Win Rate:        {len(win_trades)}/{len(trades)} ({len(win_trades)/len(trades)*100:.1f}%)" if trades else "  Win Rate:        N/A")
    print(f"  Avg Win:         {avg_win:+.2f}%")
    print(f"  Avg Loss:        {avg_loss:+.2f}%")
    print(f"  Profit Factor:   {profit_factor:.2f}" if profit_factor != float('inf') else "  Profit Factor:   Inf")
    print(f"  Best Trade:      {max(t['PnL %'] for t in trades):+.2f}%" if trades else "")
    print(f"  Worst Trade:     {min(t['PnL %'] for t in trades):+.2f}%" if trades else "")
    print(f"{'='*60}\n")

    # Top 10 trades
    if trades:
        print("  Top 10 Trades:")
        print(f"  {'Date':<14} {'Side':<6} {'Entry':<12} {'Exit':<12} {'PnL%':<8}")
        print(f"  {'-'*50}")
        for t in sorted(trades, key=lambda x: abs(x['PnL %']), reverse=True)[:10]:
            print(f"  {str(t['Exit'])[:10]:<14} {t['Side']:<6} {t['Entry Price']:<12,.0f} {t['Exit Price']:<12,.0f} {t['PnL %']:<+8.2f}")

# Load data
df1 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (1).csv')
df2 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (2).csv')

# Backtest with SuperTrend (ATR period=10, multiplier=3 — standard defaults)
for df, label in [(df1, 'BTCUSD Daily (2017–2026)'), (df2, 'BTCUSD Daily (Apr–May 2026)')]:
    df_st = supertrend(df.copy(), period=10, multiplier=3)
    df_result, trades = backtest(df_st)
    report(df_result, trades, label)
