import pandas as pd
import numpy as np
from optimize_supertrend import load_data, strategy_st, backtest, compute_metrics

# Load
df1 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (1).csv')
df2 = load_data('/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (2).csv')
df_all = pd.concat([df1, df2], ignore_index=True)
df_all.drop_duplicates(subset='Date', keep='first', inplace=True)
df_all.sort_values('Date', inplace=True)
df_all.reset_index(drop=True, inplace=True)

print("=" * 70)
print("  FINAL OPTIMIZED STRATEGY: SuperTrend(7,2) + SMA200 + CHOP38")
print("  FULL PERIOD 2017-2026")
print("=" * 70)

params = {'period': 7, 'multiplier': 2, 'sma_filter': 200, 'use_chop': True, 'chop_threshold': 38.2}
df_result = strategy_st(params, df_all)
df_back, trades = backtest(df_result)

m = compute_metrics(df_back, trades, "Full")
print(f"  Period:          {df_all['Date'].iloc[0].date()} to {df_all['Date'].iloc[-1].date()}")
print(f"  Total Return:    {m['total_return']:+.2f}%")
print(f"  Annual Return:   {m['annual_return']:+.2f}%")
print(f"  Sharpe Ratio:    {m['sharpe']:.2f}" if not np.isnan(m['sharpe']) else "  Sharpe Ratio:    N/A")
print(f"  Max Drawdown:    {m['max_dd']:.2f}%")
print(f"  Calmar Ratio:    {m['calmar']:.2f}" if not np.isnan(m['calmar']) else "  Calmar Ratio:    N/A")
print(f"  Total Trades:    {m['num_trades']}")
print(f"  Win Rate:        {m['win_rate']:.1f}%")
print(f"  Avg Win:         {m['avg_win']:+.2f}%")
print(f"  Avg Loss:        {m['avg_loss']:+.2f}%")
print(f"  Profit Factor:   {m['profit_factor']:.2f}")
print(f"  Best Trade:      {m['best_trade']:+.2f}%")
print(f"  Worst Trade:     {m['worst_trade']:+.2f}%")
print()

# Monthly equity curve
df_back['YearMonth'] = df_back['Date'].dt.to_period('M')
monthly = df_back.groupby('YearMonth')['Equity'].last().pct_change() * 100
print("  Monthly Returns (best/worst 5):")
print(f"    Best:  {monthly.nlargest(5).to_string()}")
print(f"    Worst: {monthly.nsmallest(5).to_string()}")
print()

print("  ALL TRADES:")
print(f"  {'Entry':<14} {'Exit':<14} {'Side':<6} {'Entry $':<10} {'Exit $':<10} {'PnL%':<8}")
print(f"  {'-'*62}")
for t in trades:
    print(f"  {str(t['Entry'])[:10]:<14} {str(t['Exit'])[:10]:<14} {t['Side']:<6} {t['Entry Price']:<10,.0f} {t['Exit Price']:<10,.0f} {t['PnL %']:<+8.2f}")

print()
print("=" * 70)
print("  BASELINE COMPARISON (ST(10,3) original)")
print("=" * 70)
params_base = {'period': 10, 'multiplier': 3}
df_base = strategy_st(params_base, df_all)
df_base_back, trades_base = backtest(df_base)
mb = compute_metrics(df_base_back, trades_base, "Baseline")
print(f"  Total Return:    {mb['total_return']:+.2f}%")
print(f"  Max Drawdown:    {mb['max_dd']:.2f}%")
print(f"  Sharpe:          {mb['sharpe']:.2f}")
print(f"  Calmar:          {mb['calmar']:.2f}")
print(f"  Win Rate:        {mb['win_rate']:.1f}%")
print(f"  Profit Factor:   {mb['profit_factor']:.2f}")
