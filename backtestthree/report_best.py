import numpy as np
import pandas as pd
import glob, os
from optimize import ema_vol_entry, compute_metrics, STRATEGIES_SHORT

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

all_trades_summary = []

print("=" * 72)
print("  DETAILED REPORT — BEST STRATEGY: EMA Trend + Volatility Entry")
print("=" * 72)
print()

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    trades = ema_vol_entry(df)
    m = compute_metrics(trades)

    print(f"  {name}")
    print(f"  {'─' * 68}")
    print(f"    Trades:        {m['total']}")
    print(f"    Wins/Losses:   {m['wins']}/{m['losses']}")
    print(f"    Win Rate:      {m['win_rate']:.1f}%")
    print(f"    Total Return:  {m['total_return_pct']:+.2f}%")
    print(f"    Max DD:        {m['max_dd']:.2f}%")
    print(f"    Profit Factor: {m['profit_factor']:.2f}")
    print(f"    Avg Win:       {m['avg_win_pct']:+.2f}%")
    print(f"    Avg Loss:      {m['avg_loss_pct']:+.2f}%")
    print(f"    Best Trade:    {m['best']:+.2f}%")
    print(f"    Worst Trade:   {m['worst']:+.2f}%")

    # Trade sequence
    if trades:
        wins_list = [t for t in trades if ( (t.exit_price - t.entry) / t.entry * 100 * (1 if t.direction == 'long' else -1)) > 0]
        losses_list = [t for t in trades if ( (t.exit_price - t.entry) / t.entry * 100 * (1 if t.direction == 'long' else -1)) <= 0]
        avg_win_r = np.mean([(t.exit_price - t.entry) / (t.entry - t.sl) for t in wins_list]) if wins_list else 0
        avg_loss_r = np.mean([(t.exit_price - t.entry) / (t.entry - t.sl) for t in losses_list]) if losses_list else 0
        print(f"    Avg Win R-mult: {avg_win_r:.2f}R")
        print(f"    Avg Loss R-mult: {avg_loss_r:.2f}R")

        # Direction breakdown
        longs = [t for t in trades if t.direction == 'long']
        shorts = [t for t in trades if t.direction == 'short']
        if longs:
            lm = compute_metrics(longs)
            print(f"    Longs:  {len(longs)} trades, {lm['wins']}W/{lm['losses']}L, {lm['total_return_pct']:+.2f}%")
        if shorts:
            sm = compute_metrics(shorts)
            print(f"    Shorts: {len(shorts)} trades, {sm['wins']}W/{sm['losses']}L, {sm['total_return_pct']:+.2f}%")

    print()


# Summary
print("=" * 72)
print("  OVERALL SUMMARY")
print("=" * 72)
print()
all_returns = []
all_dds = []
all_wins = []
all_losses = []
all_pfs = []

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    trades = ema_vol_entry(df)
    m = compute_metrics(trades)
    all_returns.append(m["total_return_pct"])
    all_dds.append(m["max_dd"])
    all_wins.append(m["wins"])
    all_losses.append(m["losses"])
    all_pfs.append(m["profit_factor"])

avg_ret = np.mean(all_returns)
avg_dd = np.mean(all_dds)
total_trades = sum(all_wins) + sum(all_losses)
total_wins = sum(all_wins)
total_losses = sum(all_losses)
avg_pf = np.mean(all_pfs)
profitable_pairs = sum(1 for r in all_returns if r > 0)

print(f"  Pairs tested:        {len(csv_files)}")
print(f"  Profitable OOS:      {profitable_pairs}/{len(csv_files)}")
print(f"  Total trades:        {total_trades}")
print(f"  Avg total return:    {avg_ret:+.2f}%")
print(f"  Avg max drawdown:    {avg_dd:.2f}%")
print(f"  Avg profit factor:   {avg_pf:.2f}")
print(f"  Total win rate:      {total_wins / total_trades * 100:.1f}%" if total_trades > 0 else "  No trades")

print()
print("  BEST PERFORMING PAIRS:")
for i, (f, r) in enumerate(sorted(zip(csv_files, all_returns), key=lambda x: -x[1])):
    name = os.path.splitext(f)[0]
    print(f"    {i+1}. {name:<30} {r:+.2f}%")
