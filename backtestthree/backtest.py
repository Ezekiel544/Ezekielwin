import pandas as pd
import numpy as np
import glob
import os
from dataclasses import dataclass
from typing import Optional

LEFT = 10
RIGHT = 10
RR = 3.0

@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    direction: str
    entry: float
    exit: float
    sl: float
    tp: float
    exit_reason: str

def detect_pivots(highs, lows, left, right):
    n = len(highs)
    ph_detected = np.full(n, np.nan)
    pl_detected = np.full(n, np.nan)

    for i in range(left, n - right):
        if highs[i] >= max(highs[i - left : i + right + 1]):
            ph_detected[i + right] = highs[i]
        if lows[i] <= min(lows[i - left : i + right + 1]):
            pl_detected[i + right] = lows[i]

    return ph_detected, pl_detected


def backtest(filepath):
    df = pd.read_csv(filepath, sep="\t")
    highs = df["<HIGH>"].values
    lows = df["<LOW>"].values
    closes = df["<CLOSE>"].values
    n = len(df)

    ph_detected, pl_detected = detect_pivots(highs, lows, LEFT, RIGHT)

    last_ph = np.nan
    last_pl = np.nan
    trades = []
    position = None

    for i in range(n):
        if not np.isnan(ph_detected[i]):
            last_ph = ph_detected[i]
        if not np.isnan(pl_detected[i]):
            last_pl = pl_detected[i]

        if position:
            ptype, entry, sl, tp, entry_i = position
            if ptype == "long":
                if lows[i] <= sl:
                    trades.append(Trade(entry_i, i, "long", entry, sl, sl, tp, "SL"))
                    position = None
                elif highs[i] >= tp:
                    trades.append(Trade(entry_i, i, "long", entry, tp, sl, tp, "TP"))
                    position = None
            else:
                if highs[i] >= sl:
                    trades.append(Trade(entry_i, i, "short", entry, sl, sl, tp, "SL"))
                    position = None
                elif lows[i] <= tp:
                    trades.append(Trade(entry_i, i, "short", entry, tp, sl, tp, "TP"))
                    position = None
        else:
            if not np.isnan(last_ph) and closes[i] > last_ph:
                sl_val = last_pl if not np.isnan(last_pl) else closes[i] * 0.99
                if closes[i] > sl_val:
                    tp_val = closes[i] + RR * (closes[i] - sl_val)
                    position = ("long", closes[i], sl_val, tp_val, i)
            elif not np.isnan(last_pl) and closes[i] < last_pl:
                sl_val = last_ph if not np.isnan(last_ph) else closes[i] * 1.01
                if closes[i] < sl_val:
                    tp_val = closes[i] - RR * (sl_val - closes[i])
                    position = ("short", closes[i], sl_val, tp_val, i)

    return trades


def compute_metrics(trades):
    if not trades:
        return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0, "total_return_pct": 0, "avg_win_pct": 0, "avg_loss_pct": 0, "profit_factor": 0, "max_dd": 0}

    equity = [0]
    wins = []
    losses = []

    for t in trades:
        ret = (t.exit - t.entry) / t.entry * 100
        if t.direction == "short":
            ret = -ret
        equity.append(equity[-1] + ret)
        if ret > 0:
            wins.append(ret)
        else:
            losses.append(ret)

    equity = equity[1:]
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    max_dd = np.max(dd)

    total_ret = equity[-1] if equity else 0
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    total_wins = sum(wins) if wins else 0
    total_losses = abs(sum(losses)) if losses else 0
    profit_factor = total_wins / total_losses if total_losses > 0 else float("inf")

    return {
        "total": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "total_return_pct": total_ret,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "profit_factor": profit_factor,
        "max_dd": max_dd,
    }


def main():
    csv_files = sorted(glob.glob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    all_results = {}

    for f in csv_files:
        name = os.path.splitext(f)[0]
        print(f"{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        try:
            trades = backtest(f)
            m = compute_metrics(trades)
            all_results[name] = m
            if m["total"] == 0:
                print("  No trades generated.\n")
                continue
            print(f"  Trades:        {m['total']}")
            print(f"  Wins:          {m['wins']}")
            print(f"  Losses:        {m['losses']}")
            print(f"  Win Rate:      {m['win_rate']:.1f}%")
            print(f"  Total Return:  {m['total_return_pct']:.2f}%")
            print(f"  Avg Win:       {m['avg_win_pct']:.2f}%")
            print(f"  Avg Loss:      {m['avg_loss_pct']:.2f}%")
            print(f"  Profit Factor: {m['profit_factor']:.2f}")
            print(f"  Max DD:        {m['max_dd']:.2f}%\n")
        except Exception as e:
            print(f"  ERROR: {e}\n")

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    total_trades = sum(v["total"] for v in all_results.values())
    weighted_win_rate = (
        sum(v["win_rate"] * v["total"] for v in all_results.values()) / total_trades
        if total_trades
        else 0
    )
    avg_return = np.mean([v["total_return_pct"] for v in all_results.values()]) if all_results else 0
    print(f"  Total Pairs:   {len(all_results)}")
    print(f"  Total Trades:  {total_trades}")
    print(f"  Avg Win Rate:  {weighted_win_rate:.1f}%")
    print(f"  Avg Return:    {avg_return:.2f}%")


if __name__ == "__main__":
    main()
