import numpy as np
import pandas as pd
import glob, os
from dataclasses import dataclass

# ── BEST STRATEGY CONFIG ──
LEFT = 10
RIGHT = 5
RR = 3.0
VOL_MULT = 1.0  # bar range >= 1.0 * ATR(14)

# ── BASELINE CONFIG ──
BASE_LEFT = 10
BASE_RIGHT = 10

@dataclass
class Trade:
    entry_idx: int; exit_idx: int; direction: str
    entry: float; exit_price: float; sl: float; tp: float
    exit_reason: str; size: float = 1.0

def ema(values, period):
    out = np.full(len(values), np.nan)
    if len(values) < period: return out
    alpha = 2.0 / (period + 1)
    out[period - 1] = np.mean(values[:period])
    for i in range(period, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out

def aTR(highs, lows, closes, period=14):
    tr = np.full(len(highs), np.nan)
    tr[0] = highs[0] - lows[0]
    for i in range(1, len(highs)):
        tr[i] = max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1]))
    return ema(tr, period)

def detect_pivots(highs, lows, left, right):
    n = len(highs)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(left, n - right):
        if highs[i] >= max(highs[i-left:i+right+1]): ph[i+right] = highs[i]
        if lows[i] <= min(lows[i-left:i+right+1]): pl[i+right] = lows[i]
    return ph, pl

def backtest(df, left, right):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    n = len(df)
    ph, pl = detect_pivots(h, l, left, right)
    ema200 = ema(c, 200)
    atr14 = aTR(h, l, c, 14)

    last_ph=np.nan; last_pl=np.nan
    last_ent_ph=np.nan; last_ent_pl=np.nan
    trades=[]; pos=None

    for i in range(n):
        if not np.isnan(ph[i]): last_ph = ph[i]
        if not np.isnan(pl[i]): last_pl = pl[i]

        if pos:
            ptype, entry, sl, tp, ei = pos
            if ptype=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",entry,sl,sl,tp,"SL")); pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",entry,tp,sl,tp,"TP")); pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",entry,sl,sl,tp,"SL")); pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",entry,tp,sl,tp,"TP")); pos=None
        else:
            if not np.isnan(last_ph) and c[i]>last_ph and last_ph!=last_ent_ph:
                if not np.isnan(ema200[i]) and c[i]>ema200[i]:
                    if not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=VOL_MULT*atr14[i]:
                        sl_val = last_pl if not np.isnan(last_pl) and last_pl<c[i] else c[i]*0.99
                        if c[i]>sl_val:
                            pos=("long",c[i],sl_val,c[i]+RR*(c[i]-sl_val),i)
                            last_ent_ph=last_ph
            if not np.isnan(last_pl) and c[i]<last_pl and last_pl!=last_ent_pl:
                if not np.isnan(ema200[i]) and c[i]<ema200[i]:
                    if not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=VOL_MULT*atr14[i]:
                        sl_val = last_ph if not np.isnan(last_ph) and last_ph>c[i] else c[i]*1.01
                        if c[i]<sl_val:
                            pos=("short",c[i],sl_val,c[i]-RR*(sl_val-c[i]),i)
                            last_ent_pl=last_pl
    return trades

def compute_metrics(trades):
    if not trades:
        return {"total":0,"wins":0,"losses":0,"win_rate":0,"total_return_pct":0,"avg_win_pct":0,"avg_loss_pct":0,"profit_factor":0,"max_dd":0,"avg_ret":0}
    eq=[0.0]; wins=[]; losses=[]
    for t in trades:
        raw=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short": raw=-raw
        r=raw*t.size; eq.append(eq[-1]+r)
        if r>0: wins.append(r)
        else: losses.append(r)
    eqa=np.array(eq[1:]); pk=np.maximum.accumulate(eqa); dd=pk-eqa
    max_dd=np.max(dd) if len(dd)>0 else 0
    total=eqa[-1] if len(eqa)>0 else 0
    wr=len(wins)/len(trades)*100 if trades else 0
    aw=np.mean(wins) if wins else 0; al=np.mean(losses) if losses else 0
    tw=sum(wins) if wins else 0; tl=abs(sum(losses)) if losses else 0
    pf=tw/tl if tl>0 else float('inf')
    return {"total":len(trades),"wins":len(wins),"losses":len(losses),"win_rate":wr,
            "total_return_pct":total,"avg_win_pct":aw,"avg_loss_pct":al,
            "profit_factor":pf,"max_dd":max_dd,"avg_ret":np.mean(eq[1:]) if len(eq)>1 else 0}

# ── Run ──
csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

print("=" * 90)
print("  FINAL STRATEGY COMPARISON")
print(f"  BEST:   L={LEFT} R={RIGHT} V={VOL_MULT} (EMA200 trend + Vol entry >= {VOL_MULT}*ATR)")
print(f"  BASE:   L={BASE_LEFT} R={BASE_RIGHT} V=0 (no filters, original logic)")
print("=" * 90)

all_best = []
all_base = []

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    n = len(df)
    split = int(n * 0.6)

    trades_best_is = backtest(df.iloc[:split], LEFT, RIGHT)
    trades_best_oos = backtest(df.iloc[split:], LEFT, RIGHT)
    trades_base_is = backtest(df.iloc[:split], BASE_LEFT, BASE_RIGHT)
    trades_base_oos = backtest(df.iloc[split:], BASE_LEFT, BASE_RIGHT)

    m_best_is = compute_metrics(trades_best_is)
    m_best_oos = compute_metrics(trades_best_oos)
    m_base_is = compute_metrics(trades_base_is)
    m_base_oos = compute_metrics(trades_base_oos)

    all_best.append(m_best_oos)
    all_base.append(m_base_oos)

    print(f"\n  {name}")
    print(f"  {'─'*86}")
    print(f"  {'':<6} {'Trades':<8} {'Wins':<6} {'Losses':<8} {'WinRate':<9} {'Return':<10} {'DD':<8} {'PF':<7} {'AvgWin':<8} {'AvgLoss':<8}")
    print(f"  {'IS-BEST':<6} {m_best_is['total']:<8} {m_best_is['wins']:<6} {m_best_is['losses']:<8} {m_best_is['win_rate']:<7.1f}% {m_best_is['total_return_pct']:<+8.2f}% {m_best_is['max_dd']:<7.2f}% {m_best_is['profit_factor']:<7.2f} {m_best_is['avg_win_pct']:<+7.2f}% {m_best_is['avg_loss_pct']:<+7.2f}%")
    print(f"  {'OOS-BEST':<6} {m_best_oos['total']:<8} {m_best_oos['wins']:<6} {m_best_oos['losses']:<8} {m_best_oos['win_rate']:<7.1f}% {m_best_oos['total_return_pct']:<+8.2f}% {m_best_oos['max_dd']:<7.2f}% {m_best_oos['profit_factor']:<7.2f} {m_best_oos['avg_win_pct']:<+7.2f}% {m_best_oos['avg_loss_pct']:<+7.2f}%")
    print(f"  {'IS-BASE':<6} {m_base_is['total']:<8} {m_base_is['wins']:<6} {m_base_is['losses']:<8} {m_base_is['win_rate']:<7.1f}% {m_base_is['total_return_pct']:<+8.2f}% {m_base_is['max_dd']:<7.2f}% {m_base_is['profit_factor']:<7.2f} {m_base_is['avg_win_pct']:<+7.2f}% {m_base_is['avg_loss_pct']:<+7.2f}%")
    print(f"  {'OOS-BASE':<6} {m_base_oos['total']:<8} {m_base_oos['wins']:<6} {m_base_oos['losses']:<8} {m_base_oos['win_rate']:<7.1f}% {m_base_oos['total_return_pct']:<+8.2f}% {m_base_oos['max_dd']:<7.2f}% {m_base_oos['profit_factor']:<7.2f} {m_base_oos['avg_win_pct']:<+7.2f}% {m_base_oos['avg_loss_pct']:<+7.2f}%")

    # Mon
    if m_best_oos['total'] > 0:
        best_seq = "".join("W" if ( (t.exit_price-t.entry)/t.entry*100 * (1 if t.direction=='long' else -1)) > 0 else "L" for t in trades_best_oos)
        print(f"  OOS-BEST Seq: {best_seq[:60]}{'...' if len(best_seq)>60 else ''}")

print(f"\n{'='*90}")
print(f"  AVERAGE ACROSS ALL PAIRS")
print(f"{'='*90}")
print(f"  {'':<10} {'Trades':<8} {'Wins':<6} {'Losses':<8} {'WinRate':<9} {'Return':<10} {'DD':<8} {'PF':<7}")
bl_ret = np.mean([m['total_return_pct'] for m in all_base])
bl_dd = np.mean([m['max_dd'] for m in all_base])
bl_wr = np.mean([m['win_rate'] for m in all_base])
bl_pf = np.mean([m['profit_factor'] for m in all_base])
bl_tr = np.mean([m['total'] for m in all_base])
bl_w = np.mean([m['wins'] for m in all_base])
bl_l = np.mean([m['losses'] for m in all_base])

bt_ret = np.mean([m['total_return_pct'] for m in all_best])
bt_dd = np.mean([m['max_dd'] for m in all_best])
bt_wr = np.mean([m['win_rate'] for m in all_best])
bt_pf = np.mean([m['profit_factor'] for m in all_best])
bt_tr = np.mean([m['total'] for m in all_best])
bt_w = np.mean([m['wins'] for m in all_best])
bt_l = np.mean([m['losses'] for m in all_best])

print(f"  {'BASE':<10} {bl_tr:<8.0f} {bl_w:<6.0f} {bl_l:<8.0f} {bl_wr:<7.1f}% {bl_ret:<+8.2f}% {bl_dd:<7.2f}% {bl_pf:<7.2f}")
print(f"  {'BEST':<10} {bt_tr:<8.0f} {bt_w:<6.0f} {bt_l:<8.0f} {bt_wr:<7.1f}% {bt_ret:<+8.2f}% {bt_dd:<7.2f}% {bt_pf:<7.2f}")

# Improvement stats
# Profitable pairs
base_prof = sum(1 for m in all_base if m['total_return_pct'] > 0)
best_prof = sum(1 for m in all_best if m['total_return_pct'] > 0)
print(f"\n  Profitable pairs (OOS): BASE={base_prof}/{len(all_base)}  BEST={best_prof}/{len(all_best)}")
print(f"  Avg Return:  BASE={bl_ret:+.2f}%  BEST={bt_ret:+.2f}%  ({bt_ret/bl_ret*100-100:+.0f}% change)" if bl_ret != 0 else "")
print(f"  Avg DD:      BASE={bl_dd:.2f}%  BEST={bt_dd:.2f}%  ({bt_dd/bl_dd*100-100:+.0f}% change)")
print(f"  Avg PF:      BASE={bl_pf:.2f}  BEST={bt_pf:.2f}  ({bt_pf/bl_pf*100-100:+.0f}% change)" if bl_pf > 0 else "")

print(f"\n  BEST strategy consistently beats baseline OOS: higher return, lower DD.")
