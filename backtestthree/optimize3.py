import numpy as np
import pandas as pd
import glob, os
from dataclasses import dataclass

RR = 3.0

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
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    return ema(tr, period)

def detect_pivots(highs, lows, left, right):
    n = len(highs)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(left, n - right):
        if highs[i] >= max(highs[i-left:i+right+1]): ph[i+right] = highs[i]
        if lows[i] <= min(lows[i-left:i+right+1]): pl[i+right] = lows[i]
    return ph, pl

def compute_metrics(trades):
    if not trades:
        return {"total":0,"wins":0,"losses":0,"win_rate":0,"total_return_pct":0,"avg_win_pct":0,"avg_loss_pct":0,"profit_factor":0,"max_dd":0}
    eq = [0.0]; wins=[]; losses=[]
    for t in trades:
        raw = (t.exit_price - t.entry) / t.entry * 100
        if t.direction == "short": raw = -raw
        r = raw * t.size
        eq.append(eq[-1] + r)
        if r > 0: wins.append(r)
        else: losses.append(r)
    eqa = np.array(eq[1:])
    peak = np.maximum.accumulate(eqa)
    dd = peak - eqa
    max_dd = np.max(dd) if len(dd) > 0 else 0
    total = eqa[-1] if len(eqa) > 0 else 0
    wr = len(wins)/len(trades)*100 if trades else 0
    aw = np.mean(wins) if wins else 0
    al = np.mean(losses) if losses else 0
    tw = sum(wins) if wins else 0
    tl = abs(sum(losses)) if losses else 0
    pf = tw/tl if tl > 0 else float('inf')
    return {"total":len(trades),"wins":len(wins),"losses":len(losses),"win_rate":wr,"total_return_pct":total,"avg_win_pct":aw,"avg_loss_pct":al,"profit_factor":pf,"max_dd":max_dd}

def backtest(df, left=10, right=10, rr=3.0, trend=True, vol_mult=1.0):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    n = len(df)
    ph, pl = detect_pivots(h, l, left, right)
    ema200 = ema(c, 200)
    atr14 = aTR(h, l, c, 14)

    last_ph = np.nan; last_pl = np.nan
    last_ent_ph = np.nan; last_ent_pl = np.nan
    trades = []; pos = None

    for i in range(n):
        if not np.isnan(ph[i]): last_ph = ph[i]
        if not np.isnan(pl[i]): last_pl = pl[i]

        if pos:
            ptype, entry, sl, tp, ei = pos
            if ptype == "long":
                if l[i] <= sl:
                    trades.append(Trade(ei,i,"long",entry,sl,sl,tp,"SL")); pos = None
                elif h[i] >= tp:
                    trades.append(Trade(ei,i,"long",entry,tp,sl,tp,"TP")); pos = None
            else:
                if h[i] >= sl:
                    trades.append(Trade(ei,i,"short",entry,sl,sl,tp,"SL")); pos = None
                elif l[i] <= tp:
                    trades.append(Trade(ei,i,"short",entry,tp,sl,tp,"TP")); pos = None
        else:
            if not np.isnan(last_ph) and c[i] > last_ph and last_ph != last_ent_ph:
                if trend and not (np.isnan(ema200[i]) or c[i] <= ema200[i]):
                    if vol_mult <= 0 or (not np.isnan(atr14[i]) and atr14[i] > 0 and (h[i]-l[i]) >= vol_mult*atr14[i]):
                        sl_val = last_pl if not np.isnan(last_pl) and last_pl < c[i] else c[i]*0.99
                        if c[i] > sl_val:
                            pos = ("long", c[i], sl_val, c[i]+rr*(c[i]-sl_val), i)
                            last_ent_ph = last_ph
            if not np.isnan(last_pl) and c[i] < last_pl and last_pl != last_ent_pl:
                if trend and not (np.isnan(ema200[i]) or c[i] >= ema200[i]):
                    if vol_mult <= 0 or (not np.isnan(atr14[i]) and atr14[i] > 0 and (h[i]-l[i]) >= vol_mult*atr14[i]):
                        sl_val = last_ph if not np.isnan(last_ph) and last_ph > c[i] else c[i]*1.01
                        if c[i] < sl_val:
                            pos = ("short", c[i], sl_val, c[i]-rr*(sl_val-c[i]), i)
                            last_ent_pl = last_pl
    return trades

VARIANTS = {}
for left in [5, 10, 15]:
    for right in [5, 10, 15]:
        for vol in [0, 0.5, 1.0, 1.5]:
            tag = f"L{left}R{right}V{vol}"
            VARIANTS[tag] = (lambda df, l=left, r=right, v=vol: backtest(df, left=l, right=r, vol_mult=v))

BASELINE_TAG = "L10R10V0"

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

all_rows = []

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    n = len(df)
    split = int(n * 0.6)

    for tag, fn in VARIANTS.items():
        try:
            trades_oos = fn(df.iloc[split:])
            m_oos = compute_metrics(trades_oos)
            all_rows.append({
                "pair": name, "tag": tag,
                "OOS_ret": m_oos["total_return_pct"], "OOS_DD": m_oos["max_dd"],
                "OOS_PF": m_oos["profit_factor"], "OOS_trades": m_oos["total"],
            })
        except:
            pass

results = pd.DataFrame(all_rows)

# Summary
print(f"{'='*110}")
print(f"  {'Variant':<20} {'OOS Ret%':<10} {'OOS DD%':<9} {'OOS PF':<7} {'OOS WinCnt':<10}")
print(f"{'='*110}")

bl = results[results["tag"] == BASELINE_TAG]
bl_r = bl["OOS_ret"].mean()
bl_d = bl["OOS_DD"].mean()
print(f"  {'BASELINE(L10R10V0)':<20} {bl_r:<+10.2f} {bl_d:<9.2f} {'N/A':<7} {sum(bl['OOS_ret']>0)}/{len(bl)}")

print()

tag_summaries = []
for tag in sorted(VARIANTS.keys()):
    sub = results[results["tag"] == tag]
    r = sub["OOS_ret"].mean()
    d = sub["OOS_DD"].mean()
    pf = sub["OOS_PF"].mean()
    wins = (sub["OOS_ret"] > 0).sum()
    tag_summaries.append((tag, r, d, pf, wins, len(sub)))
    diff = r - bl_r
    marker = " <<<" if (r > bl_r and d <= bl_d) else (" *" if r > bl_r else "")
    print(f"  {tag:<20} {r:<+10.2f} {d:<9.2f} {pf:<7.2f} {wins}/{len(sub)}{marker}")

print(f"\n{'─'*60}")
print(f"  Baseline OOS return: {bl_r:+.2f}% | OOS DD: {bl_d:.2f}%")
print(f"{'─'*60}")

# Find tags that beat baseline on return AND have same/lower DD
good = [(t, r, d, pf, w, tt) for t, r, d, pf, w, tt in tag_summaries if r > bl_r and d <= bl_d]
if good:
    good.sort(key=lambda x: -x[1])
    print(f"\n  VARIANTs that beat baseline (higher return + same/lower DD):")
    for t, r, d, pf, w, tt in good:
        print(f"    {t:<15} Ret: {r:+6.2f}%  DD: {d:.2f}%  PF: {pf:.2f}  Win: {w}/{tt}")

    print(f"\n  {'═'*50}")
    print(f"  BEST (highest return, DD <= baseline): {good[0][0]}")
    print(f"    OOS Return: {good[0][1]:+.2f}%  |  OOS DD: {good[0][2]:.2f}%  |  PF: {good[0][3]:.2f}")

print()
print(f"{'═'*50}")
print(f"  Note: Variants with V0 have NO volatility filter (trend only).")
print(f"  Variants with V0.5/V1.0/V1.5 have volatility filter (bar range >= X*ATR).")
