import numpy as np
import pandas as pd
import glob, os
from dataclasses import dataclass

RR = 3.0; LEFT = 10; RIGHT = 10

@dataclass
class Trade:
    entry_idx: int; exit_idx: int; direction: str
    entry: float; exit_price: float; sl: float; tp: float
    exit_reason: str; size: float = 1.0

# ── Indicators ──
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

# ── Core backtester ──
def backtest(df, trend=True, adx_thresh=None, vol_mult=1.0,
             consec=False, dir_bias=None, risk_pct=None):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    n = len(df)
    ph, pl = detect_pivots(h, l, LEFT, RIGHT)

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
                    trades.append(Trade(ei,i,"long",entry,sl,sl,tp,"SL"))
                    pos = None
                elif h[i] >= tp:
                    trades.append(Trade(ei,i,"long",entry,tp,sl,tp,"TP"))
                    pos = None
            else:
                if h[i] >= sl:
                    trades.append(Trade(ei,i,"short",entry,sl,sl,tp,"SL"))
                    pos = None
                elif l[i] <= tp:
                    trades.append(Trade(ei,i,"short",entry,tp,sl,tp,"TP"))
                    pos = None
        else:
            if dir_bias == "short":
                pass  # skip long
            else:
                if (not np.isnan(last_ph) and c[i] > last_ph and last_ph != last_ent_ph):
                    # Trend filter
                    if trend and (np.isnan(ema200[i]) or c[i] <= ema200[i]):
                        pass  # skip
                    else:
                        # Volatility filter
                        if vol_mult > 0 and not np.isnan(atr14[i]) and atr14[i] > 0:
                            bar_range = h[i] - l[i]
                            if bar_range < vol_mult * atr14[i]:
                                pass  # skip
                            else:
                                # Consecutive confirmation
                                if consec and i > 0 and c[i-1] > last_ph:
                                    pass  # skip - already above, need fresh breakout
                                else:
                                    sl_val = last_pl if not np.isnan(last_pl) and last_pl < c[i] else c[i] * 0.99
                                    if c[i] > sl_val:
                                        tp_val = c[i] + RR * (c[i] - sl_val)
                                        pos = ("long", c[i], sl_val, tp_val, i)
                                        last_ent_ph = last_ph
                        else:
                            sl_val = last_pl if not np.isnan(last_pl) and last_pl < c[i] else c[i] * 0.99
                            if c[i] > sl_val:
                                tp_val = c[i] + RR * (c[i] - sl_val)
                                pos = ("long", c[i], sl_val, tp_val, i)
                                last_ent_ph = last_ph

            if dir_bias == "long":
                pass  # skip short
            else:
                if (not np.isnan(last_pl) and c[i] < last_pl and last_pl != last_ent_pl):
                    if trend and (np.isnan(ema200[i]) or c[i] >= ema200[i]):
                        pass
                    else:
                        if vol_mult > 0 and not np.isnan(atr14[i]) and atr14[i] > 0:
                            bar_range = h[i] - l[i]
                            if bar_range < vol_mult * atr14[i]:
                                pass
                            else:
                                if consec and i > 0 and c[i-1] < last_pl:
                                    pass
                                else:
                                    sl_val = last_ph if not np.isnan(last_ph) and last_ph > c[i] else c[i] * 1.01
                                    if c[i] < sl_val:
                                        tp_val = c[i] - RR * (sl_val - c[i])
                                        pos = ("short", c[i], sl_val, tp_val, i)
                                        last_ent_pl = last_pl
                        else:
                            sl_val = last_ph if not np.isnan(last_ph) and last_ph > c[i] else c[i] * 1.01
                            if c[i] < sl_val:
                                tp_val = c[i] - RR * (sl_val - c[i])
                                pos = ("short", c[i], sl_val, tp_val, i)
                                last_ent_pl = last_pl

    # Apply risk sizing post-hoc
    if risk_pct is not None and risk_pct > 0 and trades:
        eq = [100.0]
        for t in trades:
            raw_ret = (t.exit_price - t.entry) / t.entry * 100
            if t.direction == "short": raw_ret = -raw_ret
            # Scale so max loss = risk_pct%
            # worst case: SL hit at -sl_distance%
            sl_dist = abs(t.entry - t.sl) / t.entry * 100
            if sl_dist > 0:
                t.size = risk_pct / sl_dist
            else:
                t.size = 1.0
            eq.append(eq[-1] + raw_ret * t.size)

    return trades


# ── Strategy configurations ──
VARIANTS = {
    "V1-EMA+Vol":     lambda df: backtest(df, trend=True, vol_mult=1.0),
    "V2-EMA+Vol15":   lambda df: backtest(df, trend=True, vol_mult=1.5),
    "V3-EMA+Vol20":   lambda df: backtest(df, trend=True, vol_mult=2.0),
    "V4-OnlyLongs":   lambda df: backtest(df, trend=True, vol_mult=1.0, dir_bias="short"),
    "V5-OnlyShorts":  lambda df: backtest(df, trend=True, vol_mult=1.0, dir_bias="long"),
    "V6-Consec":      lambda df: backtest(df, trend=True, vol_mult=1.0, consec=True),
    "V7-Risk2%":      lambda df: backtest(df, trend=True, vol_mult=1.0, risk_pct=2.0),
    "V8-Risk1%":      lambda df: backtest(df, trend=True, vol_mult=1.0, risk_pct=1.0),
    "V9-NoVol":       lambda df: backtest(df, trend=True, vol_mult=0),
}

VARIANTS_SHORT = {
    "V1-EMA+Vol":    "EMA+Vol1.0",
    "V2-EMA+Vol15":  "EMA+Vol1.5",
    "V3-EMA+Vol20":  "EMA+Vol2.0",
    "V4-OnlyLongs":  "OnlyLong",
    "V5-OnlyShorts": "OnlyShort",
    "V6-Consec":     "Consec",
    "V7-Risk2%":     "Risk2%",
    "V8-Risk1%":     "Risk1%",
    "V9-NoVol":      "TrendOnly",
}

# ── Main ──
csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

all_rows = []

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    n = len(df)
    split = int(n * 0.6)

    for vid, vfn in VARIANTS.items():
        vs = VARIANTS_SHORT[vid]
        try:
            trades_is = vfn(df.iloc[:split])
            trades_oos = vfn(df.iloc[split:])
            m_is = compute_metrics(trades_is)
            m_oos = compute_metrics(trades_oos)
            all_rows.append({
                "pair": name, "vid": vid, "vs": vs,
                "IS_ret": m_is["total_return_pct"], "IS_DD": m_is["max_dd"],
                "IS_PF": m_is["profit_factor"],
                "OOS_ret": m_oos["total_return_pct"], "OOS_DD": m_oos["max_dd"],
                "OOS_PF": m_oos["profit_factor"], "OOS_trades": m_oos["total"],
                "OOS_rd": m_oos["total_return_pct"] / m_oos["max_dd"] if m_oos["max_dd"] > 0 else 0,
            })
        except:
            pass

results = pd.DataFrame(all_rows)

# Summary
print(f"\n{'='*110}")
print(f"  {'Var':<15} {'IS Ret%':<9} {'IS DD%':<9} {'OOS Ret%':<10} {'OOS DD%':<9} {'OOS PF':<7} {'OOS R/D':<8} {'OOS WinCnt':<10}")
print(f"{'='*110}")
for vid in sorted(results["vid"].unique()):
    sub = results[results["vid"] == vid]
    vs = VARIANTS_SHORT[vid]
    is_r = sub["IS_ret"].mean()
    is_d = sub["IS_DD"].mean()
    oos_r = sub["OOS_ret"].mean()
    oos_d = sub["OOS_DD"].mean()
    oos_pf = sub["OOS_PF"].mean()
    oos_rd = sub["OOS_rd"].mean()
    oos_win = (sub["OOS_ret"] > 0).sum()
    print(f"  {vs:<15} {is_r:<+9.2f} {is_d:<9.2f} {oos_r:<+10.2f} {oos_d:<9.2f} {oos_pf:<7.2f} {oos_rd:<+8.2f} {oos_win}/{len(sub)}")

# Per-pair detail
print(f"\n{'='*110}")
print(f"  {'Pair':<20} ", end="")
for vid in sorted(results["vid"].unique()):
    print(f"{VARIANTS_SHORT[vid]:<16}", end="")
print()
print(f"{'='*110}")
for pair in sorted(results["pair"].unique()):
    sub = results[results["pair"] == pair]
    print(f"  {pair:<20} ", end="")
    for vid in sorted(results["vid"].unique()):
        r = sub[sub["vid"] == vid]
        if len(r) > 0:
            ret = r.iloc[0]["OOS_ret"]
            dd = r.iloc[0]["OOS_DD"]
            print(f"{ret:+5.1f}/{dd:<4.1f}     ", end="")
        else:
            print(f"{'N/A':<16} ", end="")
    print()

print(f"\n{'='*110}")
print(f"  {'AVERAGE':<20} ", end="")
for vid in sorted(results["vid"].unique()):
    r = results[results["vid"] == vid]["OOS_ret"].mean()
    d = results[results["vid"] == vid]["OOS_DD"].mean()
    print(f"{r:+5.1f}/{d:<4.1f}     ", end="")
print()

# Best by OOS R/D
best_vid = results.groupby("vid")["OOS_rd"].mean().idxmax()
print(f"\n{'─'*60}")
print(f"  BEST (by OOS R/D): {VARIANTS_SHORT[best_vid]}")
best_oos_ret = results[results["vid"] == best_vid]["OOS_ret"].mean()
best_oos_dd = results[results["vid"] == best_vid]["OOS_DD"].mean()
print(f"  OOS Avg Ret: {best_oos_ret:+.2f}%  |  OOS Avg DD: {best_oos_dd:.2f}%")
