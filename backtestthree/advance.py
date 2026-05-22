import numpy as np
import pandas as pd
import glob, os, json, base64
from dataclasses import dataclass
from io import StringIO

RR = 3.0; LEFT = 10; RIGHT = 5

@dataclass
class Trade:
    entry_idx: int; exit_idx: int; direction: str
    entry: float; exit_price: float; sl: float; tp: float
    exit_reason: str; size: float = 1.0; regime: str = ""

# ── Indicators ──
def ema(values, period):
    out = np.full(len(values), np.nan)
    if len(values) < period: return out
    a = 2.0/(period+1)
    out[period-1] = np.mean(values[:period])
    for i in range(period, len(values)):
        out[i] = a*values[i] + (1-a)*out[i-1]
    return out

def aTR(highs, lows, closes, period=14):
    tr = np.full(len(highs), np.nan)
    tr[0] = highs[0]-lows[0]
    for i in range(1, len(highs)):
        tr[i] = max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1]))
    return ema(tr, period)

def ema_nan(values, period):
    out = np.full(len(values), np.nan)
    valid = np.where(~np.isnan(values))[0]
    if len(valid) < period: return out
    a = 2.0/(period+1)
    start = valid[period-1]
    out[start] = np.nanmean(values[:start+1])
    for i in range(start+1, len(values)):
        out[i] = a*values[i] + (1-a)*out[i-1] if not np.isnan(values[i]) else out[i-1]
    return out

def adx(highs, lows, closes, period=14):
    n = len(highs); pdm=np.zeros(n); mdm=np.zeros(n); tr=np.zeros(n)
    tr[0]=highs[0]-lows[0]
    for i in range(1,n):
        u=highs[i]-highs[i-1]; d=lows[i-1]-lows[i]
        if u>d and u>0: pdm[i]=u
        if d>u and d>0: mdm[i]=d
        tr[i]=max(highs[i]-lows[i],abs(highs[i]-closes[i-1]),abs(lows[i]-closes[i-1]))
    atr=ema(tr,period); spdm=ema(pdm,period); smdm=ema(mdm,period)
    pdi=np.full(n,np.nan); mdi=np.full(n,np.nan)
    for i in range(period,n):
        if atr[i] and atr[i]>0: pdi[i]=100*spdm[i]/atr[i]; mdi[i]=100*smdm[i]/atr[i]
    dx=np.full(n,np.nan)
    for i in range(period*2,n):
        if pdi[i]+mdi[i]>0: dx[i]=100*abs(pdi[i]-mdi[i])/(pdi[i]+mdi[i])
    return ema_nan(dx,period)

def macd(closes, fast=12, slow=26, signal=9):
    e1=ema(closes,fast); e2=ema(closes,slow)
    macd_line=e1-e2
    sig=ema_nan(macd_line,signal)
    hist=macd_line-sig
    return macd_line, sig, hist

def detect_pivots(highs, lows, left, right):
    n=len(highs); ph=np.full(n,np.nan); pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if highs[i]>=max(highs[i-left:i+right+1]): ph[i+right]=highs[i]
        if lows[i]<=min(lows[i-left:i+right+1]): pl[i+right]=lows[i]
    return ph, pl

def compute_metrics(trades):
    if not trades:
        return {"total":0,"wins":0,"losses":0,"win_rate":0,"total_return_pct":0,
                "avg_win_pct":0,"avg_loss_pct":0,"profit_factor":0,"max_dd":0,
                "avg_ret":0,"best":0,"worst":0,"sharpe":0}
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
    avg_r=np.mean(eq[1:]) if len(eq)>1 else 0
    std_r=np.std(eq[1:]) if len(eq)>1 else 1
    sharpe=np.sqrt(252*96)*avg_r/std_r if std_r>0 else 0  # ~daily bars for M15
    return {"total":len(trades),"wins":len(wins),"losses":len(losses),"win_rate":wr,
            "total_return_pct":total,"avg_win_pct":aw,"avg_loss_pct":al,
            "profit_factor":pf,"max_dd":max_dd,"avg_ret":avg_r,"best":max(eq[1:]) if len(eq)>1 else 0,
            "worst":min(eq[1:]) if len(eq)>1 else 0,"sharpe":sharpe}

# ── Core backtester ──
def backtest(df, left=LEFT, right=RIGHT, rr=RR,
             ema_fast=None, ema_slow=200,
             adx_min=None, vol_min=1.0,
             consec=False, trail=False,
             macd_conf=False, risk_pct=None):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df)
    ph,pl=detect_pivots(h,l,left,right)
    emaS=ema(c,ema_slow)
    emaF=ema(c,ema_fast) if ema_fast else None
    atr14=aTR(h,l,c,14)
    adx_vals=adx(h,l,c,14) if adx_min else None
    _,_,mhist=macd(c) if macd_conf else (None,None,None)

    last_ph=np.nan; last_pl=np.nan
    last_ent_ph=np.nan; last_ent_pl=np.nan
    trades=[]; pos=None

    for i in range(n):
        if not np.isnan(ph[i]): last_ph=ph[i]
        if not np.isnan(pl[i]): last_pl=pl[i]

        if pos:
            ptype,entry,sl,tp,ei,trailed=pos
            if ptype=="long":
                if trail and not trailed and h[i]>=(entry+(entry-sl)):
                    sl=entry+(entry-sl)*0.1  # move to just above breakeven
                    trailed=True
                if l[i]<=sl:
                    trades.append(Trade(ei,i,"long",entry,sl,sl,tp,"SL")); pos=None
                elif not trail and h[i]>=tp:
                    trades.append(Trade(ei,i,"long",entry,tp,sl,tp,"TP")); pos=None
                elif trail:
                    # Check if TP hit (trail after 1:1 means 1:1 becomes new SL, so we need 2:3 remaining to get to 3:3)
                    if h[i]>=tp:
                        trades.append(Trade(ei,i,"long",entry,tp,sl,tp,"TP")); pos=None
            else:
                if trail and not trailed and l[i]<=(entry-(sl-entry)):
                    sl=entry-(sl-entry)*0.1; trailed=True
                if h[i]>=sl:
                    trades.append(Trade(ei,i,"short",entry,sl,sl,tp,"SL")); pos=None
                elif not trail and l[i]<=tp:
                    trades.append(Trade(ei,i,"short",entry,tp,sl,tp,"TP")); pos=None
                elif trail:
                    if l[i]<=tp:
                        trades.append(Trade(ei,i,"short",entry,tp,sl,tp,"TP")); pos=None
        else:
            enter=False; regime=""
            # Long
            if not np.isnan(last_ph) and c[i]>last_ph and last_ph!=last_ent_ph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    ok=True
                    if ema_fast and not (not np.isnan(emaF[i]) and c[i]>emaF[i]): ok=False
                    if ok:
                        vol_ok = vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                        adx_ok = not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                        macd_ok = not macd_conf or (not np.isnan(mhist[i]) and mhist[i]>0)
                        cons_ok = not consec or (i>0 and not (c[i-1]>last_ph))
                        # For consec with false: we need this to be the FIRST close above
                        # "consec=False" means we don't require consecutive closes
                        # "consec=True" means we require it's NOT consecutive (fresh breakout)
                        if consec:
                            cons_ok = (i==0) or (c[i-1]<=last_ph)  # previous bar was NOT above

                        if vol_ok and adx_ok and macd_ok and cons_ok:
                            sl_val=last_pl if not np.isnan(last_pl) and last_pl<c[i] else c[i]*0.99
                            if c[i]>sl_val:
                                tp_val=c[i]+rr*(c[i]-sl_val)
                                pos=("long",c[i],sl_val,tp_val,i,False)
                                last_ent_ph=last_ph; enter=True
                                regime="T" if (adx_vals is not None and not np.isnan(adx_vals[i]) and adx_vals[i]>25) else "M"
            if not enter and not np.isnan(last_pl) and c[i]<last_pl and last_pl!=last_ent_pl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    ok=True
                    if ema_fast and not (not np.isnan(emaF[i]) and c[i]<emaF[i]): ok=False
                    if ok:
                        vol_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                        adx_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                        macd_ok=not macd_conf or (not np.isnan(mhist[i]) and mhist[i]<0)
                        if consec:
                            cons_ok=(i==0) or (c[i-1]>=last_pl)
                        else:
                            cons_ok=True
                        if vol_ok and adx_ok and macd_ok and cons_ok:
                            sl_val=last_ph if not np.isnan(last_ph) and last_ph>c[i] else c[i]*1.01
                            if c[i]<sl_val:
                                tp_val=c[i]-rr*(sl_val-c[i])
                                pos=("short",c[i],sl_val,tp_val,i,False)
                                last_ent_pl=last_pl; enter=True
                                regime="T" if (adx_vals is not None and not np.isnan(adx_vals[i]) and adx_vals[i]>25) else "M"

    # Apply risk sizing
    if risk_pct and risk_pct>0 and trades:
        for t in trades:
            sl_dist=abs(t.entry-t.sl)/t.entry*100
            if sl_dist>0: t.size=risk_pct/sl_dist
    return trades

# ── Strategies to test ──
def make_tag(**kw):
    parts=[]
    for k,v in kw.items():
        if v is not None and v!=False and v!=200:
            parts.append(f"{k}={v}")
    return "_".join(parts) if parts else "base"

STRATS = {
    "Base (L10R5V1.0)": lambda df: backtest(df),
    "EMA50+200":  lambda df: backtest(df, ema_fast=50),
    "ADX20":      lambda df: backtest(df, adx_min=20),
    "ADX25":      lambda df: backtest(df, adx_min=25),
    "Vol08":      lambda df: backtest(df, vol_min=0.8),
    "Consec":     lambda df: backtest(df, consec=True),
    "Trail":      lambda df: backtest(df, trail=True),
    "MACD":       lambda df: backtest(df, macd_conf=True),
    "Risk1%":     lambda df: backtest(df, risk_pct=1.0),
    "Risk2%":     lambda df: backtest(df, risk_pct=2.0),
    "ADX+Vol08":  lambda df: backtest(df, adx_min=20, vol_min=0.8),
    "ADX+Consec": lambda df: backtest(df, adx_min=20, consec=True),
    "All-Qual":   lambda df: backtest(df, ema_fast=50, adx_min=20, vol_min=0.8, consec=True, macd_conf=True),
    "All-Aggr":   lambda df: backtest(df, adx_min=20, vol_min=0.8),
}

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

all_data = {}  # pair -> {strat -> {IS: metrics, OOS: metrics, trades: [...]}}

for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    n = len(df); split = int(n * 0.6)
    df_is = df.iloc[:split]; df_oos = df.iloc[split:]

    for sname, sfn in STRATS.items():
        try:
            tis = sfn(df_is); tos = sfn(df_oos)
            mis = compute_metrics(tis); moos = compute_metrics(tos)
            if name not in all_data: all_data[name]={}
            all_data[name][sname] = {"IS":mis,"OOS":moos,"trades":tos}
        except:
            if name not in all_data: all_data[name]={}
            all_data[name][sname] = {"IS":{"total":0},"OOS":{"total":0},"trades":[]}

# ── Build summary ──
print("="*130)
hdr = f"  {'Strategy':<18}"
for sid in STRATS:
    hdr += f"  {sid:<14}"
print(hdr)
print("="*130)

# Per-strategy averages
strat_avgs = {s:[] for s in STRATS}
strat_oos_dd = {s:[] for s in STRATS}
strat_oos_win = {s:[] for s in STRATS}
strat_oos_pf = {s:[] for s in STRATS}
strat_oos_sharpe = {s:[] for s in STRATS}

for sname in STRATS:
    oos_rets = []
    oos_dds = []
    oos_pfs = []
    oos_sharpes = []
    oos_wins = 0
    for pair in all_data:
        d = all_data[pair].get(sname,{})
        moos = d.get("OOS",{})
        r = moos.get("total_return_pct",0)
        dd = moos.get("max_dd",0)
        pf = moos.get("profit_factor",0)
        sh = moos.get("sharpe",0)
        oos_rets.append(r); oos_dds.append(dd)
        oos_pfs.append(pf); oos_sharpes.append(sh)
        if r > 0: oos_wins += 1
    strat_avgs[sname] = oos_rets
    strat_oos_dd[sname] = oos_dds
    strat_oos_win[sname] = oos_wins
    strat_oos_pf[sname] = oos_pfs
    strat_oos_sharpe[sname] = oos_sharpes

# Rank by avg OOS return / DD
strat_scores = []
for sname in STRATS:
    avg_r = np.mean(strat_avgs[sname])
    avg_d = np.mean(strat_oos_dd[sname])
    avg_pf = np.mean(strat_oos_pf[sname])
    wins = strat_oos_win[sname]
    n_pairs = len(all_data)
    rd = avg_r/avg_d if avg_d > 0 else 0
    strat_scores.append((sname, avg_r, avg_d, avg_pf, wins, rd, np.mean(strat_oos_sharpe[sname])))

strat_scores.sort(key=lambda x: -x[1])  # sort by return

print(f"  {'Strategy':<18} {'OOS Ret':>9} {'OOS DD':>8} {'PF':>6} {'Win':>5} {'R/D':>7} {'Sharpe':>8}")
print("-"*70)
for sname, r, d, pf, w, rd, sh in strat_scores:
    m = " <<<" if w >= 5 else ""
    print(f"  {sname:<18} {r:>+9.2f}% {d:>8.2f}% {pf:>6.2f} {w}/{len(all_data):>4} {rd:>7.2f} {sh:>8.2f}{m}")

print()
print(f"{'─'*60}")
print(f"  Top by return:")
for sname, r, d, pf, w, rd, sh in strat_scores[:5]:
    print(f"    {sname:<18}  Ret: {r:+6.2f}%  DD: {d:.2f}%  PF: {pf:.2f}")

print()
print("─"*60)
print("  Strategies where OOS DD <= 14%:")
for sname, r, d, pf, w, rd, sh in strat_scores:
    if d <= 14.0 and w >= 3:
        print(f"    {sname:<18}  Ret: {r:+6.2f}%  DD: {d:.2f}%  PF: {pf:.2f}  Win: {w}/{len(all_data)}")

print()
print("─"*60)
best_by_rd = max(strat_scores, key=lambda x: x[1] if x[2]<=14 else -999)
print(f"  BEST strategy (max return with DD <= 14%): {best_by_rd[0]}")
print(f"    Return: {best_by_rd[1]:+.2f}%  DD: {best_by_rd[2]:.2f}%  PF: {best_by_rd[3]:.2f}  Win: {best_by_rd[4]}/{len(all_data)}")

# ── Generate Dashboard Data ──
dashboard = {
    "strategies": {},
    "pairs": list(all_data.keys()),
}
for sname, r, d, pf, w, rd, sh in strat_scores:
    dashboard["strategies"][sname] = {
        "oos_ret": round(r,2), "oos_dd": round(d,2),
        "pf": round(pf,2), "win_count": w, "total_pairs": len(all_data),
        "rd_ratio": round(rd,2), "sharpe": round(sh,2),
    }

# Per-pair detail for best strategy
best_name = best_by_rd[0]
dashboard["best_strategy"] = best_name
dashboard["pair_detail"] = {}
for pair in sorted(all_data.keys()):
    d = all_data[pair].get(best_name, {})
    m = d.get("OOS", {})
    dashboard["pair_detail"][pair] = {
        "ret": round(m.get("total_return_pct",0),2),
        "dd": round(m.get("max_dd",0),2),
        "pf": round(m.get("profit_factor",0),2),
        "wr": round(m.get("win_rate",0),1),
        "trades": m.get("total",0),
    }

with open("dashboard_data.json","w") as fp:
    json.dump(dashboard, fp, indent=2)

print(f"\n  Dashboard data saved to dashboard_data.json")
print(f"  Best strategy: {best_name}")
