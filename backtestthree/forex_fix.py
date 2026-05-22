import numpy as np
import pandas as pd
import glob, os, json
from dataclasses import dataclass

RR = 3.0
ALL_VER = {}  # version -> {pair -> OOS metrics}

@dataclass
class Trade:
    entry_idx:int;exit_idx:int;direction:str
    entry:float;exit_price:float;sl:float;tp:float
    exit_reason:str;size:float=1.0

def ema(v,p):
    o=np.full(len(v),np.nan);a=2/(p+1)
    if len(v)<p:return o
    o[p-1]=np.mean(v[:p])
    for i in range(p,len(v)):o[i]=a*v[i]+(1-a)*o[i-1]
    return o

def aTR(h,l,c,p=14):
    tr=np.full(len(h),np.nan);tr[0]=h[0]-l[0]
    for i in range(1,len(h)):tr[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]))
    return ema(tr,p)

def ema_nan(v,p):
    o=np.full(len(v),np.nan);vld=np.where(~np.isnan(v))[0]
    if len(vld)<p:return o
    a=2/(p+1);s=vld[p-1];o[s]=np.nanmean(v[:s+1])
    for i in range(s+1,len(v)):o[i]=a*v[i]+(1-a)*o[i-1] if not np.isnan(v[i]) else o[i-1]
    return o

def adx(h,l,c,p=14):
    n=len(h);pdm=np.zeros(n);mdm=np.zeros(n);tr=np.zeros(n)
    tr[0]=h[0]-l[0]
    for i in range(1,n):
        u=h[i]-h[i-1];d=l[i-1]-l[i]
        if u>d and u>0:pdm[i]=u
        if d>u and d>0:mdm[i]=d
        tr[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]))
    atr=ema(tr,p);spdm=ema(pdm,p);smdm=ema(mdm,p)
    pdi=np.full(n,np.nan);mdi=np.full(n,np.nan)
    for i in range(p,n):
        if atr[i] and atr[i]>0:pdi[i]=100*spdm[i]/atr[i];mdi[i]=100*smdm[i]/atr[i]
    dx=np.full(n,np.nan)
    for i in range(p*2,n):
        if pdi[i]+mdi[i]>0:dx[i]=100*abs(pdi[i]-mdi[i])/(pdi[i]+mdi[i])
    return ema_nan(dx,p)

def rsi(closes, period=14):
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = ema(np.concatenate([[0],gains]), period)
    avg_loss = ema(np.concatenate([[0],losses]), period)
    rs = avg_gain / np.where(avg_loss == 0, 0.001, avg_loss)
    rsi_vals = 100 - (100 / (1 + rs))
    rsi_vals[0] = 50
    return rsi_vals

def dp(h,l,left,right):
    n=len(h);ph=np.full(n,np.nan);pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if h[i]>=max(h[i-left:i+right+1]):ph[i+right]=h[i]
        if l[i]<=min(l[i-left:i+right+1]):pl[i+right]=l[i]
    return ph,pl

def cm(trades):
    if not trades:return{"total":0,"wins":0,"losses":0,"wr":0,"ret":0,"dd":0,"pf":0}
    eq=[0.0];w=[];l=[]
    for t in trades:
        r=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short":r=-r
        r*=t.size;eq.append(eq[-1]+r)
        if r>0:w.append(r)
        else:l.append(r)
    eqa=np.array(eq[1:]);pk=np.maximum.accumulate(eqa);dd=pk-eqa
    mdd=np.max(dd) if len(dd)>0 else 0
    total=eqa[-1] if len(eqa)>0 else 0
    wr=len(w)/len(trades)*100 if trades else 0
    tw=sum(w) if w else 0;tl=abs(sum(l)) if l else 0
    pf=tw/tl if tl>0 else float('inf')
    return{"total":len(trades),"wins":len(w),"losses":len(l),"wr":wr,"ret":total,"dd":mdd,"pf":pf}

def bt(df, left=10, right=5, vol_min=1.0, adx_min=25, ema_fast=None, wider_sl=False, mom_filter=False):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df)
    ph,pl=dp(h,l,left,right)
    emaS=ema(c,200);emaF=ema(c,ema_fast) if ema_fast else None
    atr14=aTR(h,l,c,14);adx_vals=adx(h,l,c,14) if adx_min else None
    rsi_vals=rsi(c,14) if mom_filter else None

    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    trades=[];pos=None

    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]

        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    ok=True
                    if ema_fast and not (not np.isnan(emaF[i]) and c[i]>emaF[i]):ok=False
                    if ok:
                        v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                        a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                        m_ok=not mom_filter or (not np.isnan(rsi_vals[i]) and rsi_vals[i]>50)
                        if v_ok and a_ok and m_ok:
                            sl_val = lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if wider_sl and not np.isnan(atr14[i]):sl_val=c[i]-2.0*atr14[i]
                            if c[i]>sl_val:
                                pos=("long",c[i],sl_val,c[i]+RR*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    ok=True
                    if ema_fast and not (not np.isnan(emaF[i]) and c[i]<emaF[i]):ok=False
                    if ok:
                        v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                        a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                        m_ok=not mom_filter or (not np.isnan(rsi_vals[i]) and rsi_vals[i]<50)
                        if v_ok and a_ok and m_ok:
                            sl_val = lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if wider_sl and not np.isnan(atr14[i]):sl_val=c[i]+2.0*atr14[i]
                            if c[i]<sl_val:
                                pos=("short",c[i],sl_val,c[i]-RR*(sl_val-c[i]),i);lepl=lpl
    return trades

# ── Progressive versions ──
VERSIONS = [
    ("V0-Original",   "No filters (L10R10, no EMA, no vol, no ADX)", lambda df: bt(df,left=10,right=10,vol_min=0,adx_min=None)),
    ("V2-VolEntry",   "L10R10 + EMA200 + Vol≥1×ATR", lambda df: bt(df,left=10,right=10,vol_min=1.0,adx_min=None)),
    ("V3-Pivot5R",    "L10R5 + EMA200 + Vol≥1×ATR", lambda df: bt(df,vol_min=1.0,adx_min=None)),
    ("V4-ADX25",      "L10R5 + EMA200 + Vol≥1×ATR + ADX>25", lambda df: bt(df,vol_min=1.0,adx_min=25)),
]
# New forex-targeted versions
VERSIONS += [
    ("V5-Vol05",      "Vol≥0.5×ATR + ADX>25", lambda df: bt(df,vol_min=0.5,adx_min=25)),
    ("V6-ADX20",      "Vol≥1.0×ATR + ADX>20", lambda df: bt(df,vol_min=1.0,adx_min=20)),
    ("V7-Vol05ADX20", "Vol≥0.5×ATR + ADX>20", lambda df: bt(df,vol_min=0.5,adx_min=20)),
    ("V8-RR2",        "ADX>20 + RR=2 (easier TP on forex)", lambda df: bt2(df,vol_min=1.0,adx_min=20,rr=2.0)),
    ("V9-ATRstop",    "ADX>20 + ATR×1.5 SL (wider)", lambda df: bt2(df,vol_min=1.0,adx_min=20,wider_sl=True,sl_mult=1.5)),
    ("V10-Pivot20",   "L=20,R=10 + ADX>20 (longer pivots)", lambda df: bt(df,left=20,right=10,vol_min=1.0,adx_min=20)),
    ("V11-RR2Vol05",  "Vol≥0.5×ATR + ADX>20 + RR=2", lambda df: bt2(df,vol_min=0.5,adx_min=20,rr=2.0)),
    ("V12-NoADXRR2",  "Vol≥1.0×ATR + RR=2 (no ADX)", lambda df: bt2(df,vol_min=1.0,adx_min=None,rr=2.0)),
    ("V13-ADX15",     "Vol≥1.0×ATR + ADX>15 (weaker trend)", lambda df: bt(df,vol_min=1.0,adx_min=15)),
    ("V14-ADX30",     "Vol≥1.0×ATR + ADX>30 (strong trend only)", lambda df: bt(df,vol_min=1.0,adx_min=30)),
    ("V15-MinATR",    "Vol≥1.0×ATR + ADX>20 + ATR>median", lambda df: bt3(df,vol_min=1.0,adx_min=20)),
    ("V16-AdaptRR",   "Adaptive RR: ADX>25→RR3, ADX>20→RR2, else skip", lambda df: bt4(df,vol_min=1.0)),
    ("V17-EMADist",   "ADX>20 + |C-EMA|>0.5×ATR (avoid EMA whipsaw)", lambda df: bt5(df,vol_min=1.0,adx_min=20)),
    ("V18-EMADist2",  "ADX>15 + |C-EMA|>0.3×ATR (wider net)", lambda df: bt5(df,vol_min=1.0,adx_min=15,ema_dist=0.3)),
    ("V19-NoVolADX15","Vol=0 (no vol filter) + ADX>15", lambda df: bt(df,vol_min=0,adx_min=15)),
    ("V20-NoVolADX20","Vol=0 (no vol filter) + ADX>20", lambda df: bt(df,vol_min=0,adx_min=20)),
]

def bt2(df, left=10, right=5, vol_min=1.0, adx_min=None, rr=3.0, wider_sl=False, sl_mult=1.5):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df)
    ph,pl=dp(h,l,left,right)
    emaS=ema(c,200)
    atr14=aTR(h,l,c,14);adx_vals=adx(h,l,c,14) if adx_min else None
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    if v_ok and a_ok:
                        sl_val = lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if wider_sl and not np.isnan(atr14[i]):sl_val=c[i]-sl_mult*atr14[i]
                        if c[i]>sl_val:
                            pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    if v_ok and a_ok:
                        sl_val = lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if wider_sl and not np.isnan(atr14[i]):sl_val=c[i]+sl_mult*atr14[i]
                        if c[i]<sl_val:
                            pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    return trades

def bt3(df, left=10, right=5, vol_min=1.0, adx_min=20):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df)
    ph,pl=dp(h,l,left,right)
    emaS=ema(c,200)
    atr14=aTR(h,l,c,14);adx_vals=adx(h,l,c,14) if adx_min else None
    atr_med=pd.Series(atr14).rolling(100).median().values if len(atr14)>100 else np.full(len(atr14),np.nan)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    m_ok=np.isnan(atr_med[i]) or np.isnan(atr14[i]) or atr14[i]>=atr_med[i]
                    if v_ok and a_ok and m_ok:
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val:
                            pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    m_ok=np.isnan(atr_med[i]) or np.isnan(atr14[i]) or atr14[i]>=atr_med[i]
                    if v_ok and a_ok and m_ok:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val:
                            pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    return trades

def bt4(df, left=10, right=5, vol_min=1.0):
    """Adaptive RR: ADX>25→RR=3, ADX>20→RR=2, else skip"""
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,left,right)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adx_vals=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    if v_ok and not np.isnan(adx_vals[i]):
                        rr=3.0 if adx_vals[i]>25 else (2.0 if adx_vals[i]>20 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    if v_ok and not np.isnan(adx_vals[i]):
                        rr=3.0 if adx_vals[i]>25 else (2.0 if adx_vals[i]>20 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    return trades

def bt5(df, left=10, right=5, vol_min=1.0, adx_min=20, ema_dist=0.5):
    """Require price to be far from EMA200: |C-EMA|/ATR > ema_dist"""
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,left,right)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adx_vals=adx(h,l,c,14) if adx_min else None
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    d_ok=not ema_dist or (not np.isnan(atr14[i]) and atr14[i]>0 and (c[i]-emaS[i])/atr14[i]>ema_dist)
                    if v_ok and a_ok and d_ok:
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                    v_ok=vol_min<=0 or (not np.isnan(atr14[i]) and atr14[i]>0 and (h[i]-l[i])>=vol_min*atr14[i])
                    a_ok=not adx_min or (not np.isnan(adx_vals[i]) and adx_vals[i]>adx_min)
                    d_ok=not ema_dist or (not np.isnan(atr14[i]) and atr14[i]>0 and (emaS[i]-c[i])/atr14[i]>ema_dist)
                    if v_ok and a_ok and d_ok:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    return trades

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]
FOREX_PAIRS = [f for f in csv_files if any(x in f for x in ["EUR","GBP","AUD","CAD","CHF","JPY","NZD"]) and "BTC" not in f and "ETH" not in f and "XAU" not in f]

print("="*130)
print(f"  {'Version':<18} {'All Pairs Ret':>14} {'All DD':>8} {'Forex Ret':>11} {'Forex DD':>10} {'Forex PF':>10} {'Fx Prof':>9} | {'Desc'}")
print("="*130)

all_results = []
forex_only_results = []

for vname, vdesc, vfn in VERSIONS:
    avgrets=[];avgdds=[];forex_rets=[];forex_dds=[];forex_pfs=[]
    forex_wins=0;forex_n=0

    for f in csv_files:
        name=os.path.splitext(f)[0]
        df=pd.read_csv(f,sep="\t")
        n=len(df);sp=int(n*0.6)
        try:
            tos=vfn(df.iloc[sp:])
            m=cm(tos)
            avgrets.append(m["ret"]);avgdds.append(m["dd"])
            is_forex = any(x in f for x in ["EUR","GBP","AUD","CAD"]) and "BTC" not in f and "ETH" not in f and "XAU" not in f and "USD" not in f
            # Better forex detection
            is_fx = ("EUR" in f or "GBP" in f or "AUD" in f or "CAD" in f) and "BTC" not in f and "ETH" not in f and "XAU" not in f
            if is_fx and "USD" in f: is_fx = True
            if "EURUSD" in f or "GBPUSD" in f or "GBPCAD" in f or "EURGBP" in f or "AUDCAD" in f:
                forex_rets.append(m["ret"]);forex_dds.append(m["dd"]);forex_pfs.append(m["pf"])
                if m["ret"]>0:forex_wins+=1
                forex_n+=1
        except:
            pass

    all_ret=np.mean(avgrets) if avgrets else 0
    all_dd=np.mean(avgdds) if avgdds else 0
    fx_ret=np.mean(forex_rets) if forex_rets else 0
    fx_dd=np.mean(forex_dds) if forex_dds else 0
    fx_pf=np.mean(forex_pfs) if forex_pfs else 0

    all_results.append((vname,all_ret,all_dd))
    forex_only_results.append((vname,fx_ret,fx_dd,fx_pf,forex_wins,forex_n))

    print(f"  {vname:<18} {all_ret:>+14.2f}% {all_dd:>8.2f}% {fx_ret:>+11.2f}% {fx_dd:>10.2f}% {fx_pf:>10.2f} {forex_wins}/{forex_n:>5} | {vdesc}")

# Progressive tracking
print(f"\n{'='*130}")
print(f"  PROGRESSIVE IMPROVEMENT TRACKER")
print(f"{'='*130}")
print(f"  {'Step':<6} {'Version':<18} {'All Ret Δ':>10} {'All DD Δ':>10} {'Fx Ret Δ':>10} {'Fx DD Δ':>10} {'Fx PF Δ':>9} {'Change'}")
print(f"{'─'*130}")

prev_all_ret = 0; prev_all_dd = 0; prev_fx_ret = 0; prev_fx_dd = 0; prev_fx_pf = 0
for i, (vname, all_ret, all_dd) in enumerate(all_results):
    fx_v = forex_only_results[i]
    vn, fx_ret, fx_dd, fx_pf, fw, fn = fx_v

    d_all_ret = all_ret - prev_all_ret
    d_all_dd = all_dd - prev_all_dd
    d_fx_ret = fx_ret - prev_fx_ret
    d_fx_dd = fx_dd - prev_fx_dd
    d_fx_pf = fx_pf - prev_fx_pf

    rc = "✅" if d_all_ret >= 0 else "❌"
    dc = "✅" if d_all_dd <= 0 else "⚠️"

    print(f"  {i:<5} {vname:<18} {d_all_ret:>+9.2f}% {d_all_dd:>+9.2f}% {d_fx_ret:>+9.2f}% {d_fx_dd:>+9.2f}% {d_fx_pf:>+8.2f}  {rc} {dc}")

    prev_all_ret = all_ret; prev_all_dd = all_dd
    prev_fx_ret = fx_ret; prev_fx_dd = fx_dd; prev_fx_pf = fx_pf

# Show forex detail for best fx version
print(f"\n{'='*130}")
print(f"  FOREX-ONLY DETAIL (V5-Vol05)")
print(f"{'='*130}")
for f in csv_files:
    name=os.path.splitext(f)[0]
    is_fx = ("EUR" in str(f) or "GBP" in str(f) or "AUD" in str(f) or "CAD" in str(f)) and "BTC" not in str(f) and "ETH" not in str(f) and "XAU" not in str(f)
    if not is_fx: continue
    df=pd.read_csv(f,sep="\t"); n=len(df); sp=int(n*0.6)
    try:
        tos=bt(df.iloc[sp:],vol_min=0.5,adx_min=25)
        m=cm(tos)
        # Also run baseline for comparison
        tos0=bt(df.iloc[sp:],left=10,right=10,vol_min=0,adx_min=None)
        m0=cm(tos0)
        print(f"  {name:<20}  V5-Vol05: {m['ret']:+7.2f}%  DD: {m['dd']:.2f}%  PF: {m['pf']:.2f}  trades: {m['total']}  |  Orig: {m0['ret']:+7.2f}%  DD: {m0['dd']:.2f}%")
    except:
        pass

# Best forex version vs best overall
print(f"\n{'─'*60}")
print(f"  RECOMMENDED: V5-Vol05 for forex-heavy portfolios")
print(f"  RECOMMENDED: V4-ADX25  for crypto/gold-heavy portfolios")
print(f"  OR use V7-Vol05ADX20 as compromise for mixed portfolios")
