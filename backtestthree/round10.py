import numpy as np, pandas as pd, glob, os
from dataclasses import dataclass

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
    return ema_nan(dx,p),pdi,mdi

def dp(h,l,left,right):
    n=len(h);ph=np.full(n,np.nan);pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if h[i]>=max(h[i-left:i+right+1]):ph[i+right]=h[i]
        if l[i]<=min(l[i-left:i+right+1]):pl[i+right]=l[i]
    return ph,pl

def ci(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    ph,pl=dp(h,l,10,5);e200=ema(c,200);a14=aTR(h,l,c,14);av,pdi,mdi=adx(h,l,c,14)
    return h,l,c,ph,pl,e200,a14,av,pdi,mdi

def cm(trades):
    if not trades:return{"total":0,"ret":0,"dd":0,"wr":0}
    eq=[0.0];w=[]
    for t in trades:
        r=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short":r=-r;r*=t.size;eq.append(eq[-1]+r)
        if r>0:w.append(r)
    eqa=np.array(eq[1:]);pk=np.maximum.accumulate(eqa);dd=pk-eqa
    mdd=np.max(dd) if len(dd)>0 else 0;tl=eqa[-1] if len(eqa)>0 else 0
    wr=len(w)/len(trades)*100 if trades else 0
    return{"total":len(trades),"ret":tl,"dd":mdd,"wr":wr}

def fx(name): return not any(x in name for x in["BTC","ETH","XAU"])
def cr(name): return "BTC" in name or "ETH" in name

def skip(name): return "AUDCAD" in name or "GBPCAD" in name

# ── V120: Conviction tiers + ADX-adaptive exit ──
# Tier1 (ADX22-25): 0.5x, fixed 1:2. Tier2 (ADX25-30): 1x, fixed 1:3.
# Tier3 (ADX30-35): 1.5x, trail after 1:1. Tier4 (ADX35+): 2.5x, trail after 1:1.
def v120_conviction(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,mx,ei,tier,phase=pos
            if pt=="long":
                if tier>=3 and phase>=1:
                    if h[i]>mx: mx=h[i]
                    sl2=mx-2*a14[i] if not np.isnan(a14[i]) else sl
                    if sl2>sl: sl=sl2
                    if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
                else:
                    if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                    elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
                    elif tier>=3 and phase==0 and h[i]>=en+(en-sl):
                        trades.append(Trade(ei,i,"long",en,en+(en-sl),sl,en+(en-sl),"TP50"));phase=1;mx=en+(en-sl);sl=en
            else:
                if tier>=3 and phase>=1:
                    if l[i]<mx: mx=l[i]
                    sl2=mx+2*a14[i] if not np.isnan(a14[i]) else sl
                    if sl2<sl: sl=sl2
                    if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
                else:
                    if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                    elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
                    elif tier>=3 and phase==0 and l[i]<=en-(en-sl):
                        trades.append(Trade(ei,i,"short",en,en-(en-sl),en-(en-sl),sl,"TP50"));phase=1;mx=en-(en-sl);sl=en
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val:
                            a=av[i]
                            if a>=35: tier=4;rr=4.0
                            elif a>=30: tier=3;rr=3.0
                            elif a>=25: tier=2;rr=3.0
                            else: tier=1;rr=2.0
                            tp=c[i]+rr*(c[i]-sl_val)
                            pos=("long",c[i],sl_val,tp,c[i],i,tier,0);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val:
                            a=av[i]
                            if a>=35: tier=4;rr=4.0
                            elif a>=30: tier=3;rr=3.0
                            elif a>=25: tier=2;rr=3.0
                            else: tier=1;rr=2.0
                            tp=c[i]-rr*(sl_val-c[i])
                            pos=("short",c[i],sl_val,tp,c[i],i,tier,0);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else:
            if a>=35: t.size=2.5
            elif a>=30: t.size=1.5
            elif a>=25: t.size=1.0
            else: t.size=0.5
    return trades

# ── V121: EMA50 for crypto instead of EMA200 ──
def v121_ema50_crypto(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,_,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    e50=ema(c,50);e200=ema(c,200)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            ema_use = e50 if cr(name) else e200
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(ema_use[i]) and c[i]>ema_use[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(ema_use[i]) and c[i]<ema_use[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V122: ATR stop (wider than pivot) + trail ──
def v122_atr_stop_trail(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,mx,ei,phase=pos
            if pt=="long":
                if h[i]>mx: mx=h[i]
                if phase==0:
                    if h[i]>=en+2*(en-sl):
                        trades.append(Trade(ei,i,"long",en,en+2*(en-sl),en,0,"TP-trail"));phase=1;sl=en;mx=en+2*(en-sl)
                    elif l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,0,"SL"));pos=None
                else:
                    ts=mx-2*a14[i] if not np.isnan(a14[i]) else sl
                    if ts>sl: sl=ts
                    if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
            else:
                if l[i]<mx: mx=l[i]
                if phase==0:
                    if l[i]<=en-2*(sl-en):
                        trades.append(Trade(ei,i,"short",en,en-2*(sl-en),en,0,"TP-trail"));phase=1;sl=en;mx=en-2*(sl-en)
                    elif h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,0,"SL"));pos=None
                else:
                    ts=mx+2*a14[i] if not np.isnan(a14[i]) else sl
                    if ts<sl: sl=ts
                    if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=min(c[i]-2*a14[i], lpl) if not np.isnan(lpl) and lpl<c[i] else c[i]-2*a14[i]
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i],i,0);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=max(c[i]+2*a14[i], lph) if not np.isnan(lph) and lph>c[i] else c[i]+2*a14[i]
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i],i,0);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else:
            if a>=35: t.size=2.0
            elif a>=28: t.size=1.5
            else: t.size=1.0
    return trades

# ── V123: Higher sizing cap (3x on ADX 35+) with EMA200 ──
def v123_massive_sizing(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else:
            if a>=40: t.size=3.0
            elif a>=35: t.size=2.5
            elif a>=30: t.size=1.5
            elif a>=25: t.size=1.0
            else: t.size=0.5
    return trades

# ── V124: 1.5x ATR + EMA50 on all pairs ──
def v124_ema50_all(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,_,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    e50=ema(c,50)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e50[i]) and c[i]>e50[i] and (h[i]-l[i])>=1.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e50[i]) and c[i]<e50[i] and (h[i]-l[i])>=1.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V125: Less restrictive - ADX>20, 0.5xATR, more trades ──
def v125_looser(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=0.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>20:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 1.5)
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=0.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>20:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 1.5)
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V126: ADX 25 threshold only (no 22), higher quality ──
def v126_adx25_only(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_=ci(df)
    if skip(name): return []
    is_fx=fx(name)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        rr=3.0 if av[i]>30 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        rr=3.0 if av[i]>30 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx: t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

STRATS = {
    "V120-Cnv": v120_conviction,
    "V121-E50": v121_ema50_crypto,
    "V122-ATRS": v122_atr_stop_trail,
    "V123-Msz": v123_massive_sizing,
    "V124-E50A": v124_ema50_all,
    "V125-Lse": v125_looser,
    "V126-A25": v126_adx25_only,
}

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

results=[]
for f in csv_files:
    name=os.path.splitext(f)[0]
    df=pd.read_csv(f,sep="\t");df.attrs["name"]=name
    n=len(df);sp=int(n*0.6)
    for sname,sfn in STRATS.items():
        try:
            tos=sfn(df.iloc[sp:]);mis=sfn(df.iloc[:sp])
            moos=cm(tos);mis_m=cm(mis)
            is_fx=fx(name)
            results.append((sname,name,moos["ret"],moos["dd"],moos["wr"],moos["total"],is_fx,mis_m["ret"]))
        except Exception as e:
            pass

print(f"{'='*120}")
print(f"  {'Strategy':<10} {'All Ret':>9} {'All DD':>8} {'Fx Ret':>9} {'WR':>6} {'Trades':>7} {'IS Ret':>8}")
print(f"{'='*120}")

for sname in sorted(STRATS.keys(),key=lambda s:-np.mean([r[2] for r in results if r[0]==s]) if [r[2] for r in results if r[0]==s] else 0):
    sub=[r for r in results if r[0]==sname]
    all_rets=[r[2] for r in sub];all_dds=[r[3] for r in sub];all_wr=[r[4] for r in sub];all_tr=[r[5] for r in sub]
    fx_r=[r[2] for r in sub if r[6]]
    a_r=np.mean(all_rets) if all_rets else 0;a_d=np.mean(all_dds) if all_dds else 0
    a_w=np.mean(all_wr) if all_wr else 0;a_t=np.mean(all_tr) if all_tr else 0
    f_r=np.mean(fx_r) if fx_r else 0;is_r=np.mean([r[7] for r in sub]) if sub else 0
    print(f"  {sname:<10} {a_r:>+9.2f}% {a_d:>8.2f}% {f_r:>+9.2f}% {a_w:>5.1f}% {a_t:>7.0f} {is_r:>+8.2f}%")
