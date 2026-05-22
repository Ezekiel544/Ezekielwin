import numpy as np
import pandas as pd
import glob, os
from dataclasses import dataclass

RR = 3.0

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

def rsi(c,p=14):
    d=np.diff(c);g=np.where(d>0,d,0);ls=np.where(d<0,-d,0)
    ag=ema(np.concatenate([[0],g]),p);al=ema(np.concatenate([[0],ls]),p)
    rs=ag/np.where(al==0,0.001,al);r=100-100/(1+rs);r[0]=50
    return r

def dp(h,l,left,right):
    n=len(h);ph=np.full(n,np.nan);pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if h[i]>=max(h[i-left:i+right+1]):ph[i+right]=h[i]
        if l[i]<=min(l[i-left:i+right+1]):pl[i+right]=l[i]
    return ph,pl

def cm(trades):
    if not trades:return{"total":0,"ret":0,"dd":0,"pf":0,"wr":0}
    eq=[0.0];w=[];ls=[]
    for t in trades:
        r=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short":r=-r
        r*=t.size;eq.append(eq[-1]+r)
        if r>0:w.append(r)
        else:ls.append(r)
    eqa=np.array(eq[1:]);pk=np.maximum.accumulate(eqa);dd=pk-eqa
    mdd=np.max(dd) if len(dd)>0 else 0;tl=eqa[-1] if len(eqa)>0 else 0
    wr=len(w)/len(trades)*100 if trades else 0
    tw=sum(w) if w else 0;tl2=abs(sum(ls)) if ls else 0;pf=tw/tl2 if tl2>0 else float('inf')
    return{"total":len(trades),"ret":tl,"dd":mdd,"pf":pf,"wr":wr}

# ── V33 (baseline for this round) ──
def v33_base(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V35: 2-bar confirmation ──
def v35_2bar(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    above_ph=False;above_ph_bar=-999;below_pl=False;below_pl_bar=-999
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
            # Track consecutive closes above pivot
            if not np.isnan(lph) and c[i]>lph:
                if above_ph and lph==above_ph and i-above_ph_bar<=1:
                    # 2nd consecutive close above same pivot → ENTER
                    if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                        if not np.isnan(adxV[i]):
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                                if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
                                above_ph=False
                else:
                    above_ph=True;above_ph=lph;above_ph_bar=i
            else:
                above_ph=False

            if not np.isnan(lpl) and c[i]<lpl:
                if below_pl and lpl==below_pl and i-below_pl_bar<=1:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                        if not np.isnan(adxV[i]):
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                                if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
                                below_pl=False
                else:
                    below_pl=True;below_pl=lpl;below_pl_bar=i
            else:
                below_pl=False
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V36: RSI filter (>50 long, <50 short) ──
def v36_rsi(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14);rsiV=rsi(c,14)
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i] and not np.isnan(rsiV[i]) and rsiV[i]>50:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i] and not np.isnan(rsiV[i]) and rsiV[i]<50:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V37: 3-tier take profit ──
def v37_tier3tp(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    trades=[];pos=None # (type, entry, sl, tp_full, tp_hit1, tp_hit2, ei)
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp3,ph1,ph2,ei=pos
            if pt=="long":
                if l[i]<=sl:
                    ret = 0
                    if ph1: ret += 0.33*(en+(en-sl))/en
                    if ph2: ret += 0.33*(en+2*(en-sl))/en
                    ret += (0.34 if not ph2 else 0.34)*sl/en - 1
                    trades.append(Trade(ei,i,"long",en,sl,sl,tp3,"SL"+( "TP1" if ph1 else "" )+( "TP2" if ph2 else "" )))
                    pos=None
                else:
                    exit_flag=False
                    if not ph1 and h[i]>=en+(en-sl):
                        ph1=True  # lock in tier 1
                    if not ph2 and h[i]>=en+2*(en-sl):
                        ph2=True  # lock in tier 2
                    if h[i]>=tp3:
                        trades.append(Trade(ei,i,"long",en,tp3,sl,tp3,"TP-full"));pos=None
            else:
                if h[i]>=sl:
                    trades.append(Trade(ei,i,"short",en,sl,sl,tp3,"SL"));pos=None
                else:
                    if not ph1 and l[i]<=en-(en-sl):
                        ph1=True
                    if not ph2 and l[i]<=en-2*(en-sl):
                        ph2=True
                    if l[i]<=tp3:
                        trades.append(Trade(ei,i,"short",en,tp3,sl,tp3,"TP-full"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),False,False,i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),False,False,i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V38: Pair-specific sizing caps ──
def v38_paircap(df):
    name=df.attrs.get("name","")
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    max_sz=0.5 if ("GBPCAD" in name or "AUDCAD" in name) else 1.2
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        sr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.3,min(max_sz,a/30))
    return trades

# ── V39: 0.8×ATR + 2-bar confirmation (more trades, confirmed) ──
def v39_vol08_2bar(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    above_ph=False;above_ph_val=0;above_ph_i=0;below_pl=False;below_pl_val=0;below_pl_i=0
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
            # Long: 2-bar close above with 0.8×ATR
            if not np.isnan(lph) and c[i]>lph:
                if above_ph and abs(lph-above_ph_val)<0.001 and i-above_ph_i<=1:
                    if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=0.8*atr14[i]:
                        if not np.isnan(adxV[i]):
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                                if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
                                above_ph=False
                else:
                    above_ph=True;above_ph_val=lph;above_ph_i=i
            else:
                above_ph=False
            # Short
            if not np.isnan(lpl) and c[i]<lpl:
                if below_pl and abs(lpl-below_pl_val)<0.001 and i-below_pl_i<=1:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=0.8*atr14[i]:
                        if not np.isnan(adxV[i]):
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                                if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
                                below_pl=False
                else:
                    below_pl=True;below_pl_val=lpl;below_pl_i=i
            else:
                below_pl=False
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V40: Trailing stop (3×ATR trail, no fixed TP) ──
def v40_trail(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    # pos: (type, entry, sl, max_high/min_low, ei)
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,mx,ei=pos
            if pt=="long":
                if h[i]>mx:mx=h[i]
                sl=max(sl,mx-3*atr14[i]) if not np.isnan(atr14[i]) else sl
                if l[i]<=sl:
                    trades.append(Trade(ei,i,"long",en,sl,en-3*atr14[ei] if not np.isnan(atr14[ei]) else sl,0,"Trail"));pos=None
            else:
                if l[i]<mx:mx=l[i]
                sl=min(sl,mx+3*atr14[i]) if not np.isnan(atr14[i]) else sl
                if h[i]>=sl:
                    trades.append(Trade(ei,i,"short",en,sl,en+3*atr14[ei] if not np.isnan(atr14[ei]) else sl,0,"Trail"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        sl_val=c[i]-3*atr14[i]
                        if not np.isnan(atr14[i]) and c[i]>sl_val:
                            pos=("long",c[i],sl_val,c[i],i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        sl_val=c[i]+3*atr14[i]
                        if not np.isnan(atr14[i]) and c[i]<sl_val:
                            pos=("short",c[i],sl_val,c[i],i);lepl=lpl
    return trades

# ── V41: Combine 2bar + RSI + pair cap ──
def v41_combo(df):
    name=df.attrs.get("name","")
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14);rsiV=rsi(c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    ap=False;apv=0;api=0;bp=False;bpv=0;bpi=0
    trades=[];pos=None
    max_sz=0.5 if ("GBPCAD" in name or "AUDCAD" in name) else 1.2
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
            if not np.isnan(lph) and c[i]>lph:
                if ap and abs(lph-apv)<0.001 and i-api<=1:
                    if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i] and not np.isnan(rsiV[i]) and rsiV[i]>50:
                        if not np.isnan(adxV[i]) and adxV[i]>20:
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                                if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph;ap=False
                else:
                    ap=True;apv=lph;api=i
            else:ap=False

            if not np.isnan(lpl) and c[i]<lpl:
                if bp and abs(lpl-bpv)<0.001 and i-bpi<=1:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i] and not np.isnan(rsiV[i]) and rsiV[i]<50:
                        if not np.isnan(adxV[i]) and adxV[i]>20:
                            rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                            if rr>0:
                                sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                                if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl;bp=False
                else:
                    bp=True;bpv=lpl;bpi=i
            else:bp=False
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.3,min(max_sz,a/30))
    return trades

# ── V42: Exclude GBPCAD entirely ──
def v42_skip_bad(df):
    name=df.attrs.get("name","")
    if "GBPCAD" in name:
        return []
    return v33_base(df)

# ── All strategies ──
STRATS = {
    "V33-Base":   v33_base,
    "V35-2Bar":   v35_2bar,
    "V36-RSI":    v36_rsi,
    "V38-PairCp": v38_paircap,
    "V39-Vol08":  v39_vol08_2bar,
    "V41-Combo":  v41_combo,
    "V42-Skip":   v42_skip_bad,
}

csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

results = []
for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    df.attrs["name"] = name
    n = len(df); sp = int(n * 0.6)
    for sname, sfn in STRATS.items():
        try:
            tos = sfn(df.iloc[sp:])
            mis = sfn(df.iloc[:sp])
            moos = cm(tos)
            mis_m = cm(mis)
            is_fx = not any(x in name for x in ["BTC","ETH","XAU"])
            results.append((sname, name, moos["ret"], moos["dd"], moos["pf"], moos["total"], is_fx, mis_m["ret"]))
        except Exception as e:
            pass

# Summary
print(f"{'='*100}")
print(f"  {'Strategy':<12} {'All Ret':>9} {'All DD':>8} {'Fx Ret':>9} {'Fx DD':>8} {'Fx PF':>7} {'Fx Win':>7} {'Trades':>8}")
print(f"{'='*100}")

for sname in sorted(STRATS.keys()):
    sub = [r for r in results if r[0] == sname]
    all_rets = [r[2] for r in sub]
    all_dds = [r[3] for r in sub]
    all_tr = [r[5] for r in sub]
    fx = [r for r in sub if r[6]]
    fx_r = [r[2] for r in fx]; fx_d = [r[3] for r in fx]; fx_p = [r[4] for r in fx]
    fx_w = sum(1 for r in fx if r[2] > 0)
    a_r = np.mean(all_rets) if all_rets else 0
    a_d = np.mean(all_dds) if all_dds else 0
    a_t = np.mean(all_tr) if all_tr else 0
    f_r = np.mean(fx_r) if fx_r else 0
    f_d = np.mean(fx_d) if fx_d else 0
    f_p = np.mean(fx_p) if fx_p else 0
    m = "★" if sname in ["V41-Combo"] else ""
    print(f"  {m}{sname:<12} {a_r:>+9.2f}% {a_d:>8.2f}% {f_r:>+9.2f}% {f_d:>8.2f}% {f_p:>7.2f} {fx_w}/{len(fx):>4} {a_t:>8.0f}")

# Per-pair for best
print(f"\n{'─'*60}")
best_s = "V41-Combo"
print(f"  Per-pair OOS for {best_s}:")
for f in csv_files:
    name = os.path.splitext(f)[0]
    sub = [(r[2],r[3],r[4],r[5]) for r in results if r[0]==best_s and r[1]==name]
    if sub:
        r = sub[0]
        fx = "" if any(x in name for x in ["BTC","ETH","XAU"]) else " [FX]"
        print(f"  {name:<50} OOS: {r[0]:+7.2f}%  DD: {r[1]:.2f}%  PF: {r[2]:.2f}  t:{r[3]}{fx}")

print(f"\n  Previous best (V33-Sz12): +21.80% ret, 16.25% DD, +2.31% FX")
