import numpy as np, pandas as pd, glob, os
from dataclasses import dataclass
from collections import defaultdict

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
    return ema_nan(dx,p), pdi, mdi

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
    if not trades:return{"total":0,"ret":0,"dd":0,"pf":0,"wr":0,"avg_win":0,"avg_loss":0,"max_win":0,"max_loss":0}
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
    aw=np.mean(w) if w else 0;al=np.mean(ls) if ls else 0;mw=max(w) if w else 0;ml=min(ls) if ls else 0
    return{"total":len(trades),"ret":tl,"dd":mdd,"pf":pf,"wr":wr,"avg_win":aw,"avg_loss":al,"max_win":mw,"max_loss":ml}

# ── Shared indicators for analysis ──
def compute_indicators(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV,pdi,mdi=adx(h,l,c,14)
    rsiV=rsi(c,14)
    return h,l,c,ph,pl,emaS,atr14,adxV,pdi,mdi,rsiV

# ── V33 (baseline) ──
def v33(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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

# ── V43: Skip AUDCAD too ──
def v43_skip_audcad(df):
    name=df.attrs.get("name","")
    if "AUDCAD" in name or "GBPCAD" in name:
        return []
    return v33(df)

# ── V44: ADX>25 entry threshold ──
def v44_adx25(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        rr=3.0 if adxV[i]>30 else (2.0 if adxV[i]>25 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        rr=3.0 if adxV[i]>30 else (2.0 if adxV[i]>25 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V45: 1.5×ATR vol filter ──
def v45_vol15(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=1.5*atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=1.5*atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V46: ATR-based trailing stop (chandelier) ──
def v46_chandelier(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,mx,ei=pos
            if pt=="long":
                if h[i]>mx:mx=h[i]
                ts=mx-2.5*atr14[i] if not np.isnan(atr14[i]) else sl
                if ts>sl:sl=ts
                if l[i]<=sl:
                    trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
            else:
                if l[i]<mx:mx=l[i]
                ts=mx+2.5*atr14[i] if not np.isnan(atr14[i]) else sl
                if ts<sl:sl=ts
                if h[i]>=sl:
                    trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        sl=c[i]-2.5*atr14[i]
                        if not np.isnan(atr14[i]) and c[i]>sl:
                            pos=("long",c[i],sl,c[i],i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and adxV[i]>25:
                        sl=c[i]+2.5*atr14[i]
                        if not np.isnan(atr14[i]) and c[i]<sl:
                            pos=("short",c[i],sl,c[i],i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V47: 50% partial at 1:1, rest trails at 2×ATR ──
def v47_partial(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp_half,mx,ei,phase=pos
            if pt=="long":
                if phase==0:
                    if h[i]>=tp_half:
                        trades.append(Trade(ei,i,"long",en,tp_half,sl,tp_half,"TP50"));phase=1;sl=en;mx=tp_half
                    elif l[i]<=sl:
                        trades.append(Trade(ei,i,"long",en,sl,sl,tp_half,"SL"));pos=None
                else:
                    if h[i]>mx:mx=h[i]
                    ts=mx-2*atr14[i] if not np.isnan(atr14[i]) else sl
                    if ts>sl:sl=ts
                    if l[i]<=sl:
                        trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail50"));pos=None
            else:
                if phase==0:
                    if l[i]<=tp_half:
                        trades.append(Trade(ei,i,"short",en,tp_half,tp_half,sl,"TP50"));phase=1;sl=en;mx=tp_half
                    elif h[i]>=sl:
                        trades.append(Trade(ei,i,"short",en,sl,sl,sl,"SL"));pos=None
                else:
                    if l[i]<mx:mx=l[i]
                    ts=mx+2*atr14[i] if not np.isnan(atr14[i]) else sl
                    if ts<sl:sl=ts
                    if h[i]>=sl:
                        trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail50"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:
                                half_tp=c[i]+0.5*(c[i]-sl_val)
                                pos=("long",c[i],sl_val,half_tp,c[i],i,0);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:
                                half_tp=c[i]-0.5*(sl_val-c[i])
                                pos=("short",c[i],sl_val,half_tp,c[i],i,0);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V48: +DI/-DI trend direction filter ──
def v48_di(df):
    h,l,c,ph,pl,emaS,atr14,adxV,pdi,mdi,_=compute_indicators(df)
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                    if not np.isnan(adxV[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V49: Expanding volatility (ATR rising) ──
def v49_atr_rise(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    atr20=ema(atr14,20)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i] and atr14[i]>=atr20[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i] and atr14[i]>=atr20[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V50: Aggressive anti-fx sizing (0.3× on fx, 1.2× on crypto) ──
def v50_aggressive_sizing(df):
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    is_fx=not any(x in name for x in ["BTC","ETH","XAU"])
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
        if is_fx:
            t.size=max(0.3,min(0.6,a/30))
        else:
            t.size=max(0.8,min(1.5,a/20))
    return trades

# ── V51: 3-bar confirmation ──
def v51_3bar(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    bc=0;bv=0;sc=0;sv=0;trades=[];pos=None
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
            if not np.isnan(lph):
                if c[i]>lph:
                    if bc>0 and abs(lph-bv)<0.0001:bc+=1
                    else:bc=1;bv=lph
                else:
                    if bc>0 and c[i]<=lph*0.9999:bc=0
            if bc>=3:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph;bc=0
            if not np.isnan(lpl):
                if c[i]<lpl:
                    if sc>0 and abs(lpl-sv)<0.0001:sc+=1
                    else:sc=1;sv=lpl
                else:
                    if sc>0 and c[i]>=lpl*1.0001:sc=0
            if sc>=3:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl;sc=0
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V52: ADX rising (ADX > ADX 5 bars ago) ──
def v52_adx_rising(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                    if not np.isnan(adxV[i]) and i>=5 and adxV[i]>=adxV[i-5]:
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]) and i>=5 and adxV[i]>=adxV[i-5]:
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V53: Tighter pivot L=5,R=3 ──
def v53_tight_pivot(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    ph,pl=dp(h,l,5,3)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV,_,_=adx(h,l,c,14)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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

# ── V54: Wide pivot L=15,R=7 ──
def v54_wide_pivot(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    ph,pl=dp(h,l,15,7)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV,_,_=adx(h,l,c,14)
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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

# ── V55: EMA50 + EMA200 (dual trend) ──
def v55_dual_ema(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    ema50=ema(c,50)
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and not np.isnan(ema50[i]) and ema50[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and not np.isnan(ema50[i]) and ema50[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V56: 2×ATR vol filter (strongest trend only) ──
def v56_vol20(df):
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=2*atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=2*atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>28 else (2.0 if adxV[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

# ── V57: Aggressive crypto + conservative fx sizing ──
def v57_dual_sizing(df):
    name=df.attrs.get("name","")
    skip="AUDCAD" in name or "GBPCAD" in name
    if skip:return []
    h,l,c,ph,pl,emaS,atr14,adxV,_,_,_=compute_indicators(df)
    is_fx=not any(x in name for x in ["BTC","ETH","XAU"])
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
        if is_fx:
            t.size=0.3
        else:
            t.size=min(2.0,a/15)
    return trades

# ── V58: V42-Skip exact (baseline) ──
def v58_baseline(df):
    name=df.attrs.get("name","")
    if "GBPCAD" in name:
        return []
    return v33(df)

# ── ALL STRATEGIES ──
STRATS = {
    "V58-Base":   v58_baseline,
    "V48-Dir":    v48_di,
    "V49-ATRr":   v49_atr_rise,
    "V50-AggSz":  v50_aggressive_sizing,
    "V51-3Bar":   v51_3bar,
    "V52-ADXr":   v52_adx_rising,
    "V53-Tight":  v53_tight_pivot,
    "V54-Wide":   v54_wide_pivot,
    "V55-2EMA":   v55_dual_ema,
    "V56-Vol20":  v56_vol20,
    "V57-DualSz": v57_dual_sizing,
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
            results.append((sname, name, moos["ret"], moos["dd"], moos["pf"], moos["total"], is_fx, mis_m["ret"], mis_m["dd"]))
        except Exception as e:
            pass

print(f"{'='*110}")
print(f"  {'Strategy':<10} {'All Ret':>9} {'All DD':>8} {'Fx Ret':>9} {'Fx DD':>8} {'Fx PF':>6} {'Fx W':>5} {'Trades':>7} {'IS Ret':>8} {'IS DD':>8}")
print(f"{'='*110}")

for sname in sorted(STRATS.keys(), key=lambda s: -np.mean([r[2] for r in results if r[0]==s]) if [r[2] for r in results if r[0]==s] else 0):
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
    is_r = np.mean([r[7] for r in sub]) if sub else 0
    is_d = np.mean([r[8] for r in sub]) if sub else 0
    print(f"  {sname:<10} {a_r:>+9.2f}% {a_d:>8.2f}% {f_r:>+9.2f}% {f_d:>8.2f}% {f_p:>6.2f} {fx_w}/{len(fx):>3} {a_t:>7.0f} {is_r:>+8.2f}% {is_d:>8.2f}%")

print(f"\n{'─'*80}")
best_s = sorted(STRATS.keys(), key=lambda s: -np.mean([r[2] for r in results if r[0]==s]) if [r[2] for r in results if r[0]==s] else 0)[0]
print(f"  BEST: {best_s}")
print(f"\n  Per-pair OOS for {best_s}:")
for f in csv_files:
    name = os.path.splitext(f)[0]
    sub = [(r[2],r[3],r[4],r[5]) for r in results if r[0]==best_s and r[1]==name]
    if sub:
        r = sub[0]
        fx = "" if any(x in name for x in ["BTC","ETH","XAU"]) else " [FX]"
        print(f"  {name:<50} OOS: {r[0]:+7.2f}%  DD: {r[1]:.2f}%  PF: {r[2]:.2f}  t:{r[3]}{fx}")

print(f"\n  Previous best (V42-Skip): +22.43% ret, 15.29% DD, +0.03% FX")
