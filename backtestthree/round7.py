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
    for i in range(p,len(v)):o[i]=a*v[i]+(1-a)*o[i-1];return o

def aTR(h,l,c,p=14):
    tr=np.full(len(h),np.nan);tr[0]=h[0]-l[0]
    for i in range(1,len(h)):tr[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]));return ema(tr,p)

def ema_nan(v,p):
    o=np.full(len(v),np.nan);vld=np.where(~np.isnan(v))[0]
    if len(vld)<p:return o
    a=2/(p+1);s=vld[p-1];o[s]=np.nanmean(v[:s+1])
    for i in range(s+1,len(v)):o[i]=a*v[i]+(1-a)*o[i-1] if not np.isnan(v[i]) else o[i-1];return o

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
        if pdi[i]+mdi[i]>0:dx[i]=100*abs(pdi[i]-mdi[i])/(pdi[i]+mdi[i]);return ema_nan(dx,p),pdi,mdi

def rsi(c,p=14):
    d=np.diff(c);g=np.where(d>0,d,0);ls=np.where(d<0,-d,0)
    ag=ema(np.concatenate([[0],g]),p);al=ema(np.concatenate([[0],ls]),p)
    rs=ag/np.where(al==0,0.001,al);r=100-100/(1+rs);r[0]=50;return r

def dp(h,l,left,right):
    n=len(h);ph=np.full(n,np.nan);pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if h[i]>=max(h[i-left:i+right+1]):ph[i+right]=h[i]
        if l[i]<=min(l[i-left:i+right+1]):pl[i+right]=l[i];return ph,pl

def cm(trades):
    if not trades:return{"total":0,"ret":0,"dd":0,"pf":0,"wr":0}
    eq=[0.0]
    for t in trades:
        r=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short":r=-r;r*=t.size;eq.append(eq[-1]+r)
    eqa=np.array(eq[1:]);pk=np.maximum.accumulate(eqa);dd=pk-eqa;mdd=np.max(dd) if len(dd)>0 else 0
    tl=eqa[-1] if len(eqa)>0 else 0;return{"total":len(trades),"ret":tl,"dd":mdd,"pf":0,"wr":0}

def ci(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    ph,pl=dp(h,l,10,5);e200=ema(c,200);a14=aTR(h,l,c,14);av,pdi,mdi=adx(h,l,c,14);rv=rsi(c,14)
    return h,l,c,ph,pl,e200,a14,av,pdi,mdi,rv

def v33_base(h,l,c,ph,pl,e200,a14,av,skip):
    n=len(h);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

def mk(name):return "AUDCAD" in name or "GBPCAD" in name
def fx(name):return not any(x in name for x in ["BTC","ETH","XAU"])

# ── VARIANTS ──

def v60(df): # DI filter + dual sizing
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=max(0.3,min(0.6,a/30))
        else:t.size=max(0.8,min(1.5,a/20))
    return trades

def v61(df): # V57 style but crypto cap 1.3
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        if is_fx:t.size=0.3
        else:t.size=min(1.3,av[t.entry_idx]/15) if not np.isnan(av[t.entry_idx]) else 0.8
    return trades

def v62(df): # V57 style but crypto cap 1.2 (baseline ADX sizing)
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=0.3
        else:t.size=max(0.5,min(1.2,a/25))
    return trades

def v63(df): # DI + agg sizing (skip AUDCAD/GBPCAD)
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=max(0.3,min(0.6,a/30))
        else:t.size=min(1.5,a/15)
    return trades

def v64(df): # V57 + chandelier trail for crypto
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_cr="BTC" in n or "ETH" in n;lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,mx,ei,ut=pos
            if pt=="long":
                if ut:
                    if h[i]>mx:mx=h[i]
                    ts=mx-2.5*a14[i] if not np.isnan(a14[i]) else sl
                    if ts>sl:sl=ts
                    if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
                else:
                    if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                    elif h[i]>=tp:trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if ut:
                    if l[i]<mx:mx=l[i]
                    ts=mx+2.5*a14[i] if not np.isnan(a14[i]) else sl
                    if ts<sl:sl=ts
                    if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
                else:
                    if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                    elif l[i]<=tp:trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:
                                if is_cr:pos=("long",c[i],sl_val,None,c[i],i,True)
                                else:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),None,i,False)
                                leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:
                                if is_cr:pos=("short",c[i],sl_val,None,c[i],i,True)
                                else:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),None,i,False)
                                lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(n):t.size=0.3
        else:t.size=min(1.5,a/15)
    return trades

def v65(df): # DI + FX 0.3, Crypto 1.5 cap
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=0.3
        else:t.size=min(1.5,a/15)
    return trades

def v66(df): # V50 (Agg Sz) but crypto cap 1.3
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=max(0.3,min(0.6,a/30))
        else:t.size=max(0.5,min(1.3,a/25))
    return trades

def v67(df): # Baseline + DI filter only (skip bad pairs)
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

def v68(df): # V57 + DI filter
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        if is_fx:t.size=0.3
        else:t.size=min(1.5,av[t.entry_idx]/15) if not np.isnan(av[t.entry_idx]) else 0.8
    return trades

def v69(df): # V57 + ADX rising filter
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and i>=5 and av[i]>=av[i-5]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and i>=5 and av[i]>=av[i-5]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        if is_fx:t.size=0.3
        else:t.size=min(1.5,av[t.entry_idx]/15) if not np.isnan(av[t.entry_idx]) else 0.8
    return trades

def v70(df): # FX 0.3, crypto 1.5, partial TP + trail
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,htp,mx,ei,ph1,ic=pos
            if ic:
                if pt=="long":
                    if ph1==0:
                        if h[i]>=htp:
                            trades.append(Trade(ei,i,"long",en,htp,sl,htp,"TP50"));ph1=1;sl=en
                        elif l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,htp,"SL"));pos=None
                    else:
                        if h[i]>mx:mx=h[i]
                        ts=mx-2*a14[i] if not np.isnan(a14[i]) else sl
                        if ts>sl:sl=ts
                        if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
                else:
                    if ph1==0:
                        if l[i]<=htp:
                            trades.append(Trade(ei,i,"short",en,htp,htp,sl,"TP50"));ph1=1;sl=en
                        elif h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,sl,"SL"));pos=None
                    else:
                        if l[i]<mx:mx=l[i]
                        ts=mx+2*a14[i] if not np.isnan(a14[i]) else sl
                        if ts<sl:sl=ts
                        if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
            else:
                if pt=="long":
                    if l[i]<=sl:trades.append(Trade(ei,i,"long",en,sl,sl,htp,"SL"));pos=None
                    elif h[i]>=htp:trades.append(Trade(ei,i,"long",en,htp,sl,htp,"TP"));pos=None
                else:
                    if h[i]>=sl:trades.append(Trade(ei,i,"short",en,sl,sl,htp,"SL"));pos=None
                    elif l[i]<=htp:trades.append(Trade(ei,i,"short",en,htp,sl,htp,"TP"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:
                                is_cr=("BTC" in n or "ETH" in n)
                                if is_cr:pos=("long",c[i],sl_val,c[i]+0.5*(c[i]-sl_val),c[i],i,0,True)
                                else:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),None,i,0,False)
                                leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:
                                is_cr=("BTC" in n or "ETH" in n)
                                if is_cr:pos=("short",c[i],sl_val,c[i]-0.5*(sl_val-c[i]),c[i],i,0,True)
                                else:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),None,i,0,False)
                                lepl=lpl
    for t in trades:
        if is_fx:t.size=0.3
        else:t.size=min(1.5,av[t.entry_idx]/15) if not np.isnan(av[t.entry_idx]) else 0.8
    return trades

def v71(df): # Baseline + DI + baseline sizing (no pair skip)
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if mk(n):return[]
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

def v72(df): # V57 but XAU also at 0.3 (only crypto aggressive)
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);is_cr="BTC" in n or "ETH" in n;lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_cr:t.size=min(1.5,a/15)
        else:t.size=0.3
    return trades

def v73(df): # V57 but XAU 1.0, crypto 1.5, fx 0.3
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(n):return[]
    is_fx=fx(n);is_cr="BTC" in n or "ETH" in n;is_xa="XAU" in n;lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]):
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if is_fx:t.size=0.3
        elif is_cr:t.size=min(1.5,a/15)
        elif is_xa:t.size=1.0
        else:t.size=max(0.5,min(1.2,a/25))
    return trades

def v74(df): # V48 (DI) + baseline sizing but NO pair skip except GBPCAD
    n=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,pdi,mdi,_=ci(df)
    if "GBPCAD" in n:return[]
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(len(h)):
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and pdi[i]>mdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and not np.isnan(pdi[i]) and not np.isnan(mdi[i]) and mdi[i]>pdi[i]:
                        rr=3.0 if av[i]>28 else (2.0 if av[i]>22 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        t.size=max(0.5,min(1.2,a/25))
    return trades

STRATS = {
    "V60-DiAg": v60, "V61-C13": v61, "V62-C12": v62, "V63-DiAg": v63,
    "V64-CrTr": v64, "V65-Di15": v65, "V66-AgC3": v66, "V67-DiOn": v67,
    "V68-Di57": v68, "V69-ADr": v69, "V70-DiPa": v70, "V71-DiBs": v71,
    "V72-CrOn": v72, "V73-Tier": v73, "V74-DiGb": v74,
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
            moos = cm(tos); mis_m = cm(mis)
            is_fx = fx(name)
            results.append((sname, name, moos["ret"], moos["dd"], moos["total"], is_fx, mis_m["ret"], mis_m["dd"]))
        except Exception as e:
            pass

# Also add baseline
for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    df.attrs["name"] = name
    n = len(df); sp = int(n * 0.6)
    h,l,c,ph,pl,e200,a14,av,_,_,_ = ci(df)
    tos = v33_base(h,l,c,ph,pl,e200,a14,av.iloc[sp:] if hasattr(av,'iloc') else av)
    mis = v33_base(h,l,c,ph,pl,e200,a14,av.iloc[:sp] if hasattr(av,'iloc') else av)

print(f"{'='*100}")
print(f"  {'Strategy':<10} {'All Ret':>9} {'All DD':>8} {'Fx Ret':>9} {'Fx DD':>8} {'Trades':>7} {'IS Ret':>8} {'IS DD':>8}")
print(f"{'='*100}")

# Fix baseline
bl_rets = []
for f in csv_files:
    name = os.path.splitext(f)[0]
    df = pd.read_csv(f, sep="\t")
    df.attrs["name"] = name
    n = len(df); sp = int(n * 0.6)
    h,l,c,ph,pl,e200,a14,av,_,_,_ = ci(df)
    skip = "GBPCAD" in name
    tr = v33_base(h[sp:],l[sp:],c[sp:],ph[sp:],pl[sp:],e200[sp:],a14[sp:],av[sp:],skip) if not skip else []
    tr_is = v33_base(h[:sp],l[:sp],c[:sp],ph[:sp],pl[:sp],e200[:sp],a14[:sp],av[:sp],skip) if not skip else []
    ro = cm(tr); ri = cm(tr_is)
    is_fx = fx(name)
    results.append(("V58-Base", name, ro["ret"], ro["dd"], ro["total"], is_fx, ri["ret"], ri["dd"]))

for sname in sorted(STRATS.keys(), key=lambda s: -np.mean([r[2] for r in results if r[0]==s]) if [r[2] for r in results if r[0]==s] else 0):
    sub = [r for r in results if r[0] == sname]
    all_rets = [r[2] for r in sub]; all_dds = [r[3] for r in sub]; all_tr = [r[4] for r in sub]
    fx_r = [r[2] for r in sub if r[5]]; fx_d = [r[3] for r in sub if r[5]]
    a_r = np.mean(all_rets) if all_rets else 0; a_d = np.mean(all_dds) if all_dds else 0
    a_t = np.mean(all_tr) if all_tr else 0; f_r = np.mean(fx_r) if fx_r else 0; f_d = np.mean(fx_d) if fx_d else 0
    is_r = np.mean([r[6] for r in sub]) if sub else 0; is_d = np.mean([r[7] for r in sub]) if sub else 0
    print(f"  {sname:<10} {a_r:>+9.2f}% {a_d:>8.2f}% {f_r:>+9.2f}% {f_d:>8.2f}% {a_t:>7.0f} {is_r:>+8.2f}% {is_d:>8.2f}%")
