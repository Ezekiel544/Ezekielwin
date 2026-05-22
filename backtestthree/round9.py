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

def rsi(c,p=14):
    d=np.diff(c);g=np.where(d>0,d,0);ls=np.where(d<0,-d,0)
    ag=ema(np.concatenate([[0],g]),p);al=ema(np.concatenate([[0],ls]),p)
    rs=ag/np.where(al==0,0.001,al);r=100-100/(1+rs);r[0]=50;return r

def dp(h,l,left,right):
    n=len(h);ph=np.full(n,np.nan);pl=np.full(n,np.nan)
    for i in range(left,n-right):
        if h[i]>=max(h[i-left:i+right+1]):ph[i+right]=h[i]
        if l[i]<=min(l[i-left:i+right+1]):pl[i+right]=l[i]
    return ph,pl

def cm(trades):
    if not trades:return{"total":0,"ret":0,"dd":0,"pf":0,"wr":0}
    eq=[0.0];w=[]
    for t in trades:
        r=(t.exit_price-t.entry)/t.entry*100
        if t.direction=="short":r=-r;r*=t.size;eq.append(eq[-1]+r)
    eqa=np.array(eq[1:]);pk=np.maximum.accumulate(eqa);dd=pk-eqa
    mdd=np.max(dd) if len(dd)>0 else 0;tl=eqa[-1] if len(eqa)>0 else 0
    wr=len(w)/len(trades)*100 if trades else 0
    return{"total":len(trades),"ret":tl,"dd":mdd,"pf":0,"wr":wr}

def ci(df):
    h=df["<HIGH>"].values;l=df["<LOW>"].values;c=df["<CLOSE>"].values
    ph,pl=dp(h,l,10,5);e200=ema(c,200);a14=aTR(h,l,c,14);av,pdi,mdi=adx(h,l,c,14);rv=rsi(c,14)
    return h,l,c,ph,pl,e200,a14,av,pdi,mdi,rv

def mk(name): return "AUDCAD" in name or "GBPCAD" in name
def fx(name): return not any(x in name for x in ["BTC","ETH","XAU"])

# ── V100: Tick volume confirmation ──
def v100_volume(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
    tv=df["<TICKVOL>"].values;tv20=ema(tv.astype(float),20)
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i] and not np.isnan(tv20[i]) and tv[i]>tv20[i]*1.2:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i] and not np.isnan(tv20[i]) and tv[i]>tv20[i]*1.2:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V101: Break 2 consecutive pivots ──
def v101_double_pivot(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
    n=len(df);pivots_h=[]
    for i in range(10,n-5):
        if h[i]>=max(h[i-10:i+6]):pivots_h.append((i+5,h[i]))
    pivots_l=[]
    for i in range(10,n-5):
        if l[i]<=min(l[i-10:i+6]):pivots_l.append((i+5,l[i]))
    # Build arrays of 2nd-to-last pivot values
    ph2=np.full(n,np.nan);pl2=np.full(n,np.nan)
    for idx in range(len(pivots_h)):
        pi,pv=pivots_h[idx]
        if idx>=1: ph2[pi]=pivots_h[idx-1][1]
    for idx in range(len(pivots_l)):
        pi,pv=pivots_l[idx]
        if idx>=1: pl2[pi]=pivots_l[idx-1][1]
    lph=np.nan;lpl=np.nan;lph2=np.nan;lpl2=np.nan;leph=np.nan;lepl=np.nan
    trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if not np.isnan(ph2[i]):lph2=ph2[i]
        if not np.isnan(pl2[i]):lpl2=pl2[i]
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
                if not np.isnan(lph2) and c[i]>lph2:
                    if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                        if not np.isnan(av[i]) and av[i]>22:
                            rr=3.0 if av[i]>28 else 2.0
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(lpl2) and c[i]<lpl2:
                    if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                        if not np.isnan(av[i]) and av[i]>22:
                            rr=3.0 if av[i]>28 else 2.0
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V102: ATR-based dynamic target ──
def v102_atr_target(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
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
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        tp=c[i]+2*a14[i] if not np.isnan(a14[i]) else c[i]+2*(c[i]-sl_val)
                        if c[i]>sl_val: pos=("long",c[i],sl_val,tp,i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        tp=c[i]-2*a14[i] if not np.isnan(a14[i]) else c[i]-2*(sl_val-c[i])
                        if c[i]<sl_val: pos=("short",c[i],sl_val,tp,i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V103: Keltner channel breakout ──
def v103_keltner(df):
    name=df.attrs.get("name","");h,l,c,_,_,_,a14,av,_,_,_=ci(df)
    if mk(name): return []
    e20=ema(c,20)
    n=len(df);trades=[];pos=None
    for i in range(n):
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(e20[i]) and not np.isnan(a14[i]) and not np.isnan(av[i]):
                ktop=e20[i]+2*a14[i];kbot=e20[i]-2*a14[i]
                if c[i]>ktop and av[i]>22 and (h[i]-l[i])>=a14[i]:
                    sl_val=e20[i]
                    rr=3.0 if av[i]>28 else 2.0
                    if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i)
                elif c[i]<kbot and av[i]>22 and (h[i]-l[i])>=a14[i]:
                    sl_val=e20[i]
                    rr=3.0 if av[i]>28 else 2.0
                    if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i)
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V104: EMA9/21 cross + pivot ──
def v104_ema_cross(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,_,a14,av,_,_,_=ci(df)
    if mk(name): return []
    e9=ema(c,9);e21=ema(c,21)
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
                if not np.isnan(e9[i]) and not np.isnan(e21[i]) and e9[i]>e21[i] and c[i]>e9[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>20:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e9[i]) and not np.isnan(e21[i]) and e9[i]<e21[i] and c[i]<e9[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>20:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V105: Scale out at 1:1 and 2:1 ──
def v105_scale_out(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp2,ph1,ph2,ei=pos
            if pt=="long":
                if l[i]<=sl: 
                    ret=0
                    if ph1: ret+=0.5*(en+(en-sl))
                    if ph2: ret+=0.5*(en+2*(en-sl))
                    trades.append(Trade(ei,i,"long",en,sl,sl,tp2,"SL"));pos=None
                else:
                    if not ph1 and h[i]>=en+(en-sl):
                        trades.append(Trade(ei,i,"long",en,en+(en-sl),sl,en+(en-sl),"TP1",0.5));ph1=True
                    if not ph2 and h[i]>=en+2*(en-sl):
                        trades.append(Trade(ei,i,"long",en,en+2*(en-sl),sl,en+2*(en-sl),"TP2",0.5));ph2=True
                        pos=None
            else:
                if h[i]>=sl: 
                    trades.append(Trade(ei,i,"short",en,sl,sl,tp2,"SL"));pos=None
                else:
                    if not ph1 and l[i]<=en-(en-sl):
                        trades.append(Trade(ei,i,"short",en,en-(en-sl),en-(en-sl),sl,"TP1",0.5));ph1=True
                    if not ph2 and l[i]<=en-2*(en-sl):
                        trades.append(Trade(ei,i,"short",en,en-2*(en-sl),en-2*(en-sl),sl,"TP2",0.5));ph2=True
                        pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),False,False,i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),False,False,i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V106: High ADX 2x sizing ──
def v106_high_adx_sizing(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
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
        if fx(name): t.size=0.3
        else:
            if a>35: t.size=2.0
            elif a>30: t.size=1.5
            else: t.size=min(1.2,a/25)
    return trades

# ── V107: Fixed RR=1.5 (higher win rate) ──
def v107_higher_wr(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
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
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+1.5*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-1.5*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V108: ATR trailing (3x initial, 2x trail) ──
def v108_trail_v2(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
    n=len(df);lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,mx,ei=pos
            if pt=="long":
                if h[i]>mx: mx=h[i]
                sl=max(sl,mx-2*a14[i]) if not np.isnan(a14[i]) else sl
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,0,0,"Trail"));pos=None
            else:
                if l[i]<mx: mx=l[i]
                sl=min(sl,mx+2*a14[i]) if not np.isnan(a14[i]) else sl
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,0,0,"Trail"));pos=None
        else:
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        sl=c[i]-3*a14[i]
                        if c[i]>sl: pos=("long",c[i],sl,c[i],i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        sl=c[i]+3*a14[i]
                        if c[i]<sl: pos=("short",c[i],sl,c[i],i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V109: Donchian 20 breakout ──
def v109_donchian(df):
    name=df.attrs.get("name","");h,l,c,_,_,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
    n=len(df);dh20=np.full(n,np.nan);dl20=np.full(n,np.nan)
    for i in range(20,n):
        dh20[i]=np.max(h[i-19:i+1]);dl20[i]=np.min(l[i-19:i+1])
    trades=[];pos=None
    for i in range(n):
        if pos:
            pt,en,sl,tp,ei=pos
            if pt=="long":
                if l[i]<=sl: trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL"));pos=None
                elif h[i]>=tp: trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if h[i]>=sl: trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL"));pos=None
                elif l[i]<=tp: trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(dh20[i]) and c[i]>dh20[i-1]:
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=dl20[i] if not np.isnan(dl20[i]) and dl20[i]<c[i] else c[i]*0.99
                        if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i)
            if not np.isnan(dl20[i]) and c[i]<dl20[i-1]:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=a14[i]:
                    if not np.isnan(av[i]) and av[i]>22:
                        rr=3.0 if av[i]>28 else 2.0
                        sl_val=dh20[i] if not np.isnan(dh20[i]) and dh20[i]>c[i] else c[i]*1.01
                        if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i)
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else: t.size=min(1.3,a/15)
    return trades

# ── V110: ADX+ATR combo (high conviction trades, big sizing) ──
def v110_high_conviction(df):
    name=df.attrs.get("name","");h,l,c,ph,pl,e200,a14,av,_,_,_=ci(df)
    if mk(name): return []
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
                if not np.isnan(e200[i]) and c[i]>e200[i] and (h[i]-l[i])>=1.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        rr=3.0 if av[i]>30 else (2.0 if av[i]>25 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val: pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(e200[i]) and c[i]<e200[i] and (h[i]-l[i])>=1.5*a14[i]:
                    if not np.isnan(av[i]) and av[i]>25:
                        rr=3.0 if av[i]>30 else (2.0 if av[i]>25 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val: pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=av[t.entry_idx] if not np.isnan(av[t.entry_idx]) else 25
        if fx(name): t.size=0.3
        else:
            if a>35: t.size=2.5
            elif a>30: t.size=2.0
            else: t.size=1.0
    return trades

STRATS = {
    "V100-Vol": v100_volume, "V101-2Piv": v101_double_pivot, "V102-ATR": v102_atr_target,
    "V103-Kelt": v103_keltner, "V104-ECr": v104_ema_cross, "V105-Out": v105_scale_out,
    "V106-HiADX": v106_high_adx_sizing, "V107-WR15": v107_higher_wr, "V108-Tr2": v108_trail_v2,
    "V109-Don": v109_donchian, "V110-HiC": v110_high_conviction,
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
            if tos is None: tos=[]
            if mis is None: mis=[]
            moos=cm(tos);mis_m=cm(mis)
            is_fx=not any(x in name for x in["BTC","ETH","XAU"])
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
    print(f"  V61-C13 (best conservative): +24.56% ret, 13.49% DD")
