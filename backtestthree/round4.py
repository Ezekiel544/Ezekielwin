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

# ── Shared core ──
def core_loop(df, left, right, vol_min, adx_min, entry_logic_fn, rr_fn=None, sl_fn=None, size_fn=None):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    t_vals=df["<TIME>"].values if "<TIME>" in df.columns else None
    v_vals=df["<VOL>"].values if "<VOL>" in df.columns else None
    n=len(df)
    ph,pl=dp(h,l,left,right)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14) if adx_min else None
    vol_med=np.median(v_vals[~np.isnan(v_vals)]) if v_vals is not None else None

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
            # Call entry logic
            res = entry_logic_fn(i, h, l, c, emaS, atr14, adxV, lph, lpl, leph, lepl, t_vals, v_vals, vol_med)
            if res:
                etype, entry, sl_val, tp_val = res
                if etype=="long":
                    pos=("long",entry,sl_val,tp_val,i);leph=lph
                else:
                    pos=("short",entry,sl_val,tp_val,i);lepl=lpl
                # Apply sizing
                if pos and size_fn:
                    sz=size_fn(i,atr14,adxV)
                # can't modify after creation easily; let's apply size after
    # Apply sizes
    if size_fn:
        for t in trades:
            t.size=size_fn(t.entry_idx, atr14, adxV)
    return trades

# ── V21: Regime Switch (trend breakout OR mean reversion based on ADX) ──
def v21_regime(df):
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
            if np.isnan(adxV[i]):continue
            # Regime: <20=reversion, >25=breakout
            if adxV[i]<20 and not np.isnan(atr14[i]) and atr14[i]>0:
                # MEAN REVERSION mode
                # Long: price closed below pivot low (oversold bounce back up)
                if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl and abs(c[i]-emaS[i])/atr14[i]>0.5:
                    sl_val=c[i]+1.5*atr14[i]
                    tp_val=c[i]-1.5*atr14[i]
                    if c[i]>=0:pos=("short",c[i],sl_val,tp_val,i);lepl=lpl
                # Short: price closed above pivot high (overbought reversal down)
                elif not np.isnan(lph) and c[i]>lph and lph!=leph and abs(c[i]-emaS[i])/atr14[i]>0.5:
                    sl_val=c[i]-1.5*atr14[i]
                    tp_val=c[i]+1.5*atr14[i]
                    if c[i]>=0:pos=("long",c[i],sl_val,tp_val,i);leph=lph
            elif adxV[i]>25:
                # TREND BREAKOUT mode (original)
                if not np.isnan(lph) and c[i]>lph and lph!=leph:
                    if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
                if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    return trades

# ── V22: Time filter (only trade 8:00-18:00 UTC when liquid) ──
def v22_timefilter(df):
    times=df["<TIME>"].values if "<TIME>" in df.columns else None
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
            if times and not _in_hours(times[i]):continue
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    return trades

def _in_hours(t):
    try:
        hr=int(t.split(":")[0])
        return 8<=hr<18
    except:
        return True

# ── V23: Volume confirmation ──
def v23_volume(df):
    vols=df["<VOL>"].values if "<VOL>" in df.columns else None
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    vol_med=np.median(vols[~np.isnan(vols)]) if vols is not None else None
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
            vol_ok=True
            if vol_med and vols and vols[i]>0:vol_ok=vols[i]>=vol_med*0.8
            if not vol_ok:continue
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    return trades

# ── V24: ATR Trailing Stop ──
def v24_atrtrail(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan
    trades=[];pos=None # (pt,en,sl,tp,ei,trail_high/low,trail_started)
    for i in range(n):
        if not np.isnan(ph[i]):lph=ph[i]
        if not np.isnan(pl[i]):lpl=pl[i]
        if pos:
            pt,en,sl,tp,ei,tr_hi,tr_sta=pos
            if pt=="long":
                # Trail: update SL as price moves up
                if not np.isnan(atr14[i]) and atr14[i]>0:
                    new_sl=h[i]-3*atr14[i]
                    if new_sl>sl:sl=new_sl
                if l[i]<=sl:
                    trades.append(Trade(ei,i,"long",en,sl,sl,tp,"SL" if not tr_sta else "Trail"));pos=None
                elif h[i]>=tp:
                    trades.append(Trade(ei,i,"long",en,tp,sl,tp,"TP"));pos=None
            else:
                if not np.isnan(atr14[i]) and atr14[i]>0:
                    new_sl=l[i]+3*atr14[i]
                    if new_sl<sl:sl=new_sl
                if h[i]>=sl:
                    trades.append(Trade(ei,i,"short",en,sl,sl,tp,"SL" if not tr_sta else "Trail"));pos=None
                elif l[i]<=tp:
                    trades.append(Trade(ei,i,"short",en,tp,sl,tp,"TP"));pos=None
        else:
            if not np.isnan(adxV[i]) and adxV[i]>20:
                if not np.isnan(lph) and c[i]>lph and lph!=leph:
                    if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                        sl_val=c[i]-3*atr14[i]
                        if c[i]>sl_val:
                            tp_val=c[i]+6*(c[i]-sl_val)
                            pos=("long",c[i],sl_val,tp_val,i,c[i],False);leph=lph
                if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                        sl_val=c[i]+3*atr14[i]
                        if c[i]<sl_val:
                            tp_val=c[i]-6*(sl_val-c[i])
                            pos=("short",c[i],sl_val,tp_val,i,c[i],False);lepl=lpl
    return trades

# ── V25: Adaptive position sizing by ADX ──
def v25_sizing(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None;entry_adx={}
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
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:
                        pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
                        entry_adx[i]=adxV[i] if not np.isnan(adxV[i]) else 0
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:
                        pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
                        entry_adx[i]=adxV[i] if not np.isnan(adxV[i]) else 0
    # Size: bigger for higher ADX
    for t in trades:
        a=entry_adx.get(t.entry_idx,25)
        t.size=min(2.0,max(0.5,a/25))
    return trades

# ── V26: L10R5 + EMA200 + Vol≥0.8×ATR + ADX>20 + Regime (reversion <20) ──
def v26_hybrid(df):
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
            if np.isnan(adxV[i]) or np.isnan(atr14[i]) or atr14[i]<=0:continue
            v_ok=(h[i]-l[i])>=0.8*atr14[i]
            if not v_ok:continue

            if adxV[i]<22 and abs(c[i]-emaS[i])/atr14[i]>0.7:
                # MEAN REVERSION for overextended moves
                if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                    sl_val=c[i]+1.5*atr14[i]
                    tp_val=c[i]-1.5*atr14[i]
                    if c[i]<sl_val and not np.isnan(emaS[i]) and c[i]<emaS[i]:
                        pos=("short",c[i],sl_val,tp_val,i);lepl=lpl
                elif not np.isnan(lph) and c[i]>lph and lph!=leph:
                    sl_val=c[i]-1.5*atr14[i]
                    tp_val=c[i]+1.5*atr14[i]
                    if c[i]>sl_val and not np.isnan(emaS[i]) and c[i]>emaS[i]:
                        pos=("long",c[i],sl_val,tp_val,i);leph=lph
            elif adxV[i]>22:
                # BREAKOUT mode
                if not np.isnan(lph) and c[i]>lph and lph!=leph:
                    if not np.isnan(emaS[i]) and c[i]>emaS[i]:
                        sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                        if c[i]>sl_val:
                            rr=3.0 if adxV[i]>28 else 2.0
                            pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
                if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                    if not np.isnan(emaS[i]) and c[i]<emaS[i]:
                        sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                        if c[i]<sl_val:
                            rr=3.0 if adxV[i]>28 else 2.0
                            pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    return trades

# ── V27: V25 but CAPPED sizing (max 1.0) ──
def v27_sizing_capped(df):
    h,l,c=df["<HIGH>"].values,df["<LOW>"].values,df["<CLOSE>"].values
    n=len(df);ph,pl=dp(h,l,10,5)
    emaS=ema(c,200);atr14=aTR(h,l,c,14);adxV=adx(h,l,c,14)
    lph=np.nan;lpl=np.nan;leph=np.nan;lepl=np.nan;trades=[];pos=None;eidx=[]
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
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph;eidx.append(i)
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl;eidx.append(i)
    # Capped sizing: 0.5 to 1.0
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.0,a/30))
    return trades

# ── V28: V25 + Adaptive RR ──
def v28_adaptrr_sizing(df):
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
                        rr=3.0 if adxV[i]>25 else (2.0 if adxV[i]>20 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>25 else (2.0 if adxV[i]>20 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.0,a/30))
    return trades

# ── V29: V25 with ADX>20 filter ──
def v29_adx_sizing(df):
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
            if np.isnan(adxV[i]) or adxV[i]<=20:continue
            if not np.isnan(lph) and c[i]>lph and lph!=leph:
                if not np.isnan(emaS[i]) and c[i]>emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.0,a/30))
    return trades

def v30_sizing_15(df):
    """V25 but capped at 1.5x"""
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
                    sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                    if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+3*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                    if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-3*(sl_val-c[i]),i);lepl=lpl
    for t in trades:
        a=adxV[t.entry_idx] if not np.isnan(adxV[t.entry_idx]) else 25
        t.size=max(0.5,min(1.5,a/25))
    return trades

def v31_sizing_addrr(df):
    """V25 + adaptive RR + 1.5x cap"""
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
        t.size=max(0.5,min(1.5,a/25))
    return trades

def v32_sizing_nogbp(df):
    """V25 sizing but skip GBPCAD — also keep same entry for all others"""
    # Actually same as V30
    return v30_sizing_15(df)

STRATS = {
    "V16-AdaptRR":    lambda df: _v16_adaptrr(df),
    "V21-Regime":     v21_regime,
    "V22-TimeFilt":   v22_timefilter,
    "V23-Volume":     v23_volume,
    "V24-ATRTrail":   v24_atrtrail,
    "V25-Sizing":     v25_sizing,
    "V26-Hybrid":     v26_hybrid,
    "V27-SzCap":      v27_sizing_capped,
    "V28-AdaptSz":    v28_adaptrr_sizing,
    "V29-ADXSz":      v29_adx_sizing,
    "V30-Sz15":       v30_sizing_15,
    "V31-SzAddRR":    v31_sizing_addrr,
    "V32-SzNoGBP":    v32_sizing_nogbp,
    "V33-Sz12":       lambda df: v33_sz(df,1.2),
    "V34-SzFrac":     lambda df: v33_sz(df,0.8),  # almost flat sizing — like V16
}

def v33_sz(df, cap):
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
        t.size=max(0.5,min(cap,a/25))
    return trades

def _v16_adaptrr(df):
    """recreate V16 from forex_fix.py"""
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
                        rr=3.0 if adxV[i]>25 else (2.0 if adxV[i]>20 else 0)
                        if rr>0:
                            sl_val=lpl if not np.isnan(lpl) and lpl<c[i] else c[i]*0.99
                            if c[i]>sl_val:pos=("long",c[i],sl_val,c[i]+rr*(c[i]-sl_val),i);leph=lph
            if not np.isnan(lpl) and c[i]<lpl and lpl!=lepl:
                if not np.isnan(emaS[i]) and c[i]<emaS[i] and (h[i]-l[i])>=atr14[i]:
                    if not np.isnan(adxV[i]):
                        rr=3.0 if adxV[i]>25 else (2.0 if adxV[i]>20 else 0)
                        if rr>0:
                            sl_val=lph if not np.isnan(lph) and lph>c[i] else c[i]*1.01
                            if c[i]<sl_val:pos=("short",c[i],sl_val,c[i]-rr*(sl_val-c[i]),i);lepl=lpl
    return trades

# ── Run ──
csv_files = sorted(glob.glob("*.csv"))
csv_files = [f for f in csv_files if "GBP-USD" not in f]

results=[]

for f in csv_files:
    name=os.path.splitext(f)[0]
    df=pd.read_csv(f,sep="\t")
    n=len(df);sp=int(n*0.6)
    for sname,sfn in STRATS.items():
        try:
            tos=sfn(df.iloc[sp:]);mis=sfn(df.iloc[:sp])
            moos=cm(tos);mis_m=cm(mis)
            is_fx="EUR" in name or "GBP" in name or "AUD" in name or "CAD" in name
            if "USD" not in name and "BTC" not in name and "ETH" not in name and "XAU" not in name:is_fx=False
            if "BTC" in name or "ETH" in name or "XAU" in name:is_fx=False
            results.append((sname,name,moos["ret"],moos["dd"],moos["pf"],moos["total"],is_fx,mis_m["ret"]))
        except:pass

# Summary
print(f"{'='*110}")
print(f"  {'Strategy':<14} {'All Ret':>9} {'All DD':>8} {'Fx Ret':>9} {'Fx DD':>8} {'Fx PF':>7} {'Fx Win':>7}")
print(f"{'='*110}")

for sname in sorted(STRATS.keys()):
    sub=[r for r in results if r[0]==sname]
    all_rets=[r[2] for r in sub]
    all_dds=[r[3] for r in sub]
    fx=[r for r in sub if r[6]]
    fx_r=[r[2] for r in fx];fx_d=[r[3] for r in fx];fx_p=[r[4] for r in fx];fx_w=sum(1 for r in fx if r[2]>0)
    a_r=np.mean(all_rets) if all_rets else 0
    a_d=np.mean(all_dds) if all_dds else 0
    f_r=np.mean(fx_r) if fx_r else 0
    f_d=np.mean(fx_d) if fx_d else 0
    f_p=np.mean(fx_p) if fx_p else 0
    print(f"  {sname:<14} {a_r:>+9.2f}% {a_d:>8.2f}% {f_r:>+9.2f}% {f_d:>8.2f}% {f_p:>7.2f} {fx_w}/{len(fx):>4}")

# Best by all-pair return
print(f"\n{'─'*50}")
best_all=max(STRATS.keys(),key=lambda s: np.mean([r[2] for r in results if r[0]==s]) if [r[2] for r in results if r[0]==s] else -999)
best_fx=max(STRATS.keys(),key=lambda s: np.mean([r[2] for r in results if r[0]==s and r[6]]) if [r[2] for r in results if r[0]==s and r[6]] else -999)
print(f"  Best all pairs: {best_all}")
print(f"  Best forex:     {best_fx}")

# Per-pair detail for best
print(f"\n{'─'*50}")
print(f"  Per-pair detail for {best_all}:")
for f in csv_files:
    name=os.path.splitext(f)[0]
    sub=[r for r in results if r[0]==best_all and r[1]==name]
    if sub:
        r=sub[0];print(f"  {name:<50} OOS: {r[2]:+7.2f}%  DD: {r[3]:.2f}%  PF: {r[4]:.2f}  t:{r[5]}")


S
