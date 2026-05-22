import numpy as np
import pandas as pd
import glob
import os
from dataclasses import dataclass
from typing import Optional

RR = 3.0
LEFT = 10
RIGHT = 10

@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    direction: str
    entry: float
    exit_price: float
    sl: float
    tp: float
    exit_reason: str
    size: float = 1.0

# ── Indicators ──────────────────────────────────────────────

def ema(values, period):
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1)
    out[period - 1] = np.mean(values[:period])
    for i in range(period, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out

def aTR(highs, lows, closes, period=14):
    tr = np.full(len(highs), np.nan)
    tr[0] = highs[0] - lows[0]
    for i in range(1, len(highs)):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    return ema(tr, period)

def adx(highs, lows, closes, period=14):
    n = len(highs)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    atr_vals = ema(tr, period)
    plus_di = np.full(n, np.nan)
    minus_di = np.full(n, np.nan)
    adx_vals = np.full(n, np.nan)
    smooth_pdm = ema(plus_dm, period)
    smooth_mdm = ema(minus_dm, period)
    for i in range(period, n):
        if atr_vals[i] and atr_vals[i] > 0:
            plus_di[i] = 100 * smooth_pdm[i] / atr_vals[i]
            minus_di[i] = 100 * smooth_mdm[i] / atr_vals[i]
    dx = np.full(n, np.nan)
    for i in range(period * 2, n):
        if (plus_di[i] + minus_di[i]) > 0:
            dx[i] = 100 * abs(plus_di[i] - minus_di[i]) / (plus_di[i] + minus_di[i])
    adx_vals = ema_nan(dx, period)
    return adx_vals

def ema_nan(values, period):
    out = np.full(len(values), np.nan)
    valid = np.where(~np.isnan(values))[0]
    if len(valid) < period:
        return out
    alpha = 2.0 / (period + 1)
    start = valid[period - 1]
    out[start] = np.nanmean(values[:start + 1])
    for i in range(start + 1, len(values)):
        if np.isnan(values[i]):
            out[i] = out[i - 1]
        else:
            out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out

def detect_pivots(highs, lows, left, right):
    n = len(highs)
    ph_out = np.full(n, np.nan)
    pl_out = np.full(n, np.nan)
    for i in range(left, n - right):
        if highs[i] >= max(highs[i - left : i + right + 1]):
            ph_out[i + right] = highs[i]
        if lows[i] <= min(lows[i - left : i + right + 1]):
            pl_out[i + right] = lows[i]
    return ph_out, pl_out

# ── Strategy Implementations ───────────────────────────────

def baseline(df, left=LEFT, right=RIGHT, rr=RR):
    return _pivot_core(df, left, right, rr)

def ema_trend(df, left=LEFT, right=RIGHT, rr=RR):
    closes = df["<CLOSE>"].values
    ema200 = ema(closes, 200)
    return _pivot_core(df, left, right, rr,
                       trend_fn=lambda i: closes[i],
                       trend_ref=lambda i: ema200[i])

def ema_adx(df, left=LEFT, right=RIGHT, rr=RR):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    ema200 = ema(c, 200)
    adx_vals = adx(h, l, c, 14)
    return _pivot_core(df, left, right, rr,
                       trend_fn=lambda i: c[i],
                       trend_ref=lambda i: ema200[i],
                       adx_fn=lambda i: adx_vals[i])

def ema_vol_entry(df, left=LEFT, right=RIGHT, rr=RR):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    ema200 = ema(c, 200)
    atr14 = aTR(h, l, c, 14)
    def vol_filter(i):
        bar_range = h[i] - l[i]
        return not np.isnan(atr14[i]) and atr14[i] > 0 and bar_range > 1.0 * atr14[i]
    return _pivot_core(df, left, right, rr,
                       trend_fn=lambda i: c[i],
                       trend_ref=lambda i: ema200[i],
                       vol_fn=vol_filter)

def ema_atr_stop(df, left=LEFT, right=RIGHT, rr=RR):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    ema200 = ema(c, 200)
    atr14 = aTR(h, l, c, 14)
    atr_mult = 1.5
    return _pivot_core(df, left, right, rr,
                       trend_fn=lambda i: c[i],
                       trend_ref=lambda i: ema200[i],
                       atr_fn=lambda i: atr14[i],
                       atr_mult=atr_mult,
                       use_atr_sl=True)

def ema_partial(df, left=LEFT, right=RIGHT, rr=RR):
    """50% partial take at 1:1 RR, rest to 1:3"""
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    ema200 = ema(c, 200)
    n = len(df)
    ph, pl = detect_pivots(h, l, left, right)

    last_ph = np.nan; last_pl = np.nan
    last_ent_ph = np.nan; last_ent_pl = np.nan
    trades = []
    pos = None  # (type, entry, sl, tp2, entry_i, partial_hit)

    for i in range(n):
        if not np.isnan(ph[i]): last_ph = ph[i]
        if not np.isnan(pl[i]): last_pl = pl[i]

        if pos:
            ptype, entry, sl, tp2, ei, partial = pos
            if ptype == "long":
                if l[i] <= sl:
                    if partial:
                        ret = (0.5 * (entry + (entry-sl)) + 0.5 * sl - entry) / entry
                        trades.append(Trade(ei, i, "long", entry, sl, sl, tp2, "SL-partial"))
                    else:
                        trades.append(Trade(ei, i, "long", entry, sl, sl, tp2, "SL"))
                    pos = None
                elif h[i] >= tp2:
                    if partial:
                        ret = (0.5 * (entry + (entry-sl)) + 0.5 * tp2 - entry) / entry
                        trades.append(Trade(ei, i, "long", entry, tp2, sl, tp2, "TP2-partial"))
                    else:
                        trades.append(Trade(ei, i, "long", entry, tp2, sl, tp2, "TP-full"))
                    pos = None
                elif not partial and h[i] >= (entry + (entry - sl)):
                    partial = True
            else:
                if h[i] >= sl:
                    if partial:
                        trades.append(Trade(ei, i, "short", entry, sl, sl, tp2, "SL-partial"))
                    else:
                        trades.append(Trade(ei, i, "short", entry, sl, sl, tp2, "SL"))
                    pos = None
                elif l[i] <= tp2:
                    if partial:
                        trades.append(Trade(ei, i, "short", entry, tp2, sl, tp2, "TP2-partial"))
                    else:
                        trades.append(Trade(ei, i, "short", entry, tp2, sl, tp2, "TP-full"))
                    pos = None
                elif not partial and l[i] <= (entry - (sl - entry)):
                    partial = True
        else:
            # long
            if (not np.isnan(last_ph) and c[i] > last_ph and last_ph != last_ent_ph and
                not np.isnan(ema200[i]) and c[i] > ema200[i]):
                sl_val = last_pl if not np.isnan(last_pl) and last_pl < c[i] else c[i] * 0.99
                if c[i] > sl_val:
                    tp2_val = c[i] + rr * (c[i] - sl_val)
                    pos = ("long", c[i], sl_val, tp2_val, i, False)
                    last_ent_ph = last_ph
            # short
            if (not np.isnan(last_pl) and c[i] < last_pl and last_pl != last_ent_pl and
                not np.isnan(ema200[i]) and c[i] < ema200[i]):
                sl_val = last_ph if not np.isnan(last_ph) and last_ph > c[i] else c[i] * 1.01
                if c[i] < sl_val:
                    tp2_val = c[i] - rr * (sl_val - c[i])
                    pos = ("short", c[i], sl_val, tp2_val, i, False)
                    last_ent_pl = last_pl
    return trades

def ema_sizing(df, left=LEFT, right=RIGHT, rr=RR):
    """Scale position size inversely with ATR (calmer → bigger)"""
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    ema200 = ema(c, 200)
    atr14 = aTR(h, l, c, 14)
    trades = _pivot_core(df, left, right, rr,
                         trend_fn=lambda i: c[i],
                         trend_ref=lambda i: ema200[i])
    # Assign size: 1 / ATR, normalized so avg size = 1
    if trades:
        atr_values = []
        for t in trades:
            v = atr14[t.entry_idx] if not np.isnan(atr14[t.entry_idx]) and atr14[t.entry_idx] > 0 else np.nan
            atr_values.append(v)
        mean_atr = np.nanmean(atr_values)
        for t, av in zip(trades, atr_values):
            if not np.isnan(av) and mean_atr > 0:
                t.size = mean_atr / av
            else:
                t.size = 1.0
    return trades


# ── Core engine (shared by most strategies) ─────────────────

def _pivot_core(df, left, right, rr,
                trend_fn=None, trend_ref=None,
                adx_fn=None, vol_fn=None,
                atr_fn=None, atr_mult=1.5, use_atr_sl=False):
    h, l, c = df["<HIGH>"].values, df["<LOW>"].values, df["<CLOSE>"].values
    n = len(df)
    ph, pl = detect_pivots(h, l, left, right)

    last_ph = np.nan; last_pl = np.nan
    last_ent_ph = np.nan; last_ent_pl = np.nan
    trades = []
    pos = None

    for i in range(n):
        if not np.isnan(ph[i]): last_ph = ph[i]
        if not np.isnan(pl[i]): last_pl = pl[i]

        if pos:
            ptype, entry, sl, tp, ei = pos
            if ptype == "long":
                if l[i] <= sl:
                    trades.append(Trade(ei, i, "long", entry, sl, sl, tp, "SL"))
                    pos = None
                elif h[i] >= tp:
                    trades.append(Trade(ei, i, "long", entry, tp, sl, tp, "TP"))
                    pos = None
            else:
                if h[i] >= sl:
                    trades.append(Trade(ei, i, "short", entry, sl, sl, tp, "SL"))
                    pos = None
                elif l[i] <= tp:
                    trades.append(Trade(ei, i, "short", entry, tp, sl, tp, "TP"))
                    pos = None
        else:
            # Long check
            if (not np.isnan(last_ph) and c[i] > last_ph and last_ph != last_ent_ph):

                if trend_fn is not None and trend_ref is not None:
                    ref = trend_ref(i)
                    val = trend_fn(i)
                    if np.isnan(ref) or np.isnan(val) or val <= ref:
                        continue  # skip — against trend

                if adx_fn is not None:
                    a = adx_fn(i)
                    if np.isnan(a) or a <= 20:
                        continue

                if vol_fn is not None and not vol_fn(i):
                    continue

                if use_atr_sl and atr_fn is not None:
                    atr_v = atr_fn(i)
                    if np.isnan(atr_v) or atr_v <= 0:
                        continue
                    sl_val = c[i] - atr_mult * atr_v
                else:
                    sl_val = last_pl if not np.isnan(last_pl) and last_pl < c[i] else c[i] * 0.99

                if c[i] > sl_val:
                    tp_val = c[i] + rr * (c[i] - sl_val)
                    pos = ("long", c[i], sl_val, tp_val, i)
                    last_ent_ph = last_ph

            # Short check (use separate if, not elif, so both can be evaluated)
            if (not np.isnan(last_pl) and c[i] < last_pl and last_pl != last_ent_pl):

                if trend_fn is not None and trend_ref is not None:
                    ref = trend_ref(i)
                    val = trend_fn(i)
                    if np.isnan(ref) or np.isnan(val) or val >= ref:
                        continue

                if adx_fn is not None:
                    a = adx_fn(i)
                    if np.isnan(a) or a <= 20:
                        continue

                if vol_fn is not None and not vol_fn(i):
                    continue

                if use_atr_sl and atr_fn is not None:
                    atr_v = atr_fn(i)
                    if np.isnan(atr_v) or atr_v <= 0:
                        continue
                    sl_val = c[i] + atr_mult * atr_v
                else:
                    sl_val = last_ph if not np.isnan(last_ph) and last_ph > c[i] else c[i] * 1.01

                if c[i] < sl_val:
                    tp_val = c[i] - rr * (sl_val - c[i])
                    pos = ("short", c[i], sl_val, tp_val, i)
                    last_ent_pl = last_pl

    return trades


# ── Metrics ─────────────────────────────────────────────────

def compute_metrics(trades):
    if not trades:
        return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0,
                "total_return_pct": 0, "avg_win_pct": 0, "avg_loss_pct": 0,
                "profit_factor": 0, "max_dd": 0, "avg_ret": 0, "best": 0, "worst": 0}

    equity = [0.0]
    wins = []; losses = []
    rets = []

    for t in trades:
        raw_ret = (t.exit_price - t.entry) / t.entry * 100
        if t.direction == "short":
            raw_ret = -raw_ret
        ret = raw_ret * t.size
        rets.append(ret)
        equity.append(equity[-1] + ret)
        if ret > 0:
            wins.append(ret)
        else:
            losses.append(ret)

    equity_arr = np.array(equity[1:])
    peak = np.maximum.accumulate(equity_arr)
    dd = peak - equity_arr
    max_dd = np.max(dd) if len(dd) > 0 else 0

    total_ret = equity_arr[-1] if len(equity_arr) > 0 else 0
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    total_wins = sum(wins) if wins else 0
    total_losses = abs(sum(losses)) if losses else 0
    pf = total_wins / total_losses if total_losses > 0 else float("inf")

    return {"total": len(trades), "wins": len(wins), "losses": len(losses),
            "win_rate": win_rate, "total_return_pct": total_ret,
            "avg_win_pct": avg_win, "avg_loss_pct": avg_loss,
            "profit_factor": pf, "max_dd": max_dd,
            "avg_ret": np.mean(rets) if rets else 0,
            "best": max(rets) if rets else 0, "worst": min(rets) if rets else 0}


# ── Strategy registry ──────────────────────────────────────

STRATEGIES = {
    "1-Baseline":      lambda df: baseline(df),
    "2-EMATrend":      lambda df: ema_trend(df),
    "3-EMA+ADX":       lambda df: ema_adx(df),
    "4-EMA+VolEntry":  lambda df: ema_vol_entry(df),
    "5-EMA+ATRStop":   lambda df: ema_atr_stop(df),
    "6-EMA+Partial":   lambda df: ema_partial(df),
    "7-EMA+Sizing":    lambda df: ema_sizing(df),
}

STRATEGIES_SHORT = {
    "1-Baseline":      "Base",
    "2-EMATrend":      "EMA",
    "3-EMA+ADX":       "EMA+ADX",
    "4-EMA+VolEntry":  "EMA+Vol",
    "5-EMA+ATRStop":   "EMA+ATR",
    "6-EMA+Partial":   "EMA+Pt",
    "7-EMA+Sizing":    "EMA+Sz",
}


# ── Main ────────────────────────────────────────────────────

def run_all():
    csv_files = sorted(glob.glob("*.csv"))
    csv_files = [f for f in csv_files if "GBP-USD" not in f]

    all_rows = []

    for f in csv_files:
        name = os.path.splitext(f)[0]
        df = pd.read_csv(f, sep="\t")
        n = len(df)
        split = int(n * 0.6)

        for sid, sfn in STRATEGIES.items():
            sname = STRATEGIES_SHORT[sid]
            try:
                # In-sample
                trades_is = sfn(df.iloc[:split])
                m_is = compute_metrics(trades_is)
                # Out-of-sample
                trades_oos = sfn(df.iloc[split:])
                m_oos = compute_metrics(trades_oos)

                all_rows.append({
                    "pair": name, "strategy": sid, "sname": sname,
                    "IS_trades": m_is["total"], "IS_ret": m_is["total_return_pct"],
                    "IS_winr": m_is["win_rate"], "IS_PF": m_is["profit_factor"],
                    "IS_DD": m_is["max_dd"],
                    "OOS_trades": m_oos["total"], "OOS_ret": m_oos["total_return_pct"],
                    "OOS_winr": m_oos["win_rate"], "OOS_PF": m_oos["profit_factor"],
                    "OOS_DD": m_oos["max_dd"],
                    "OOS_retDD": m_oos["total_return_pct"] / m_oos["max_dd"] if m_oos["max_dd"] > 0 else 0,
                })
            except Exception as e:
                all_rows.append({
                    "pair": name, "strategy": sid, "sname": sname,
                    "IS_trades": 0, "IS_ret": 0, "IS_winr": 0, "IS_PF": 0, "IS_DD": 0,
                    "OOS_trades": 0, "OOS_ret": 0, "OOS_winr": 0, "OOS_PF": 0, "OOS_DD": 0,
                    "OOS_retDD": 0, "error": str(e),
                })

    results = pd.DataFrame(all_rows)

    # Print per-pair, per-strategy results
    print(f"\n{'='*110}")
    print(f"  {'Pair':<20} {'Strat':<10} {'IS Trades':<10} {'IS Ret%':<9} {'IS DD%':<8} {'IS WR%':<7} {'IS PF':<7} | {'OOS Trades':<11} {'OOS Ret%':<10} {'OOS DD%':<9} {'OOS WR%':<8} {'OOS PF':<7} {'OOS R/D':<8}")
    print(f"{'='*110}")
    for pair in sorted(results["pair"].unique()):
        sub = results[results["pair"] == pair].sort_values("strategy")
        first = True
        for _, r in sub.iterrows():
            label = pair if first else ""
            first = False
            print(f"  {label:<20} {r['sname']:<10} {r['IS_trades']:<10} {r['IS_ret']:<+9.2f} {r['IS_DD']:<8.2f} {r['IS_winr']:<7.1f} {r['IS_PF']:<7.2f} | {r['OOS_trades']:<11} {r['OOS_ret']:<+10.2f} {r['OOS_DD']:<9.2f} {r['OOS_winr']:<8.1f} {r['OOS_PF']:<7.2f} {r['OOS_retDD']:<+8.2f}")

    # Summary across all pairs
    print(f"\n{'='*110}")
    print(f"  {'#':<2} {'Strategy':<15} {'IS Ret%':<9} {'IS DD%':<9} {'OOS Ret%':<10} {'OOS DD%':<9} {'OOS WR%':<8} {'OOS PF':<7} {'OOS R/D':<8} {'OOS WinCnt':<10}")
    print(f"{'='*110}")

    strat_order = sorted(results["strategy"].unique())
    for sid in strat_order:
        sub = results[results["strategy"] == sid]
        sname = STRATEGIES_SHORT[sid]
        is_r = sub["IS_ret"].mean()
        is_d = sub["IS_DD"].mean()
        oos_r = sub["OOS_ret"].mean()
        oos_d = sub["OOS_DD"].mean()
        oos_w = sub["OOS_winr"].mean()
        oos_p = sub["OOS_PF"].mean()
        oos_rd = sub["OOS_retDD"].mean()
        oos_wincnt = (sub["OOS_ret"] > 0).sum()
        print(f"  {int(sid[0]):<2} {sname:<15} {is_r:<+9.2f} {is_d:<9.2f} {oos_r:<+10.2f} {oos_d:<9.2f} {oos_w:<8.1f} {oos_p:<7.2f} {oos_rd:<+8.2f} {oos_wincnt}/{len(sub)}")

    # Best strategy (highest avg OOS return / DD)
    print(f"\n{'─'*60}")
    best_idx = results.groupby("strategy")["OOS_retDD"].mean().idxmax()
    best_name = STRATEGIES_SHORT[best_idx]
    best_ret = results[results["strategy"] == best_idx]["OOS_ret"].mean()
    best_dd = results[results["strategy"] == best_idx]["OOS_DD"].mean()
    best_retdd = results[results["strategy"] == best_idx]["OOS_retDD"].mean()
    print(f"  BEST: {best_name}  |  OOS Avg Ret: {best_ret:+.2f}%  |  OOS Avg DD: {best_dd:.2f}%  |  OOS R/D: {best_retdd:+.2f}")

    # Check OOS wins (how many pairs profitable OOS)
    print(f"\n{'─'*60}")
    for sid in strat_order:
        sub = results[results["strategy"] == sid]
        wins = (sub["OOS_ret"] > 0).sum()
        total = len(sub)
        print(f"  {STRATEGIES_SHORT[sid]:<15}  OOS profitable pairs: {wins}/{total}")


if __name__ == "__main__":
    run_all()
