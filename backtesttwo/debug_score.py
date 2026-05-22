import pandas as pd
import numpy as np
import os

DATA_DIR = '/Users/admin/Desktop/Ezekielwin/backtesttwo'

def load_m15_csv(path):
    raw = pd.read_csv(path, sep='\t', dtype=str)
    raw.columns = [c.strip('<>') for c in raw.columns]
    raw['Datetime'] = pd.to_datetime(raw['DATE'] + ' ' + raw['TIME'], format='%Y.%m.%d %H:%M:%S')
    df = pd.DataFrame()
    df['Date'] = raw['Datetime']
    for col in ['OPEN', 'HIGH', 'LOW', 'CLOSE']:
        df[col.capitalize()] = raw[col].astype(float)
    df['Price'] = df['Close']
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def sma(series, period):
    return pd.Series(series).rolling(period).mean().values

def bollinger_bands(price, period=20, std_dev=2):
    mid = sma(price, period)
    std = pd.Series(price).rolling(period).std(ddof=0).values
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower

df = load_m15_csv(os.path.join(DATA_DIR, 'EURUSDm_M15_202401012200_202605010000.csv'))
p = df['Price'].values
print(f"Loaded {len(p)} bars")

upper, mid, lower = bollinger_bands(p, 96, 2)
signal = np.zeros(len(p))
for i in range(96, len(p)):
    if p[i] < lower[i]: signal[i] = 1
    elif p[i] > upper[i]: signal[i] = -1

trades_count = 0
in_pos = 0
total_win = 0.0
total_loss = 0.0
win_n = 0
loss_n = 0
entry_price = 0
for i in range(len(p)):
    sig = signal[i]
    if sig != in_pos:
        if in_pos == 0 and sig != 0:
            entry_price = p[i]
            in_pos = sig
            trades_count += 1
        else:
            pnl = (p[i] - entry_price) / entry_price * 100 * (1 if in_pos > 0 else -1)
            if pnl > 0:
                total_win += pnl; win_n += 1
            else:
                total_loss += abs(pnl); loss_n += 1
            in_pos = 0

pos = np.zeros(len(p))
pos[1:] = signal[:-1]
ret = np.diff(p, prepend=p[0]) / p[0] * pos
ret[0] = 0
eq = 10000 * np.cumprod(1 + ret)
peak = np.maximum.accumulate(eq)
dd = (eq - peak) / peak * 100

ann = (eq[-1]/10000) ** (365/len(p)) - 1
ann_pct = ann * 100
max_dd = np.min(dd)
calmar = ann_pct / abs(max_dd) if max_dd != 0 else 0
pf = total_win / total_loss if total_loss > 0 else 999

print(f"Ann={ann_pct:.4f}%, DD={max_dd:.4f}%, Calmar={calmar:.6f}")
print(f"Trades={trades_count}, Win%={win_n/(win_n+loss_n)*100:.1f}%, PF={pf:.4f}")
print(f"Score = {calmar:.6f} * log10({trades_count}) * sqrt({pf}/3)")
if calmar > 0:
    s = calmar * np.log10(max(trades_count, 10)) * np.sqrt(min(pf, 3.0) / 3.0)
    print(f"       = {calmar:.6f} * {np.log10(max(trades_count,10)):.4f} * {np.sqrt(min(pf,3.0)/3.0):.4f}")
    print(f"       = {s:.6f}")
else:
    print(f"Score = 0 (calmar <= 0: {calmar})")
