import requests
import pandas as pd
import time
from datetime import datetime, timedelta
import os

def fetch_binance_klines(symbol, interval, start_str, end_str=None):
    """Fetch klines from Binance API, paginating through 1000-candle pages."""
    start_ts = int(datetime.strptime(start_str, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(end_str, '%Y-%m-%d').timestamp() * 1000) if end_str else int(time.time() * 1000)

    all_candles = []
    current_start = start_ts

    while current_start < end_ts:
        url = 'https://api.binance.com/api/v3/klines'
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_start,
            'endTime': end_ts,
            'limit': 1000
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            candles = resp.json()
            if not candles:
                break
            all_candles.extend(candles)
            # Next page starts after the last candle
            current_start = candles[-1][0] + 1
            time.sleep(0.2)  # rate limit
        except Exception as e:
            print(f"  Error: {e}")
            break

    if not all_candles:
        return pd.DataFrame()

    df = pd.DataFrame(all_candles, columns=[
        'timestamp', 'Open', 'High', 'Low', 'Close', 'Volume',
        'close_time', 'quote_vol', 'trades', 'taker_buy_vol', 'taker_buy_quote', 'ignore'
    ])
    df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = df[col].astype(float)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

csv1_path = '/Users/admin/Desktop/Ezekielwin/backtesttwo/Bitcoin Historical Data (1).csv'
df_daily = pd.read_csv(csv1_path)
df_daily['Date'] = pd.to_datetime(df_daily['Date'])
start_date = df_daily['Date'].min().strftime('%Y-%m-%d')
end_date = df_daily['Date'].max().strftime('%Y-%m-%d')

print(f"Daily data covers: {start_date} → {end_date}")
print(f"Intraday data will be fetched from Binance for the same period.")
print(f"This will take a while for years of 5m/15m data...")
print()

# Fetch in chunks to show progress
for interval, label in [('15m', '15min'), ('5m', '5min')]:
    out_path = f'/Users/admin/Desktop/Ezekielwin/backtesttwo/BTCUSDT_{label}.csv'
    if os.path.exists(out_path):
        print(f"{label} data already exists at {out_path}, skipping fetch.")
        continue

    print(f"Fetching {label} data from {start_date} to {end_date}...")
    df = fetch_binance_klines('BTCUSDT', interval, start_date, end_date)
    if len(df) > 0:
        df.to_csv(out_path, index=False)
        print(f"  Saved {len(df):,} candles → {out_path}")
    else:
        print(f"  Failed to fetch {label} data (check internet/Binance API)")
    print()
