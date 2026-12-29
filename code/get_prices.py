"""Get the daily price file used in the paper, and check it against the original pull.

Yahoo Finance's terms do not allow us to redistribute its data, so the price file
(data/adr_history_raw.csv) is not in this repository. This module downloads it with the
exact query used for the paper, then compares it with data/adr_history_fingerprint.json,
which records the SHA-256 hash and summary statistics of the original file
(pulled on 24 December 2026 with yfinance 1.2.0).

Yahoo revises its history from time to time (dividend and split adjustments, late
corrections). If the check reports differences, they come from the data, not the code.

Use from the repository root:
    python code/get_prices.py          # download if missing, then check
or from Python:
    exec(open('code/get_prices.py', encoding='utf-8').read())
    raw = ensure_prices()
"""
import hashlib, json, os
import pandas as pd

PRICE_FILE = 'data/adr_history_raw.csv'
FINGERPRINT_FILE = 'data/adr_history_fingerprint.json'

# Exact query of the original pull
ADR_TICKERS = ['INFY', 'WIT', 'HDB', 'IBN', 'RDY']
NSE_TICKERS = ['INFY.NS', 'WIPRO.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'DRREDDY.NS']
FX_TICKER = 'INR=X'
CONTROL_TICKERS = ['^NSEI', '^GSPC', '^VIX', '^INDIAVIX', 'DX-Y.NYB']
START, END = '2014-01-01', '2026-12-24'      # END is exclusive: last day is 23 Dec 2026
FIELDS = ['Open', 'Close', 'Adj Close', 'Volume', 'Stock Splits', 'Dividends']


def download_prices(path=PRICE_FILE):
    import yfinance as yf
    tickers = ADR_TICKERS + NSE_TICKERS + [FX_TICKER] + CONTROL_TICKERS
    df = yf.download(tickers, start=START, end=END, auto_adjust=False, actions=True,
                     group_by='column', progress=True)
    closes = df['Close'] if 'Close' in df.columns.get_level_values(0) else pd.DataFrame()
    missing = [t for t in tickers if t not in closes.columns or closes[t].dropna().empty]
    if missing:   # write nothing, so a failed download is never mistaken for data
        raise RuntimeError('Yahoo Finance returned no prices for: ' + ', '.join(missing)
                           + '. Check the internet connection (or proxy) and run again.')
    parts = []
    for field in FIELDS:
        if field in df.columns.get_level_values(0):
            sub = df[field].copy()
            sub.columns = [f'{c}|{field}' for c in sub.columns]
            parts.append(sub)
    raw = pd.concat(parts, axis=1)
    raw.index.name = 'date'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw.to_csv(path)


def fingerprint(path=PRICE_FILE):
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    fp = {'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(),
          'rows': int(raw.shape[0]), 'columns': int(raw.shape[1]),
          'first_date': str(raw.index.min().date()), 'last_date': str(raw.index.max().date()),
          'series': {}}
    for s in ADR_TICKERS + NSE_TICKERS + [FX_TICKER]:
        c = raw[f'{s}|Close'].dropna()
        fp['series'][s] = {'n': int(c.size), 'first': str(c.index.min().date()),
                           'last': str(c.index.max().date()),
                           'mean': round(float(c.mean()), 6), 'min': round(float(c.min()), 6),
                           'max': round(float(c.max()), 6), 'sum': round(float(c.sum()), 4)}
    return fp


def check_prices(path=PRICE_FILE, reference=FINGERPRINT_FILE, rel_tol=1e-6):
    ref = json.load(open(reference, encoding='utf-8'))
    now = fingerprint(path)
    if now['sha256'] == ref['sha256']:
        print('Price file identical to the original pull (SHA-256 matches).')
        return True
    print('Price file differs from the original pull (SHA-256 does not match).')
    changed = False
    for k in ('rows', 'columns', 'first_date', 'last_date'):
        if now[k] != ref[k]:
            print(f'  {k}: original {ref[k]}, now {now[k]}'); changed = True
    for s, r in ref['series'].items():
        n = now['series'].get(s)
        if n is None:
            print(f'  {s}: missing from the new file'); changed = True
            continue
        diffs = [f'{k} {r[k]} -> {n[k]}' for k in r
                 if (r[k] != n[k] if k in ('n', 'first', 'last')
                     else abs(n[k] - r[k]) > rel_tol * max(1.0, abs(r[k])))]
        if diffs:
            print(f'  {s} close: ' + '; '.join(diffs)); changed = True
    if changed:
        print('Results may differ slightly from the paper because Yahoo revised its data.')
    else:
        print('All price series match the original summary statistics; only the file layout differs.')
    return not changed


def ensure_prices(path=PRICE_FILE):
    if not os.path.exists(path):
        print(f'{path} not found: downloading from Yahoo Finance ...')
        download_prices(path)
    if os.path.exists(FINGERPRINT_FILE):
        check_prices(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


if __name__ == '__main__':
    ensure_prices()
