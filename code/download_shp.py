# download_shp.py -- downloads NSE shareholding XBRL filings for INFY, WIPRO and DRREDDY into data/xbrl_cache/
# Run it from the QDR2027 folder:  python download_shp.py   (or paste into a Jupyter cell and run)
# It only downloads; the parsing is done afterwards with parse_shp.py.
import os, time, glob, urllib.request
import pandas as pd

os.makedirs('data/xbrl_cache', exist_ok=True)
HDR = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)', 'Accept': 'application/xml,text/xml,*/*'}

def fetch(url):
    fn = os.path.join('data/xbrl_cache', url.rstrip('/').split('/')[-1])
    if os.path.exists(fn) and os.path.getsize(fn) > 1000:
        return 'cached'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=30) as r:
                content = r.read()
            if b'<' in content[:200]:
                open(fn, 'wb').write(content)
                return 'ok'
        except Exception as e:
            print('  retry', attempt + 1, fn, e)
        time.sleep(2 + 2*attempt)
    return 'failed'

counts = {}
for sym in ['INFY', 'WIPRO', 'DRREDDY']:
    files = glob.glob(f'data/shareholding/CF-Shareholding-Pattern-equities-{sym}-*.csv')
    if not files:
        print('index file missing for', sym); continue
    idx = pd.read_csv(files[0], encoding='utf-8-sig')
    idx.columns = [c.strip().strip('"') for c in idx.columns]
    idx['qdate'] = pd.to_datetime(idx['AS ON DATE'], format='%d-%b-%Y')
    idx = idx[idx['qdate'] == idx['qdate'] + pd.offsets.QuarterEnd(0)].drop_duplicates('qdate', keep='first')
    for _, r in idx.iterrows():
        url = str(r['ACTION'])
        if not url.startswith('http') or url.rstrip('/').endswith('/-'):
            continue
        res = fetch(url); counts[(sym, res)] = counts.get((sym, res), 0) + 1
        time.sleep(0.7)
    print(sym, 'finished', flush=True)
print('summary (company, result): count')
for k, v in sorted(counts.items()):
    print(' ', k, v)
