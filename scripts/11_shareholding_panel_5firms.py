"""Download and parse NSE shareholding filings for five firms into a quarterly ADR-share panel

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, glob, json, time, pandas as pd, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
nb = json.load(open('QRD2027_ADR_pipeline_v6.ipynb', encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__', 'os': os, 'time': time, 'pd': pd, 'np': np}
exec(cells[10].split('index_files =')[0], G)
exec(open('parse_shp.py', encoding='utf-8').read(), G)
MAP = {'HDFCBANK': 'HDB', 'ICICIBANK': 'IBN', 'INFY': 'INFY', 'WIPRO': 'WIT', 'DRREDDY': 'RDY'}
rows, fails = [], []
for f in sorted(glob.glob('CF-Shareholding-Pattern-equities-*.csv')):
    sym = f.split('equities-')[1].split('-01-01')[0]; adr = MAP[sym]
    idx = pd.read_csv(f, encoding='utf-8-sig'); idx.columns = [c.strip().strip('"') for c in idx.columns]
    idx['qdate'] = pd.to_datetime(idx['AS ON DATE'], format='%d-%b-%Y')
    idx = idx[idx['qdate'] == idx['qdate'] + pd.offsets.QuarterEnd(0)].drop_duplicates('qdate', keep='first')
    for _, r in idx.iterrows():
        url = str(r['ACTION'])
        if not url.startswith('http') or url.rstrip('/').endswith('/-'): continue
        x = G['_fetch_xbrl'](url)
        if x is None: fails.append((adr, str(r['qdate'].date()))); continue
        try:
            rec = G['parse'](x); rec.update(adr=adr, quarter_end=r['qdate'].date(), file=url.split('/')[-1]); rows.append(rec)
        except Exception as e: fails.append((adr, str(r['qdate'].date()), str(e)[:60]))
    print(adr, 'done', flush=True)
P = pd.DataFrame(rows).sort_values(['adr', 'quarter_end'])
P.to_csv('results_v7/shareholding_panel_5firms.csv', index=False)
pd.set_option('display.width', 220)
print(P.groupby('adr').agg(n=('dr_pct', 'size'), first=('quarter_end', 'min'), last=('quarter_end', 'max'), dr_min=('dr_pct', 'min'), dr_max=('dr_pct', 'max'),
                           fpi_mean=('fpi_pct', 'mean')).round(2))
print('failures:', fails)
print(P[P.adr.isin(['INFY', 'WIT', 'RDY'])][['adr', 'quarter_end', 'dr_pct', 'fpi_pct', 'foreign_total_pct']].round(2).to_string(index=False))
