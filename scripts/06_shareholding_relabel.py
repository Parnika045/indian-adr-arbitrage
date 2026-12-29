"""Re-parse the five-firm panel with the OverseasDepositories label

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, glob, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
exec(open('code/parse_shp.py', encoding='utf-8').read())
MAP = {'HDFCBANK': 'HDB', 'ICICIBANK': 'IBN', 'INFY': 'INFY', 'WIPRO': 'WIT', 'DRREDDY': 'RDY'}
rows = []
for f in sorted(glob.glob('data/shareholding/CF-Shareholding-Pattern-equities-*.csv')):
    sym = f.split('equities-')[1].split('-01-01')[0]
    if sym not in MAP: continue
    idx = pd.read_csv(f, encoding='utf-8-sig'); idx.columns = [c.strip().strip('"') for c in idx.columns]
    idx['qdate'] = pd.to_datetime(idx['AS ON DATE'], format='%d-%b-%Y')
    idx = idx[idx['qdate'] == idx['qdate'] + pd.offsets.QuarterEnd(0)].drop_duplicates('qdate', keep='first')
    for _, r in idx.iterrows():
        url = str(r['ACTION'])
        if not url.startswith('http') or url.rstrip('/').endswith('/-'): continue
        fn = os.path.join('data/xbrl_cache', url.rstrip('/').split('/')[-1])
        if not os.path.exists(fn): continue
        rec = parse(open(fn, 'rb').read()); rec.update(adr=MAP[sym], quarter_end=r['qdate'].date(), file=os.path.basename(fn)); rows.append(rec)
P = pd.DataFrame(rows).sort_values(['adr', 'quarter_end']); P.to_csv('results/main/shareholding_panel_5firms.csv', index=False)
pd.set_option('display.width', 220)
print(P.groupby('adr').agg(quarters=('dr_pct', 'size'), zeros=('dr_pct', lambda x: int((x == 0).sum())), adr_share_min=('dr_pct', 'min'), adr_share_max=('dr_pct', 'max')).round(2))
W = P.pivot(index='quarter_end', columns='adr', values='dr_pct').round(2); print(W.to_string())
