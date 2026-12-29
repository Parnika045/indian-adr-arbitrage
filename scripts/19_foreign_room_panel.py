"""Quarterly foreign-holding panel for HDFC Bank and ICICI Bank from NSE filings

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, sys, pandas as pd, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
exec(open('code/parse_shp.py', encoding='utf-8').read())
fr = pd.read_csv('data/shareholding/foreign_room.csv')
fr['file'] = fr.source.str.rstrip('/').str.split('/').str[-1]
rows = []
for _, r in fr.iterrows():
    p = os.path.join('data/xbrl_cache', r.file)
    if not os.path.exists(p): print('missing', r.file); continue
    rec = parse(open(p, 'rb').read()); rec.update(company=r.company, quarter_end=r.quarter_end, file=r.file); rows.append(rec)
P = pd.DataFrame(rows).sort_values(['company', 'quarter_end'])
P['room_pct'] = 74 - P.foreign_total_pct            # aggregate foreign-investment limit of 74% for both banks
P['shares_bn'] = P.total_shares/1e9
os.makedirs('results/main', exist_ok=True); P.to_csv('results/main/foreign_holdings_panel.csv', index=False)
pd.set_option('display.width', 220)
print(P[['company', 'quarter_end', 'report_date', 'shares_bn', 'fpi_pct', 'dr_pct', 'nri_pct', 'foreign_total_pct', 'room_pct', 'used_raw']].round(2).to_string(index=False))
print('rows', len(P), 'with total shares', P.total_shares.notna().sum())
