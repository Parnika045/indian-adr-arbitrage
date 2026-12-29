"""Table 2 and the descriptive numbers quoted in the text.

Table 2 (median, SD, min, max, SD of daily change, excess kurtosis; the slow-premium rows
come from results/main/jobE_main.json, written by 01_main_model.py), footnote 4 (ratio check),
the yearly median premiums (Sections 1, 2 and 7.4), the HDFC Bank premium path (Section 2),
the exchange-rate timing bound (Section 8.1), the ADR-share ranges (Section 6.6), the Wipro
premium compression (Section 7.6) and the number of shareholding filings (footnote 7).

Run from the repository root or from scripts/. Run 01, 05 and 06 first.
Writes results/main/descriptives.json.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(D)
nb = json.load(open(os.path.join(D, 'code', 'pipeline.ipynb'), encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2):
    exec(cells[i], G)
pairs, raw, PAIRS = G['pairs'], G['raw'], G['PAIRS']
E = json.load(open(os.path.join(D, 'results', 'main', 'jobE_main.json')))
R = {}

# Table 2, first rows: the daily log premium q, in per cent
R['table2'] = {}
for a, d in pairs.items():
    dq = d.q.diff().dropna()
    R['table2'][a] = dict(days=len(d), median=100*d.q.median(), sd=100*d.q.std(), min=100*d.q.min(), max=100*d.q.max(),
                          sd_daily_change=100*dq.std(), excess_kurtosis_daily_change=float(stats.kurtosis(dq)),
                          mean_slow_premium_2014_2018=E[a]['mu_mean_1418'], mean_slow_premium_2022_2026=E[a]['mu_mean_2226'],
                          variance_share_slow=E[a]['vshare_mu'], variance_share_slow_and_nse=E[a]['vshare_mu_uN'])

# Yearly median premiums (Sections 1, 2, 7.4)
R['yearly_median_premium'] = {a: {str(k.year): 100*v for k, v in d.set_index('date').q.resample('YE').median().items()}
                              for a, d in pairs.items()}

# HDFC Bank premium path (Section 2)
h = pairs['HDB'].set_index('date').q*100
R['hdb'] = dict(peak=float(h.max()), peak_date=str(h.idxmax().date()),
                median_2024=float(h['2024'].median()), median_mid_2025=float(h['2025-05':'2025-07'].median()))

# Footnote 4: implied ratio = ADR price in rupees / NSE price, 2024-2026 medians (after the correction in pipeline section 3)
R['ratio_median_2024_2026'] = {}
for a, d in pairs.items():
    s = d.set_index('date')
    implied = np.exp(s.la)*s.k/s.nse_inr                       # = ADR price x USD/INR / NSE price, ratio-corrected
    R['ratio_median_2024_2026'][a] = float(implied['2024':].median())

# Section 8.1: a full-day USD/INR timing error adds at most Var(daily FX change) to the ADR error
fx = np.log(raw[f'{G["FX"]}|Close'].dropna())
sd_fx = float(fx.diff().dropna().std())
R['fx_timing'] = dict(sd_daily_change_pct=100*sd_fx,
                      max_share_of_adr_error_variance={a: (100*sd_fx)**2/E[a]['sdA_pct']**2 for a in pairs})

# Section 7.6: Wipro premium compression, yearly median 2016 to 2022
w = R['yearly_median_premium']['WIT']
R['wipro_compression_log_points'] = dict(median_2016=w['2016'], median_2022=w['2022'], fall=w['2016'] - w['2022'])

# Section 6.6: ADR share of equity (receipt float), from the five-firm shareholding panel
P = pd.read_csv(os.path.join(D, 'results', 'main', 'shareholding_panel_5firms.csv'), parse_dates=['quarter_end'])
col = 'dr_pct' if 'dr_pct' in P.columns else [c for c in P.columns if 'dr' in c.lower() or 'depos' in c.lower()][0]
Q = P[P[col] > 0]
R['adr_share'] = {a: dict(peak=float(g[col].max()), low=float(g[col].min()),
                          peak_quarter=str(g.loc[g[col].idxmax(), 'quarter_end'].date()),
                          low_quarter=str(g.loc[g[col].idxmin(), 'quarter_end'].date()))
                  for a, g in Q.groupby('adr')}
hp = Q[(Q.adr == 'HDB') & (Q.quarter_end < '2023-07-01')]
R['adr_share']['HDB_pre_merger'] = dict(min=float(hp[col].min()), max=float(hp[col].max()))

# Footnote 7: shareholding filings used (one per firm-quarter in the panel, before dropping)
R['n_filings'] = int(len(P))

json.dump(R, open(os.path.join(D, 'results', 'main', 'descriptives.json'), 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 3)))
