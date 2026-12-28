"""Flow asymmetry with the real-time (filtered) slow premium (Table 7)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, json, numpy as np, pandas as pd, statsmodels.api as sm
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
S = pd.read_csv('results_v7/smoothed_states_w.csv', parse_dates=['date'])
S['quarter_end'] = S.date + pd.offsets.QuarterEnd(0)
F = S.groupby(['adr', 'quarter_end']).mu_filt.last().mul(100).rename('mu_filt').reset_index()
M = pd.read_csv('results_v7/receipt_supply_panel.csv', parse_dates=['quarter_end']).merge(F, on=['adr', 'quarter_end'])
M = M[~M.merger.astype(bool) & M.d_dr.notna() & ~((M.adr == 'IBN') & (M.quarter_end == '2025-12-31'))]
M = M[M.quarter_end >= '2015-01-01']          # filtered state is diffuse at the start; the panel begins in 2018 anyway
M['pos'] = M.mu_filt.clip(lower=0); M['neg'] = M.mu_filt.clip(upper=0)
X = sm.add_constant(pd.concat([M[['pos', 'neg']], pd.get_dummies(M.adr, drop_first=True, dtype=float)], axis=1))
r = sm.OLS(M.d_dr, X).fit(cov_type='hac-groupsum', cov_kwds={'time': pd.factorize(M.quarter_end)[0], 'maxlags': 4})
out = dict(n=int(r.nobs), pos=float(r.params['pos']), t_pos=float(r.tvalues['pos']), neg=float(r.params['neg']), t_neg=float(r.tvalues['neg']))
print({k: round(v, 3) for k, v in out.items()})
print('corr smoothed vs filtered quarter-end mu:', round(np.corrcoef(M.mu_end, M.mu_filt)[0, 1], 3))
json.dump(out, open('results_v7/receipt_supply_filtered.json', 'w'), indent=1)
