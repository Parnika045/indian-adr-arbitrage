"""Flow asymmetry robustness: quarterly mean, leave-one-firm-out, contemporaneous (Table 7)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, json, numpy as np, pandas as pd, statsmodels.api as sm
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
M = pd.read_csv('results/main/receipt_supply_panel.csv', parse_dates=['quarter_end'])
M['d_dr_now'] = M.groupby('adr').dr_pct.diff()
base = M[~M.merger.astype(bool) & ~((M.adr == 'IBN') & (M.quarter_end == '2025-12-31'))].copy()
def run(df, y, mu, label):
    df = df[df[y].notna()].copy(); df['pos'] = df[mu].clip(lower=0); df['neg'] = df[mu].clip(upper=0)
    X = sm.add_constant(pd.concat([df[['pos', 'neg']], pd.get_dummies(df.adr, drop_first=True, dtype=float)], axis=1))
    r = sm.OLS(df[y], X).fit(cov_type='hac-groupsum', cov_kwds={'time': pd.factorize(df.quarter_end)[0], 'maxlags': 4})
    out = dict(n=int(r.nobs), pos=float(r.params['pos']), t_pos=float(r.tvalues['pos']), neg=float(r.params['neg']), t_neg=float(r.tvalues['neg']))
    print(f'{label:32s}', {k: round(v, 3) for k, v in out.items()}); return out
R = {}
R['baseline_end'] = run(base, 'd_dr', 'mu_end', 'baseline (quarter-end mu)')
R['quarter_mean'] = run(base, 'd_dr', 'mu_mean', 'quarter-mean mu')
R['contemporaneous'] = run(base.assign(mu_lag=base.groupby('adr').mu_end.shift(1)), 'd_dr_now', 'mu_lag', 'change this qtr on last qtr mu')
for a in ['HDB', 'IBN', 'INFY', 'RDY', 'WIT']:
    R[f'drop_{a}'] = run(base[base.adr != a], 'd_dr', 'mu_end', f'drop {a}')
# how many firm-quarters identify each slope
R['quarters_mu_negative'] = {k: int(v) for k, v in base[base.mu_end < 0].groupby('adr').size().items()}
R['quarters_mu_positive'] = {k: int(v) for k, v in base[base.mu_end > 0].groupby('adr').size().items()}
print('quarters with mu<0 by firm:', R['quarters_mu_negative'], '| mu>0:', R['quarters_mu_positive'])
json.dump(R, open('results/main/receipt_supply_robust.json', 'w'), indent=1)
