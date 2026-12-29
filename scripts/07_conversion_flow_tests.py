"""Conversion-flow (H6) and level regressions (Table 7)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import os, json, numpy as np, pandas as pd, statsmodels.api as sm
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
S = pd.read_csv('results/main/smoothed_states_w.csv', parse_dates=['date'])
P = pd.read_csv('results/main/shareholding_panel_5firms.csv', parse_dates=['quarter_end'])
P = P[~((P.adr == 'IBN') & (P.quarter_end == '2026-03-31'))]            # filing that records no depositary shares
S['q'] = S.date + pd.offsets.QuarterEnd(0)
Q = S.groupby(['adr', 'q']).agg(mu_end=('mu', 'last'), mu_mean=('mu', 'mean'), prem_mean=('q' if False else 'mu', 'size')).reset_index().rename(columns={'q': 'quarter_end'})
Q = Q.drop(columns='prem_mean'); Q[['mu_end', 'mu_mean']] *= 100
M = P.merge(Q, on=['adr', 'quarter_end'], how='inner').sort_values(['adr', 'quarter_end'])
M['d_dr'] = M.groupby('adr').dr_pct.diff().shift(-1)                      # change in ADR share over the NEXT quarter
M['merger'] = (M.adr == 'HDB') & (M.quarter_end == '2023-06-30')           # HDFC merger changes the share base in 2023Q3
M['mu_pos'] = M.mu_end.clip(lower=0); M['mu_neg'] = M.mu_end.clip(upper=0)
print('panel rows', len(M), M.groupby('adr').size().to_dict())
RES = {}
def fe_reg(df, y, xs, label):
    X = pd.concat([df[xs], pd.get_dummies(df.adr, drop_first=True, dtype=float)], axis=1); X = sm.add_constant(X)
    tq = pd.factorize(df.quarter_end)[0]
    r = sm.OLS(df[y], X).fit(cov_type='hac-groupsum', cov_kwds={'time': tq, 'maxlags': 4})
    RES[label] = {x: dict(coef=float(r.params[x]), t=float(r.tvalues[x]), p=float(r.pvalues[x])) for x in xs}; RES[label]['n'] = int(r.nobs); RES[label]['r2'] = float(r.rsquared)
    print(label, {x: (round(r.params[x], 3), round(r.tvalues[x], 2)) for x in xs}, 'n', int(r.nobs))
# (1) level: is the slow premium higher when the ADR share of equity is smaller?
d1 = M[~M.merger]
fe_reg(d1, 'mu_end', ['dr_pct'], 'level_FE')
# (2) flows: do holders convert in the direction the premium implies, and asymmetrically?
d2 = M[~M.merger & M.d_dr.notna() & ~((M.adr == 'IBN') & (M.quarter_end == '2025-12-31'))]
fe_reg(d2, 'd_dr', ['mu_end'], 'flow_FE')
fe_reg(d2, 'd_dr', ['mu_pos', 'mu_neg'], 'flow_asym_FE')
# per-firm time series of the flow regression (Newey-West)
for a, g in d2.groupby('adr'):
    if g.mu_end.std() < 1e-8:  # constant slow premium (RDY): slope not identified
        RES[f'flow_{a}'] = dict(coef=None, t=None, n=int(len(g)), mean_mu=float(g.mu_end.mean()), mean_ddr=float(g.d_dr.mean()), note='slow premium constant; slope not identified')
        print(a, 'flow coef not identified (constant slow premium)'); continue
    r = sm.OLS(g.d_dr, sm.add_constant(g[['mu_end']])).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    RES[f'flow_{a}'] = dict(coef=float(r.params['mu_end']), t=float(r.tvalues['mu_end']), n=int(r.nobs), mean_mu=float(g.mu_end.mean()), mean_ddr=float(g.d_dr.mean()))
    print(a, 'flow coef', round(r.params['mu_end'], 3), 't', round(r.tvalues['mu_end'], 2), 'n', int(r.nobs), '| mean mu', round(g.mu_end.mean(), 2), 'mean d_dr', round(g.d_dr.mean(), 3))
# cross-section of firm means
C = M.groupby('adr').agg(mu=('mu_end', 'mean'), dr=('dr_pct', 'mean'), ddr=('d_dr', 'mean')).round(3); print(C)
RES['firm_means'] = C.to_dict()
json.dump(RES, open('results/main/receipt_supply_tests.json', 'w'), indent=1, default=float)
M.to_csv('results/main/receipt_supply_panel.csv', index=False)
