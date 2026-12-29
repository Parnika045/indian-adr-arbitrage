"""Table B.2, first ten rows: simulation checks of Propositions 1, 2 and 4, and Monte Carlo 1.

Runs pipeline sections 4b (proposition checks; P3 is also fitted there) and 13 (Monte Carlo 1:
40 samples from the clock-time model on the INFY calendar, re-estimated) of code/pipeline.ipynb.
The same numbers are quoted in Section 8.2.

Run from the repository root or from scripts/. Writes results/appendix/propositions_mc1.json.
"""
import json
import os

import numpy as np

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(D)
nb = json.load(open(os.path.join(D, 'code', 'pipeline.ipynb'), encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3, 4):
    exec(cells[i], G)
g = G
R = {}
# Proposition 1: symmetric band
R['P1'] = dict(p_outside_sim=float(np.mean(np.abs(g['xs']) > g['gamma'])),
               p_outside_formula=float(g['sigma']*np.sqrt(np.pi/g['kappa'])*g['C']),
               density_inside_sim=float(np.mean(np.abs(g['xs']) <= g['gamma'])/(2*g['gamma'])),
               density_inside_formula=float(g['C']))
# Proposition 2: same-date bias
phi, V, se2 = g['phi'], g['V'], g['se2']
R['P2'] = dict(rho_sim=float(g['rho']), rho_formula=float(((phi - 1)*V - se2)/(V + se2)), rho_true=float(phi - 1),
               GG_sim=float(g['aN']/(g['aN'] - g['aA'])), GG_formula=float(se2/(se2 + (1 - phi)*V)), GG_true=0.0)
# Proposition 3: one simulated sample re-estimated
s = g['s_s']
R['P3'] = dict(hl_A=s['half_life_ADR_days'], sigma_m=s['sigma_m'], sigma_mu_pct=s['sigma_mu_pct'], PiN=s['NSE_share_pricing_error'])
# Proposition 4: one-sided band
kU, sig, C4 = g['kU'], g['sigma'], g['C4']
R['P4'] = dict(p_above_sim=float(np.mean(g['xs4'] > g['gU'])), p_above_formula=float(C4*0.5*sig*np.sqrt(np.pi/kU)),
               mean_sim=float(g['xs4'].mean()), mean_formula=float(g['Ex']))

# Monte Carlo 1 (pipeline section 13)
exec(cells[14], G)
mc = G['mc']
R['MC1'] = dict(n=len(mc), true=dict(hl_A=1.0, sigma_mu_pct=0.5, sigma_m=0.015, PiN=0.0),
                hl_mean=float(mc.hl.mean()), hl_q05=float(mc.hl.quantile(.05)), hl_q95=float(mc.hl.quantile(.95)),
                sigma_mu_mean=float(mc.sigma_mu_pct.mean()), sigma_mu_q05=float(mc.sigma_mu_pct.quantile(.05)),
                sigma_mu_q95=float(mc.sigma_mu_pct.quantile(.95)), sigma_m_mean=float(mc.sigma_m.mean()),
                PiN_median=float(mc.NSE_share.median()), PiN_share_above_half=float((mc.NSE_share > 0.5).mean()),
                rows=mc.to_dict('records'))
os.makedirs(os.path.join(D, 'results', 'appendix'), exist_ok=True)
json.dump(R, open(os.path.join(D, 'results', 'appendix', 'propositions_mc1.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k != 'MC1'}, indent=1, default=float))
print({k: v for k, v in R['MC1'].items() if k != 'rows'})
