"""Summarise the review simulations (Table B.2 last ten rows; Table 5 last two rows).

Inputs, written by scripts/17_review_simulations.py:
  results/main/mc_power_{INFY,IBN}.json   main model simulated at the fitted estimates and re-estimated
  results/main/mc_size_{INFY,IBN}.json    fitted fixed-premium model (no slow premium), re-estimated
  results/main/mc_band_INFY.json, mc_band_WIT*.json
                                        fitted linear model (no band); each sample re-estimated,
                                        smoothed/filtered and band-tested

Run from the repository root or from scripts/.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(D, 'results/main')
crit5 = stats.chi2.isf(0.10, 1)            # 50:50 chi2 mixture, 5% level
critB = stats.chi2.isf(2 * 0.05 / 36, 1)   # same, Bonferroni over 36 tests
S = {}
for pair in ('INFY', 'IBN'):
    for kind in ('power', 'size'):
        R = json.load(open(os.path.join(OUT, f'mc_{kind}_{pair}.json')))
        df, t = pd.DataFrame(R['rows']), R['true']
        S[f'{kind}_{pair}'] = dict(
            n=len(df), rej5=float((df.LR > crit5).mean()), rejBonf=float((df.LR > critB).mean()),
            hl_true=t['hl_A'], hl_med=df.hl_A.median(), hl_q05=df.hl_A.quantile(.05), hl_q95=df.hl_A.quantile(.95),
            hl_within50=float((abs(df.hl_A - t['hl_A']) < 0.5 * t['hl_A']).mean()),
            smu_true=t.get('sigma_mu_pct', 0.0), smu_med=df.sigma_mu_pct.median(),
            smu_q05=df.sigma_mu_pct.quantile(.05), smu_q95=df.sigma_mu_pct.quantile(.95),
            PiN_true=t['PiN'], PiN_med=df.PiN.median(), PiN_q05=df.PiN.quantile(.05), PiN_q95=df.PiN.quantile(.95),
            PiN_extreme=float(((df.PiN < 0.1) | (df.PiN > 0.9)).mean()))

obs = {'INFY': {'s': 3.1087, 'f': 10.265}, 'WIT': {'s': 23.049, 'f': 11.472}}   # observed LRs (Table 5)
for pair in ('INFY', 'WIT'):
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, f'mc_band_{pair}*.json'))):
        rows += json.load(open(f))['rows']
    df = pd.DataFrame(rows)
    o = {'n': len(df)}
    for lab in ('s', 'f'):
        L = df[f'LR_band_{lab}'].values
        o[f'p_{lab}'] = float((1 + (L >= obs[pair][lab]).sum()) / (len(L) + 1))
        o[f'q95_{lab}'] = float(np.quantile(L, .95))
    S[f'band_{pair}'] = o

json.dump(S, open(os.path.join(OUT, 'mc_review_summary.json'), 'w'), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
