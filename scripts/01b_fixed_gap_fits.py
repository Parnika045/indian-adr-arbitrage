"""Table B.1, fixed-gap rows: the clock-time model with a fixed 11/24-day gap.

Uses the same multi-start procedure as the exact-gap baseline of
02_jobA_variants_encompassing_split.py (fixed-premium fit first, then the
time-varying model from the generic starts and from that optimum), with the
closing gap fixed at 11/24 of a day instead of the exact daylight-saving gap.
The exact-gap rows of Table B.1 come from results_review/jobA.json (key 'base').
It replaces part A of 01_timing_and_arima_checks.py, whose output was not kept.

Run from the repository root or from scripts/, or pass the project folder as the
first argument. Writes results_review/timing_fixed_gap.json.
"""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(D)
nb = json.load(open(os.path.join(D, 'QRD2027_ADR_pipeline_v6.ipynb'), encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3):
    exec(cells[i], G)

R = {}
for a, d in G['pairs'].items():
    m0, r0, _ = G['fit_ct'](d, tv=False, fixed_delta=11/24)
    m1, r1, o = G['fit_ct'](d, tv=True, fixed_delta=11/24,
                            extra=[list(r0.params) + [1e-4], list(r0.params) + [2e-3]])
    s = G['ct_summary'](m1, r1)
    R[a] = dict(hl_A=s['half_life_ADR_days'], PiN=s['NSE_share_pricing_error'],
                sigma_mu_pct=s['sigma_mu_pct'], llf=float(r1.llf), llf_fixed_premium=float(r0.llf))
    print(a, {k: round(float(v), 4) for k, v in R[a].items()}, flush=True)

os.makedirs(os.path.join(D, 'results_review'), exist_ok=True)
json.dump(R, open(os.path.join(D, 'results_review', 'timing_fixed_gap.json'), 'w'), indent=1, default=float)
