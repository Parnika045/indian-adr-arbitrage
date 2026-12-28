"""Job C: Student-t null bootstrap of the slow-premium LR test (INFY, IBN)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import json, os, time, matplotlib
matplotlib.use('Agg')
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
nb = json.load(open('QRD2027_ADR_pipeline_v6.ipynb', encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3): exec(cells[i], G)
OUTD = os.path.join(D, 'results_review'); os.makedirs(OUTD, exist_ok=True); G['OUTD'] = OUTD
code = r'''
import numpy as np, json, time
RES = {}
def save(): json.dump(RES, open(f'{OUTD}/jobC.json', 'w'), indent=1, default=float)
NU = 4  # Student-t degrees of freedom: fat tails, unit variance after scaling
def tshock(rng): return rng.standard_t(NU)*np.sqrt((NU - 2)/NU)
for a in ['INFY', 'IBN']:
    d = pairs[a]; t0 = time.time()
    m0, r0, o = fit_ct(d, tv=False); m1, r1, _ = fit_ct(d, tv=True, extra=[list(r0.params) + [1e-4], list(r0.params) + [2e-3]])
    LRobs = 2*(r1.llf - r0.llf); P = dict(zip(m0.param_names, r0.params)); hh = o.h_next.values; isA = o.is_adr.values; n = len(o)
    rng = np.random.default_rng(SEED + 11); LRb = []
    for b in range(99):
        kA, kN = P['kappa_A'], P['kappa_N']; m_ = 0.0
        uA = tshock(rng)*P['sigma_A']/np.sqrt(2*kA); uN = tshock(rng)*P['sigma_N']/np.sqrt(2*kN); y = np.empty(n)
        for i in range(n):
            if i:
                h_ = hh[i-1]; m_ += P['sigma_m']*np.sqrt(h_)*tshock(rng)
                a_ = np.exp(-kA*h_); uA = a_*uA + P['sigma_A']*np.sqrt((1 - a_**2)/(2*kA))*tshock(rng)
                a_ = np.exp(-kN*h_); uN = a_*uN + P['sigma_N']*np.sqrt((1 - a_**2)/(2*kN))*tshock(rng)
            y[i] = m_ + (uA if isA[i] else uN)
        mb0 = AltClose(y, isA, hh, False); mb1 = AltClose(y, isA, hh, True)
        rb0 = fit_best(mb0, [list(r0.params)])
        rb1 = fit_best(mb1, [list(rb0.params) + [1e-4], list(rb0.params) + [2e-3]])
        LRb.append(max(2*(rb1.llf - rb0.llf), 0.0))
        if (b + 1) % 10 == 0:
            L = np.array(LRb); RES[a] = dict(LR_obs=LRobs, B=len(L), p_t_bootstrap=(1 + np.sum(L >= LRobs))/(len(L) + 1), LR_null_q95=float(np.quantile(L, .95)), LR_null_q99=float(np.quantile(L, .99)),
                                         LR_null_max=float(L.max()), share_null_LR_above_2706=float(np.mean(L > 2.706)))
            print(a, RES[a], f'{time.time()-t0:.0f}s', flush=True); save()
print('JOB C DONE')
'''
exec(code, G)
