"""Job B: band test on the news-purged deviation and second Monte Carlo design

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
exec(cells[5].split('bench = {}')[0], G)
OUTD = os.path.join(D, 'results_review'); os.makedirs(OUTD, exist_ok=True); G['OUTD'] = OUTD
code = r'''
import numpy as np, pandas as pd, json, time
RES = {}
def save(): json.dump(RES, open(f'{OUTD}/jobB.json', 'w'), indent=1, default=float)
def sim_band(b, g, e, n, rng_, burn=100):
    x = np.zeros(n + burn); dx = np.zeros(n + burn); eb = rng_.choice(e - e.mean(), n + burn)
    for t in range(2, n + burn):
        xl = x[t-1]; dd = b[1]*(xl - g) if xl > g else (b[1]*(xl + g) if xl < -g else b[0]*xl)
        dx[t] = dd + b[2]*dx[t-1] + eb[t]; x[t] = xl + dx[t]
    return x[burn:]
# fit the baseline, smooth, and remove both the slow premium and the smoothed US-session news e_t = m(t+delta) - m(t)
for a, d in pairs.items():
    t0 = time.time(); m0, r0, _ = fit_ct(d, tv=False)
    m1, r1, o = fit_ct(d, tv=True, extra=[list(r0.params) + [1e-4], list(r0.params) + [2e-3]])
    sm_ = m1.smooth(r1.params).smoothed_state
    iN = o.index[o.is_adr == 0].values; iA = o.index[o.is_adr == 1].values
    mu = sm_[1, iA]; e_hat = sm_[0, iA] - sm_[0, iN]
    q = d.q.values; z = q - mu; zs = q - mu - e_hat
    out = dict(sd_z=100*z.std(), sd_e_hat=100*e_hat.std(), sd_z_purged=100*zs.std(), model_sd_e=100*r1.params[0]*np.sqrt(np.mean(o.h_next.values[o.is_adr.values == 0])))
    s_fit = band_search(zs, True); a_fit = band_search(zs, False); n = len(zs)
    LR = n*np.log(s_fit['ssr']/a_fit['ssr']); rng_ = np.random.default_rng(SEED); LRb = []
    for i in range(999):
        zb = sim_band(s_fit['b'], s_fit['gU'], s_fit['e'], n, rng_)
        LRb.append(n*np.log(band_search(zb, True)['ssr']/band_search(zb, False)['ssr']))
    LRb = np.array(LRb)
    out.update(gL_pct=100*a_fit['gL'], gU_pct=100*a_fit['gU'], g_sym_pct=100*s_fit['gU'], share_above=float(np.mean(zs > a_fit['gU'])), share_below=float(np.mean(zs < -a_fit['gL'])),
               rho_out=float(a_fit['b'][1]), LR=LR, p_boot=(1 + np.sum(LRb >= LR))/1000, skew=float(stats.skew(zs)))
    RES[a] = out; print(a, {k: round(v, 4) for k, v in out.items()}, f'{time.time()-t0:.0f}s', flush=True); save()

# second Monte Carlo design: a slow NSE error and NO slow premium (does the estimator invent a slow premium?)
rng = np.random.default_rng(SEED + 3)
o = alternating_obs(pairs['INFY'].assign(ln=0.0, la=0.0, q=0.0)); hh = o.h_next.values; isA = o.is_adr.values
sm_, kA, sdA, kN, sdN = 0.015, np.log(2)/1.0, 0.009, np.log(2)/15.0, 0.01
sA = sdA*np.sqrt(2*kA); sN = sdN*np.sqrt(2*kN); mc = []
for rep in range(30):
    m_ = 0.0; uA = sdA*rng.standard_normal(); uN = sdN*rng.standard_normal(); y = np.empty(len(o))
    for i in range(len(o)):
        if i:
            h_ = hh[i-1]; m_ += sm_*np.sqrt(h_)*rng.standard_normal()
            a_ = np.exp(-kA*h_); uA = a_*uA + sA*np.sqrt((1 - a_**2)/(2*kA))*rng.standard_normal()
            a_ = np.exp(-kN*h_); uN = a_*uN + sN*np.sqrt((1 - a_**2)/(2*kN))*rng.standard_normal()
        y[i] = m_ + (uA if isA[i] else uN)
    m0 = AltClose(y, isA, hh, False); m1 = AltClose(y, isA, hh, True)
    r0 = fit_best(m0, [STARTS[0], STARTS[1], STARTS[4]])
    r1 = fit_best(m1, [STARTS[0] + [MU_START[0]], STARTS[1] + [MU_START[1]], list(r0.params) + [1e-4]])
    s = ct_summary(m1, r1); mc.append(dict(hl_A=s['half_life_ADR_days'], PiN=s['NSE_share_pricing_error'], sigma_mu_pct=s['sigma_mu_pct'], LR=2*(r1.llf - r0.llf)))
    if (rep + 1) % 10 == 0:
        M = pd.DataFrame(mc); RES['MC2'] = dict(n=len(M), true=dict(hl_A=1.0, PiN=float((sdN**2)/(sdA**2 + sdN**2)), sigma_mu_pct=0.0),
            hl_A_mean=M.hl_A.mean(), hl_A_q05=M.hl_A.quantile(.05), hl_A_q95=M.hl_A.quantile(.95), PiN_median=M.PiN.median(), PiN_q05=M.PiN.quantile(.05), PiN_q95=M.PiN.quantile(.95),
            sigma_mu_median=M.sigma_mu_pct.median(), sigma_mu_q95=M.sigma_mu_pct.quantile(.95), share_LR_reject_5pct=float(np.mean(M.LR > 2.706)))
        print('MC2', RES['MC2'], flush=True); save()
print('JOB B DONE')
'''
exec(code, G)
