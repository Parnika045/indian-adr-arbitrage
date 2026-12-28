"""Exact vs fixed closing gap, descriptive statistics, ARIMA(1,1,1) benchmark (clock-time model)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import json, os, time
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); os.chdir(D)
nb = json.load(open(os.path.join(D, 'QRD2027_ADR_pipeline.ipynb'), encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s0 = cells[0].replace("DATA_FILE = 'adr_history_raw.csv'", "DATA_FILE = " + repr(os.path.join(D, 'adr_history_raw.csv'))).replace("OUT = 'results'", "OUT = 'results_audit'")
exec(s0); exec(cells[1]); exec(cells[2]); exec(cells[3])
exec(cells[5].split('bench = {}')[0]); exec(cells[9].split('fc = pd.DataFrame')[0])
exec(cells[8].split('asym = {}')[0].split('smoothed = {}')[0])  # sim_band is defined after smoothing loop; define below
def sim_band(b, g, e, n, rng_, burn=100):
    x = np.zeros(n + burn); dx = np.zeros(n + burn); eb = rng_.choice(e - e.mean(), n + burn)
    for t in range(2, n + burn):
        xl = x[t-1]
        d = b[1]*(xl - g) if xl > g else (b[1]*(xl + g) if xl < -g else b[0]*xl)
        dx[t] = d + b[2]*dx[t-1] + eb[t]; x[t] = xl + dx[t]
    return x[burn:]
B = 999; NG = 25; OUTF = 'results_audit/audit_results.json'; R = {}
def save(): json.dump(R, open(OUTF, 'w'), indent=1, default=float)

# A + D: fits at delta=11/24 (baseline) and 10/24; descriptive stats
fits = {}
for a, d in pairs.items():
    m1, r1, o = fit_ct(d, tv=True); s = ct_summary(m1, r1)
    sm_ = m1.smooth(r1.params); st = pd.DataFrame(sm_.smoothed_state.T, columns=['m','mu','uA','uN']); st['date'] = o.date.values; st['A'] = o.is_adr.values
    dd = st[st.A == 1].set_index('date'); dd['q'] = d.set_index('date').q; fits[a] = dd
    dq = d.q.diff().dropna(); yr = dd.index.year
    R[a] = dict(base_hl=s['half_life_ADR_days'], base_PiN=s['NSE_share_pricing_error'], base_smu=s['sigma_mu_pct'],
                sd_dq=100*dq.std(), exkurt_dq=float(stats.kurtosis(dq)), mu_1418=100*dd.mu[(yr>=2014)&(yr<=2018)].mean(),
                mu_2226=100*dd.mu[(yr>=2022)&(yr<=2026)].mean(), var_share=float(dd.mu.var()/dd.q.var()),
                min_q=100*d.q.min(), max_q=100*d.q.max())
    DELTA = 10/24; m2, r2, _ = fit_ct(d, tv=True); s2 = ct_summary(m2, r2); DELTA = 11/24
    R[a].update(d10_hl=s2['half_life_ADR_days'], d10_PiN=s2['NSE_share_pricing_error'], d10_smu=s2['sigma_mu_pct'], d10_llf=r2.llf, base_llf=r1.llf)
    print(a, 'fits done', {k: round(v, 3) for k, v in R[a].items()}, flush=True); save()

# E: ARIMA(1,1,1) benchmark on q, estimated on first 70%, one-step forecasts with fixed parameters
from statsmodels.tsa.statespace.sarimax import SARIMAX
for a, d in pairs.items():
    q = d.q.values; n = len(q); cut = int(0.7*n)
    res = SARIMAX(q[:cut], order=(1, 1, 1)).fit(disp=False)
    full = SARIMAX(q, order=(1, 1, 1)).filter(res.params); f_arima = full.predict()  # one-step-ahead
    _, r_est, _ = fit_ct(d.iloc[:cut], tv=True); o = alternating_obs(d)
    flt = AltClose(o.y, o.is_adr, o.h_next, True).filter(r_est.params); pred = flt.forecasts[0]
    ctq = pred[o.index[o.is_adr == 1]] - o.y.values[o.index[o.is_adr == 0]]
    eC = q[cut:] - ctq[cut:]; eM = q[cut:] - f_arima[cut:]
    dm, p = dm_test(eC, eM)
    R[a].update(rmse_arima=100*np.sqrt(np.mean(eM**2)), rmse_ct=100*np.sqrt(np.mean(eC**2)), dm_arima=dm, p_arima=p,
                arima_params=[float(x) for x in res.params])
    print(a, 'arima', round(R[a]['rmse_arima'], 4), round(R[a]['rmse_ct'], 4), round(dm, 2), p, flush=True); save()

# C: symmetric band-TAR linearity test with the same grid in sample and bootstrap
def tar_test_matched(x, p=1, B=B, seed=SEED):
    dx = np.diff(x); X0 = np.column_stack([x[:-1], lagmat(dx, p)]); k = ~np.isnan(X0).any(1)
    b0 = np.linalg.lstsq(X0[k], dx[k], rcond=None)[0]; e0 = dx[k] - X0[k]@b0; s0 = e0@e0; n = k.sum()
    t = band_search(x, True, ngrid=NG); F = n*(s0 - t['ssr'])/t['ssr']; rng_ = np.random.default_rng(seed); e0 = e0 - e0.mean(); Fb = []
    for _ in range(B):
        eb = rng_.choice(e0, len(x) + 50); xb = np.zeros(len(x) + 50); db = np.zeros(len(x) + 50)
        for i in range(p + 1, len(xb)):
            db[i] = b0[0]*xb[i-1] + db[i-p:i][::-1]@b0[1:] + eb[i]; xb[i] = xb[i-1] + db[i]
        xb = xb[50:]; dxb = np.diff(xb); Xb = np.column_stack([xb[:-1], lagmat(dxb, p)]); kb = ~np.isnan(Xb).any(1)
        bb = np.linalg.lstsq(Xb[kb], dxb[kb], rcond=None)[0]; sb = ((dxb[kb] - Xb[kb]@bb)**2).sum()
        tb = band_search(xb, True, ngrid=NG); Fb.append(kb.sum()*(sb - tb['ssr'])/tb['ssr'])
    Fb = np.array(Fb); return F, (1 + np.sum(Fb >= F))/(B + 1), float(np.mean(Fb >= F))
for a, d in pairs.items():
    t0 = time.time(); F, p1, p0 = tar_test_matched(d.q.values - np.median(d.q))
    R[a].update(tar_supF=F, tar_p999=p1, tar_p_raw=p0); print(a, 'TAR', round(F, 2), p1, f'{time.time()-t0:.0f}s', flush=True); save()

# B: symmetric vs one-sided band with the same grid in sample and bootstrap
for a, dd in fits.items():
    t0 = time.time(); z = (dd.q - dd.mu).values; n = len(z)
    s_fit = band_search(z, True, ngrid=NG); a_fit = band_search(z, False, ngrid=NG)
    LR = n*np.log(s_fit['ssr']/a_fit['ssr']); rng_ = np.random.default_rng(SEED); LRb = []
    for i in range(B):
        zb = sim_band(s_fit['b'], s_fit['gU'], s_fit['e'], n, rng_)
        LRb.append(n*np.log(band_search(zb, True, ngrid=NG)['ssr']/band_search(zb, False, ngrid=NG)['ssr']))
        if (i+1) % 100 == 0: print(a, 'asym rep', i+1, f'{time.time()-t0:.0f}s', flush=True)
    LRb = np.array(LRb)
    R[a].update(asym_gL=100*a_fit['gL'], asym_gU=100*a_fit['gU'], asym_LR=LR, asym_p999=(1 + np.sum(LRb >= LR))/(B + 1),
                asym_LRb_q95=float(np.quantile(LRb, 0.95)), asym_LRb_q99=float(np.quantile(LRb, 0.99)), asym_LRb_max=float(LRb.max()))
    print(a, 'ASYM', round(LR, 2), R[a]['asym_p999'], f'{time.time()-t0:.0f}s', flush=True); save()

# F: Monte Carlo of the estimator (Prop 3 design), 40 replications on INFY's calendar
rng = np.random.default_rng(SEED + 1)
o = alternating_obs(pairs['INFY'].assign(ln=0.0, la=0.0, q=0.0)); hh = o.h_next.values; isA = o.is_adr.values
truth = dict(sigma_m=0.015, hl_A=1.0, sd_uA=0.009, sigma_mu=0.005); kA = np.log(2)/truth['hl_A']; sA = truth['sd_uA']*np.sqrt(2*kA)
def ou(xv, k, s, dt_, z): a_ = np.exp(-k*dt_); return a_*xv + s*np.sqrt((1 - a_**2)/(2*k))*z
mc = []
for rep in range(40):
    m_ = 0.0; mu_ = 0.05; uA_ = rng.standard_normal()*truth['sd_uA']; y = np.empty(len(o))
    for i in range(len(o)):
        if i:
            m_ += truth['sigma_m']*np.sqrt(hh[i-1])*rng.standard_normal(); mu_ += truth['sigma_mu']*np.sqrt(hh[i-1])*rng.standard_normal()
            uA_ = ou(uA_, kA, sA, hh[i-1], rng.standard_normal())
        y[i] = m_ + (mu_ + uA_ if isA[i] else 0.0)
    ms = AltClose(y, isA, hh, True)
    try:
        rs = ms.fit(start_params=ms.start_params, method='nm', maxiter=1500, disp=False); rs = ms.fit(start_params=rs.params, method='lbfgs', maxiter=300, disp=False)
        ss = ct_summary(ms, rs); mc.append([ss['half_life_ADR_days'], ss['sigma_mu_pct'], ss['sigma_m'], ss['NSE_share_pricing_error'], ss['sd_uADR_pct']])
    except Exception as ex: print('mc fail', ex)
    if (rep+1) % 10 == 0:
        M = np.array(mc); R['MC'] = dict(n=len(M), hl_mean=M[:,0].mean(), hl_median=float(np.median(M[:,0])), hl_sd=M[:,0].std(), hl_q05=float(np.quantile(M[:,0],.05)), hl_q95=float(np.quantile(M[:,0],.95)),
            smu_mean=M[:,1].mean(), smu_sd=M[:,1].std(), sm_mean=M[:,2].mean(), PiN_mean=M[:,3].mean(), PiN_max=M[:,3].max(), sduA_mean=M[:,4].mean())
        print('MC', R['MC'], flush=True); save()
print('ALL DONE')
