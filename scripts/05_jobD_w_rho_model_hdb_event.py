"""Job D: joint w + rho model, slow-premium LR in the w model, HDB 2017 event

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
OUTD = os.path.join(D, 'results_review'); G['OUTD'] = OUTD
code = r'''
import numpy as np, pandas as pd, json, time
from statsmodels.tsa.statespace.initialization import Initialization
class AltCloseX(sm.tsa.statespace.MLEModel):
    def __init__(self, y, is_adr, h_next, noise=False, wshare=False, rho=False):
        super().__init__(np.asarray(y, float), k_states=4, k_posdef=4)
        n = len(y); self.isA = np.asarray(is_adr, float); self.h = np.asarray(h_next, float)
        self.noise, self.wshare, self.rho = noise, wshare, rho
        self.ssm['design'] = np.stack([np.ones(n), self.isA, self.isA, 1 - self.isA])[None]; self.ssm['selection'] = np.eye(4)
        self.ssm['obs_cov'] = np.zeros((1, 1, n)); self.ssm['transition'] = np.zeros((4, 4, n)); self.ssm['state_cov'] = np.zeros((4, 4, n))
        self.kday = np.round(self.h - 0.5)
    @property
    def param_names(self):
        p = ['sigma_m', 'kappa_A', 'sigma_A', 'kappa_N', 'sigma_N', 'sigma_mu']
        if self.noise: p.append('sigma_eps')
        if self.wshare: p.append('w')
        if self.rho: p.append('rho')
        return p
    @property
    def start_params(self): return np.array([0.015, 1.0, 0.01, 1.0, 0.005, 0.002] + [0.002]*self.noise + [0.3]*self.wshare + [0.0]*self.rho)
    def transform_params(self, u):
        p = np.exp(u.copy()); nm = self.param_names
        if 'w' in nm: i = nm.index('w'); p[i] = 1/(1 + np.exp(-u[i]))
        if 'rho' in nm: i = nm.index('rho'); p[i] = np.tanh(u[i])
        return p
    def untransform_params(self, p):
        u = np.log(np.maximum(p, 1e-9)); nm = self.param_names
        if 'w' in nm: i = nm.index('w'); q = np.clip(p[i], 1e-6, 1 - 1e-6); u[i] = np.log(q/(1 - q))
        if 'rho' in nm: i = nm.index('rho'); u[i] = np.arctanh(np.clip(p[i], -0.999, 0.999))
        return u
    def update(self, params, **kw):
        params = super().update(params, **kw); P = dict(zip(self.param_names, params)); h = self.h
        kA, kN = P['kappa_A'], P['kappa_N']; aA, aN = np.exp(-kA*h), np.exp(-kN*h)
        T = self.ssm['transition']; Q = self.ssm['state_cov']
        T[0, 0] = 1; T[1, 1] = 1; T[2, 2] = aA; T[3, 3] = aN
        Q[0, 0] = P['sigma_m']**2*(np.where(self.isA == 0, P['w'], (1 - P['w']) + self.kday) if self.wshare else h)
        Q[1, 1] = P['sigma_mu']**2*h
        Q[2, 2] = P['sigma_A']**2*(1 - aA**2)/(2*kA); Q[3, 3] = P['sigma_N']**2*(1 - aN**2)/(2*kN)
        if self.rho:
            vm = Q[0, 0]/np.maximum(h, 1e-9)
            c = P['rho']*np.sqrt(vm)*P['sigma_A']*(1 - aA)/kA; Q[0, 2] = c; Q[2, 0] = c
        if self.noise: self.ssm['obs_cov'][0, 0, :] = P['sigma_eps']**2*self.isA
        init = Initialization(4); init.set((0, 2), 'diffuse')
        init.set((2, 4), 'known', constant=np.zeros(2), stationary_cov=np.diag([P['sigma_A']**2/(2*kA), P['sigma_N']**2/(2*kN)]))
        self.ssm.initialize(init)
def summ(names, p):
    P = dict(zip(names, p)); vA = P['sigma_A']**2/(2*P['kappa_A']); vN = P['sigma_N']**2/(2*P['kappa_N'])
    return dict(hl_A=np.log(2)/P['kappa_A'], hl_N=np.log(2)/P['kappa_N'], PiN=vN/(vA + vN), sigma_mu_pct=100*P['sigma_mu'], sigma_m=P['sigma_m'], sdA_pct=100*np.sqrt(vA), sdN_pct=100*np.sqrt(vN),
                **{k: P[k] for k in ('sigma_eps', 'w', 'rho') if k in P})
def fixmu(mod, starts):
    best = None
    for s in starts:
        s = [x for j, x in enumerate(s) if j != 5]
        try:
            r = mod.fit_constrained({'sigma_mu': 1e-7}, start_params=s, disp=False, maxiter=2000)
            if best is None or r.llf > best.llf: best = r
        except Exception as e: print('err', e)
    return best
RES = {}
for a, d in pairs.items():
    t0 = time.time(); m0, r0, _ = fit_ct(d, tv=False)
    m1, r1, o = fit_ct(d, tv=True, extra=[list(r0.params) + [1e-4], list(r0.params) + [2e-3]]); bp = list(r1.params)
    out = {'base_llf': r1.llf}
    mw = AltCloseX(o.y, o.is_adr, o.h_next, wshare=True); rw = fit_best(mw, [bp + [0.43], bp + [0.25], bp + [0.6]])
    out['w'] = dict(llf=rw.llf, **summ(mw.param_names, rw.params))
    mw0 = AltCloseX(o.y, o.is_adr, o.h_next, wshare=True)
    rw0 = fixmu(mw0, [list(rw.params), list(r0.params) + [1e-7, 0.43], list(r0.params) + [1e-7, 0.25]])
    out['w']['LR_mu_in_w_model'] = max(2*(rw.llf - rw0.llf), 0.0) if rw0 is not None else None
    mwr = AltCloseX(o.y, o.is_adr, o.h_next, wshare=True, rho=True)
    rwr = fit_best(mwr, [list(rw.params) + [0.0], list(rw.params) + [-0.3], list(rw.params) + [0.3], bp + [0.43, -0.5], bp + [0.25, -0.6]])
    out['w_rho'] = dict(llf=rwr.llf, LR_rho_given_w=2*(rwr.llf - rw.llf), **summ(mwr.param_names, rwr.params))
    mwn = AltCloseX(o.y, o.is_adr, o.h_next, noise=True, wshare=True)
    rwn = fit_best(mwn, [list(rw.params[:6]) + [1e-4, rw.params[6]], list(rw.params[:6]) + [0.004, rw.params[6]]])
    out['w_noise'] = dict(llf=rwn.llf, LR_noise_given_w=2*(rwn.llf - rw.llf), **summ(mwn.param_names, rwn.params))
    RES[a] = out
    print(a, json.dumps(out, default=lambda x: round(float(x), 4)), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(RES, open(f'{OUTD}/jobD.json', 'w'), indent=1, default=float)
d = pairs['HDB'].reset_index(drop=True); k = int(np.searchsorted(d.date.values, np.datetime64('2017-02-17')))
def chg(col, i0, i1): return 100*(d[col].iloc[i1] - d[col].iloc[i0])
ev = dict(event_row_date=str(d.date.iloc[k].date()),
          q_mean_m60_m21=100*d.q.iloc[k-60:k-20].mean(), q_mean_m20_m1=100*d.q.iloc[k-20:k].mean(), q_mean_p0_p19=100*d.q.iloc[k:k+20].mean(), q_mean_p20_p59=100*d.q.iloc[k+20:k+60].mean(),
          dlog_ADR_inINR_m20_to_m1=chg('la', k-20, k-1), dlog_NSE_m20_to_m1=chg('ln', k-20, k-1),
          dlog_ADR_inINR_m1_to_p19=chg('la', k-1, k+19), dlog_NSE_m1_to_p19=chg('ln', k-1, k+19),
          q_daily=[round(100*x, 2) for x in d.q.iloc[k-5:k+6].values], dates=[str(x.date()) for x in d.date.iloc[k-5:k+6]])
RES['HDB_event_diag'] = ev; print(json.dumps(ev, default=float), flush=True)
json.dump(RES, open(f'{OUTD}/jobD.json', 'w'), indent=1, default=float); print('JOB D DONE')
'''
exec(code, G)
