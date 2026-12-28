"""Job A: model variants, encompassing check, split sample, event windows, return gap (clock-time model)

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import json, os, time, sys, matplotlib
matplotlib.use('Agg')
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
nb = json.load(open('QRD2027_ADR_pipeline_v6.ipynb', encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3): exec(cells[i], G)
exec(cells[5].split('bench = {}')[0], G)
OUTD = os.path.join(D, 'results_review'); os.makedirs(OUTD, exist_ok=True)
G['OUTD'] = OUTD
code = r'''
import numpy as np, pandas as pd, json, time
from statsmodels.tsa.statespace.initialization import Initialization
RES = {}
def save(): json.dump(RES, open(f'{OUTD}/jobA.json', 'w'), indent=1, default=float)

class AltCloseX(sm.tsa.statespace.MLEModel):
    """Generalised model: optional ADR measurement noise, intraday variance share w, corr(m, uA), OU slow premium."""
    def __init__(self, y, is_adr, h_next, noise=False, wshare=False, rho=False, ou_mu=False):
        self.ou_mu = ou_mu; k = 5 if ou_mu else 4
        super().__init__(np.asarray(y, float), k_states=k, k_posdef=k)
        n = len(y); self.isA = np.asarray(is_adr, float); self.h = np.asarray(h_next, float)
        self.noise, self.wshare, self.rho = noise, wshare, rho
        rows = [np.ones(n), self.isA, self.isA, 1 - self.isA] + ([self.isA] if ou_mu else [])
        self.ssm['design'] = np.stack(rows)[None]; self.ssm['selection'] = np.eye(k)
        self.ssm['obs_cov'] = np.zeros((1, 1, n)); self.ssm['transition'] = np.zeros((k, k, n)); self.ssm['state_cov'] = np.zeros((k, k, n))
        self.kday = np.round(self.h - 0.5)   # extra whole days in an ADR-to-NSE interval (weekends excluded by the clock)
    @property
    def param_names(self):
        p = ['sigma_m', 'kappa_A', 'sigma_A', 'kappa_N', 'sigma_N', 'sigma_mu']
        if self.ou_mu: p.append('kappa_mu')
        if self.noise: p.append('sigma_eps')
        if self.wshare: p.append('w')
        if self.rho: p.append('rho')
        return p
    @property
    def start_params(self):
        p = [0.015, 1.0, 0.01, 1.0, 0.005, 0.002] + ([0.01] if self.ou_mu else []) + ([0.002] if self.noise else []) + ([0.43] if self.wshare else []) + ([0.0] if self.rho else [])
        return np.array(p)
    def transform_params(self, u):
        p = np.exp(u.copy()); names = self.param_names
        if 'w' in names: i = names.index('w'); p[i] = 1/(1 + np.exp(-u[i]))
        if 'rho' in names: i = names.index('rho'); p[i] = np.tanh(u[i])
        return p
    def untransform_params(self, p):
        u = np.log(np.maximum(p, 1e-9)); names = self.param_names
        if 'w' in names: i = names.index('w'); q = np.clip(p[i], 1e-6, 1 - 1e-6); u[i] = np.log(q/(1 - q))
        if 'rho' in names: i = names.index('rho'); u[i] = np.arctanh(np.clip(p[i], -0.999, 0.999))
        return u
    def update(self, params, **kw):
        params = super().update(params, **kw); P = dict(zip(self.param_names, params)); h = self.h
        kA, kN = P['kappa_A'], P['kappa_N']; aA, aN = np.exp(-kA*h), np.exp(-kN*h)
        T = self.ssm['transition']; Q = self.ssm['state_cov']
        T[0, 0] = 1; T[2, 2] = aA; T[3, 3] = aN
        if self.wshare:
            startN = 1 - self.isA
            Q[0, 0] = P['sigma_m']**2*np.where(startN == 1, P['w'], (1 - P['w']) + self.kday)
        else:
            Q[0, 0] = P['sigma_m']**2*h
        if self.ou_mu:
            km = P['kappa_mu']; am = np.exp(-km*h); T[1, 1] = am; T[4, 4] = 1
            Q[1, 1] = P['sigma_mu']**2*(1 - am**2)/(2*km)
        else:
            T[1, 1] = 1; Q[1, 1] = P['sigma_mu']**2*h
        Q[2, 2] = P['sigma_A']**2*(1 - aA**2)/(2*kA); Q[3, 3] = P['sigma_N']**2*(1 - aN**2)/(2*kN)
        if self.rho:
            c = P['rho']*P['sigma_m']*P['sigma_A']*(1 - aA)/kA; Q[0, 2] = c; Q[2, 0] = c
        if self.noise: self.ssm['obs_cov'][0, 0, :] = P['sigma_eps']**2*self.isA
        init = Initialization(self.k_states)
        if self.ou_mu:
            init.set((0, 1), 'diffuse'); init.set((4, 5), 'diffuse')
            init.set((1, 4), 'known', constant=np.zeros(3), stationary_cov=np.diag([P['sigma_mu']**2/(2*P['kappa_mu']), P['sigma_A']**2/(2*kA), P['sigma_N']**2/(2*kN)]))
        else:
            init.set((0, 2), 'diffuse')
            init.set((2, 4), 'known', constant=np.zeros(2), stationary_cov=np.diag([P['sigma_A']**2/(2*kA), P['sigma_N']**2/(2*kN)]))
        self.ssm.initialize(init)

def summ(names, p):
    P = dict(zip(names, p)); vA = P['sigma_A']**2/(2*P['kappa_A']); vN = P['sigma_N']**2/(2*P['kappa_N'])
    return dict(hl_A=np.log(2)/P['kappa_A'], hl_N=np.log(2)/P['kappa_N'], PiN=vN/(vA + vN), sigma_mu_pct=100*P['sigma_mu'], sigma_m=P['sigma_m'],
                **{k: P[k] for k in ('kappa_mu', 'sigma_eps', 'w', 'rho') if k in P})

base = {}
for a, d in pairs.items():
    t0 = time.time(); m0, r0, _ = fit_ct(d, tv=False)
    m1, r1, o = fit_ct(d, tv=True, extra=[list(r0.params) + [1e-4], list(r0.params) + [2e-3]])
    base[a] = (m1, r1, o, m0, r0)
    RES.setdefault(a, {})['base'] = dict(llf=r1.llf, llf_fixed=r0.llf, **summ(m1.param_names, r1.params))
    print(a, 'base', round(r1.llf, 2), {k: round(v, 3) for k, v in RES[a]['base'].items()}, f'{time.time()-t0:.0f}s', flush=True)
save()

# --- model variants, each nested in or extending the baseline; started from the baseline optimum and from the generic starts
VAR = {'noise': dict(noise=True), 'wshare': dict(wshare=True), 'rho': dict(rho=True), 'ou_mu': dict(ou_mu=True)}
EXTRA0 = {'noise': [[1e-4], [0.003]], 'wshare': [[0.43], [0.6], [0.25]], 'rho': [[0.0], [0.3], [-0.3]], 'ou_mu': [[1e-3], [0.05]]}
for a, d in pairs.items():
    m1, r1, o, _, _ = base[a]
    for v, kw in VAR.items():
        t0 = time.time(); mod = AltCloseX(o.y, o.is_adr, o.h_next, **kw)
        bp = list(r1.params)
        starts = [bp + e for e in EXTRA0[v]] + [list(s) + [m] + list(mod.start_params[6:]) for s, m in zip(STARTS[:3], MU_START[:3])]
        r = fit_best(mod, starts)
        RES[a][v] = dict(llf=r.llf, dllf=r.llf - r1.llf, **summ(mod.param_names, r.params))
        print(a, v, {k: round(x, 4) for k, x in RES[a][v].items()}, f'{time.time()-t0:.0f}s', flush=True); save()

# --- encompassing check: simulate the fitted baseline, compute the same-date statistics of Table 4
def simulate(names, p, o, rng):
    P = dict(zip(names, p)); hh = o.h_next.values; isA = o.is_adr.values; n = len(o)
    kA, kN = P['kappa_A'], P['kappa_N']; m_ = 0.0; mu_ = 0.0
    uA = rng.standard_normal()*P['sigma_A']/np.sqrt(2*kA); uN = rng.standard_normal()*P['sigma_N']/np.sqrt(2*kN); y = np.empty(n)
    for i in range(n):
        if i:
            h_ = hh[i-1]; m_ += P['sigma_m']*np.sqrt(h_)*rng.standard_normal(); mu_ += P['sigma_mu']*np.sqrt(h_)*rng.standard_normal()
            a_ = np.exp(-kA*h_); uA = a_*uA + P['sigma_A']*np.sqrt((1 - a_**2)/(2*kA))*rng.standard_normal()
            a_ = np.exp(-kN*h_); uN = a_*uN + P['sigma_N']*np.sqrt((1 - a_**2)/(2*kN))*rng.standard_normal()
        y[i] = m_ + (mu_ + uA if isA[i] else uN)
    return y
rng = np.random.default_rng(SEED + 7)
for a, d in pairs.items():
    m1, r1, o, _, _ = base[a]; sims = []
    iN = o.index[o.is_adr == 0]; iA = o.index[o.is_adr == 1]
    for s in range(40):
        y = simulate(m1.param_names, r1.params, o, rng)
        ds = pd.DataFrame({'date': d.date.values, 'ln': y[iN], 'la': y[iA] + float(np.median(d.q))}); ds['q'] = ds.la - ds.ln
        sd = same_date_vecm(ds); sims.append([sd['sd_half_life_days'], sd['sd_GG_ADR']])
    S = np.array(sims); obs = same_date_vecm(d)
    RES[a]['encompass'] = dict(obs_hl=obs['sd_half_life_days'], sim_hl_median=float(np.median(S[:, 0])), sim_hl_q05=float(np.quantile(S[:, 0], .05)), sim_hl_q95=float(np.quantile(S[:, 0], .95)),
                               obs_GG=obs['sd_GG_ADR'], sim_GG_median=float(np.median(S[:, 1])), sim_GG_q05=float(np.quantile(S[:, 1], .05)), sim_GG_q95=float(np.quantile(S[:, 1], .95)))
    print(a, 'encompass', {k: round(x, 3) for k, x in RES[a]['encompass'].items()}, flush=True); save()

# --- split-sample stability
for a, d in pairs.items():
    for lab, dd in (('2014_2019', d[d.date < '2020-01-01'].reset_index(drop=True)), ('2020_2026', d[d.date >= '2020-01-01'].reset_index(drop=True))):
        mm0, rr0, _ = fit_ct(dd, tv=False); mm, rr, _ = fit_ct(dd, tv=True, extra=[list(rr0.params) + [1e-4]])
        RES[a]['split_' + lab] = dict(n=len(dd), LR=2*(rr.llf - rr0.llf), **summ(mm.param_names, rr.params))
        print(a, lab, {k: round(x, 3) for k, x in RES[a]['split_' + lab].items()}, flush=True); save()

# --- event windows on the raw premium (HDB): RBI halt of foreign purchases, HDFC merger effective date
from statsmodels.regression.linear_model import OLS
def event(d, day, w=20):
    d = d.reset_index(drop=True); k = int(np.searchsorted(d.date.values, np.datetime64(day)))
    pre = d.q.iloc[k-w:k].values; post = d.q.iloc[k:k+w].values
    yv = np.r_[pre, post]; X = np.column_stack([np.ones(2*w), np.r_[np.zeros(w), np.ones(w)]])
    r = OLS(yv, X).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
    return dict(date=str(d.date.iloc[k].date()), pre_mean_pct=100*pre.mean(), post_mean_pct=100*post.mean(), change_pct=100*r.params[1], t_HAC=r.tvalues[1])
RES['events'] = {'HDB_RBI_halt_2017-02-17': event(pairs['HDB'], '2017-02-17'), 'HDB_merger_2023-07-01': event(pairs['HDB'], '2023-07-01')}
for w in (10, 40): RES['events'][f'HDB_RBI_halt_w{w}'] = event(pairs['HDB'], '2017-02-17', w); RES['events'][f'HDB_merger_w{w}'] = event(pairs['HDB'], '2023-07-01', w)
print(RES['events'], flush=True); save()

# --- ADR-minus-share return attributable to the change in the premium (dividends excluded)
for a, d in pairs.items():
    q0 = d.q.iloc[:20].mean(); q1 = d.q.iloc[-20:].mean(); yrs = (d.date.iloc[-1] - d.date.iloc[0]).days/365.25
    RES[a]['return_gap'] = dict(q_start_pct=100*q0, q_end_pct=100*q1, log_gap_pct=100*(q1 - q0), per_year_pct=100*(q1 - q0)/yrs)
    print(a, RES[a]['return_gap'], flush=True)
save(); print('JOB A DONE')
'''
exec(code, G)
