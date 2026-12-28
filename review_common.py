# review_common.py -- generalised continuous-time ADR model used in the revision (results_v7).
# Run after cells 0-3 of QRD2027_ADR_pipeline_v6.ipynb (data, alternating_obs, fit_ct, fit_best, STARTS, MU_START)
# and the function definitions of cells 5 and 9 (same_date_vecm, band_search, nw_var, dm_test).
import json, numpy as np, pandas as pd, time
import statsmodels.api as sm
from statsmodels.tsa.statespace.initialization import Initialization


class AltCloseW(sm.tsa.statespace.MLEModel):
    """ADR model observed at alternating NSE and NYSE closes.
    tv     : slow premium mu has shocks (False: mu is an unknown constant)
    wshare : a share w of daily efficient-price variance falls between the NSE and NYSE closes
             (False: variance accrues by clock time, as in the v6 baseline)
    ou_mu  : mu reverts at rate kappa_mu to a constant c (an extra diffuse state)
    noise  : iid measurement noise on the ADR close
    rho    : correlation between efficient-price and ADR-error shocks"""

    def __init__(self, y, is_adr, h_next, tv=True, wshare=True, ou_mu=False, noise=False, rho=False):
        self.ou_mu = bool(ou_mu and tv); k = 5 if self.ou_mu else 4
        super().__init__(np.asarray(y, float), k_states=k, k_posdef=k)
        n = len(y); self.isA = np.asarray(is_adr, float); self.h = np.asarray(h_next, float)
        self.tv, self.wshare, self.noise, self.rho = tv, wshare, noise, rho
        rows = [np.ones(n), self.isA, self.isA, 1 - self.isA] + ([self.isA] if self.ou_mu else [])
        self.ssm['design'] = np.stack(rows)[None]; self.ssm['selection'] = np.eye(k)
        self.ssm['obs_cov'] = np.zeros((1, 1, n))
        self.ssm['transition'] = np.zeros((k, k, n)); self.ssm['state_cov'] = np.zeros((k, k, n))
        # whole extra days in an interval that starts at an ADR close (weekend: 2, weekday holiday: 1)
        self.kday = np.round(self.h - 0.5)

    @property
    def param_names(self):
        p = ['sigma_m', 'kappa_A', 'sigma_A', 'kappa_N', 'sigma_N']
        if self.tv: p.append('sigma_mu')
        if self.ou_mu: p.append('kappa_mu')
        if self.noise: p.append('sigma_eps')
        if self.wshare: p.append('w')
        if self.rho: p.append('rho')
        return p

    @property
    def start_params(self):
        p = [0.015, 1.0, 0.01, 1.0, 0.005] + [0.002]*self.tv + [0.01]*self.ou_mu + [0.002]*self.noise + [0.3]*self.wshare + [0.0]*self.rho
        return np.array(p)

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
        T[0, 0] = 1; T[2, 2] = aA; T[3, 3] = aN
        Q[0, 0] = P['sigma_m']**2*(np.where(self.isA == 0, P['w'], (1 - P['w']) + self.kday) if self.wshare else h)
        if self.ou_mu:
            km = P['kappa_mu']; am = np.exp(-km*h); T[1, 1] = am; T[4, 4] = 1
            Q[1, 1] = P['sigma_mu']**2*(1 - am**2)/(2*km)
        else:
            T[1, 1] = 1; Q[1, 1] = P['sigma_mu']**2*h if self.tv else 0.0
        Q[2, 2] = P['sigma_A']**2*(1 - aA**2)/(2*kA); Q[3, 3] = P['sigma_N']**2*(1 - aN**2)/(2*kN)
        if self.rho:
            # Cov of the efficient-price increment and the OU innovation over the interval, at the interval's variance rate
            c = P['rho']*np.sqrt(Q[0, 0]/np.maximum(h, 1e-9))*P['sigma_A']*(1 - aA)/kA; Q[0, 2] = c; Q[2, 0] = c
        if self.noise: self.ssm['obs_cov'][0, 0, :] = P['sigma_eps']**2*self.isA
        init = Initialization(self.k_states)
        vA, vN = P['sigma_A']**2/(2*kA), P['sigma_N']**2/(2*kN)
        if self.ou_mu:
            init.set((0, 1), 'diffuse'); init.set((4, 5), 'diffuse')
            init.set((1, 4), 'known', constant=np.zeros(3), stationary_cov=np.diag([P['sigma_mu']**2/(2*P['kappa_mu']), vA, vN]))
        else:
            init.set((0, 2), 'diffuse')
            init.set((2, 4), 'known', constant=np.zeros(2), stationary_cov=np.diag([vA, vN]))
        self.ssm.initialize(init)


def summ_w(mod, r):
    P = dict(zip(mod.param_names, r.params)); vA = P['sigma_A']**2/(2*P['kappa_A']); vN = P['sigma_N']**2/(2*P['kappa_N'])
    out = dict(hl_A=np.log(2)/P['kappa_A'], hl_N=np.log(2)/P['kappa_N'] if 100*np.sqrt(vN) > 0.01 else np.nan,
               sdA_pct=100*np.sqrt(vA), sdN_pct=100*np.sqrt(vN), PiN=vN/(vA + vN), sigma_m_pct=100*P['sigma_m'],
               sigma_mu_pct=100*P.get('sigma_mu', 0.0), llf=r.llf, aic=r.aic)
    for k in ('w', 'kappa_mu', 'sigma_eps', 'rho'):
        if k in P: out[k] = P[k]
    return out


def fit_w(d, base_fixed=None, base_tv=None):
    """Clock baseline (v6), then the w model with and without a slow premium, each from several starts.
    Returns o, (m1, r1) time-varying w model, (m0, r0) fixed-premium w model, (rc0, rc1) clock fits."""
    o = alternating_obs(d)
    if base_fixed is None: _, base_fixed, _ = fit_ct(d, tv=False)
    if base_tv is None: _, base_tv, _ = fit_ct(d, tv=True, extra=[list(base_fixed.params) + [1e-4], list(base_fixed.params) + [2e-3]])
    b1, b0 = list(base_tv.params), list(base_fixed.params)
    m1 = AltCloseW(o.y, o.is_adr, o.h_next, tv=True)
    r1 = fit_best(m1, [b1 + [w] for w in (0.43, 0.3, 0.2)] + [list(STARTS[j]) + [MU_START[j], 0.3] for j in (1, 4)])
    m0 = AltCloseW(o.y, o.is_adr, o.h_next, tv=False)
    r0 = fit_best(m0, [b0 + [w] for w in (0.43, 0.3, 0.2)] + [list(r1.params[:5]) + [r1.params[6]]])
    if r0.llf > r1.llf - 1e-9:      # the nested model cannot beat the larger one: polish the larger one from it
        r1b = fit_best(m1, [list(r0.params[:5]) + [1e-4, r0.params[5]], list(r0.params[:5]) + [2e-3, r0.params[5]]])
        if r1b.llf > r1.llf: r1 = r1b
    assert r1.llf >= r0.llf - 1e-6
    return o, (m1, r1), (m0, r0), (base_fixed, base_tv)


def sim_from(mod, r, rng):
    x0 = np.zeros(mod.k_states); x0[0] = mod.endog[0, 0]
    x0[1] = np.median(mod.endog[1::2, 0] - mod.endog[0:-1:2, 0])
    s = mod.simulate(r.params, nsimulations=mod.nobs, anchor='start', initial_state=x0,
                     random_state=np.random.RandomState(rng.integers(1 << 31)))
    return np.asarray(s).ravel()


def oos_w(d, frac=0.7):
    """Same design as cell 9 of the v6 notebook, with the w model as the structural forecaster."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    n = len(d); cut = int(frac*n); q = d.q.values
    b = np.polyfit(q[:cut-1], q[1:cut], 1); ar = b[1] + b[0]*q[:-1]; rw = q[:-1]
    _, (_, r_est), _, _ = fit_w(d.iloc[:cut].reset_index(drop=True))
    o = alternating_obs(d); full = AltCloseW(o.y, o.is_adr, o.h_next, tv=True).filter(r_est.params)
    pred = full.forecasts[0]; A = o.index[o.is_adr == 1]; N = o.index[o.is_adr == 0]
    ctq = pred[A] - o.y.values[N]
    eC, eR, eA = q[cut:] - ctq[cut:], q[cut:] - rw[cut-1:], q[cut:] - ar[cut-1:]
    ra = SARIMAX(q[:cut], order=(1, 1, 1)).fit(disp=False)
    fa = SARIMAX(q, order=(1, 1, 1)).filter(ra.params).predict(); eM = q[cut:] - fa[cut:]
    rm = lambda e_: 100*np.sqrt(np.mean(e_**2)); out = dict(RMSE_RW=rm(eR), RMSE_AR1=rm(eA), RMSE_ARIMA=rm(eM), RMSE_model=rm(eC))
    for lab, e in (('RW', eR), ('AR1', eA), ('ARIMA', eM)):
        s, p = dm_test(eC, e); out[f'DM_{lab}'] = s; out[f'p_{lab}'] = p
    return out


def sim_band(b, g, e, n, rng_, burn=100):
    x = np.zeros(n + burn); dx = np.zeros(n + burn); eb = rng_.choice(e - e.mean(), n + burn)
    for t in range(2, n + burn):
        xl = x[t-1]; dd = b[1]*(xl - g) if xl > g else (b[1]*(xl + g) if xl < -g else b[0]*xl)
        dx[t] = dd + b[2]*dx[t-1] + eb[t]; x[t] = xl + dx[t]
    return x[burn:]


def band_test(z, B=999, seed=2027):
    s_fit = band_search(z, True); a_fit = band_search(z, False); n = len(z)
    LR = n*np.log(s_fit['ssr']/a_fit['ssr']); rng_ = np.random.default_rng(seed); LRb = []
    for _ in range(B):
        zb = sim_band(s_fit['b'], s_fit['gU'], s_fit['e'], n, rng_)
        LRb.append(n*np.log(band_search(zb, True)['ssr']/band_search(zb, False)['ssr']))
    from scipy import stats as _st
    return dict(sd_pct=100*z.std(), gL_pct=100*a_fit['gL'], gU_pct=100*a_fit['gU'], share_above=float(a_fit['shares'][0]),
                share_below=float(a_fit['shares'][1]), rho_out=float(a_fit['b'][1]), LR=LR,
                p_boot=(1 + np.sum(np.array(LRb) >= LR))/(B + 1), skew=float(_st.skew(z)))
