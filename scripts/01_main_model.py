"""Job E: main w model - Table 3 estimates, LR tests, smoothed states, Table 2, encompassing (Table B.4), reverting-mu variant, forecasts (Table 6), figures

Run from the repository root or from scripts/; paths are relative to the repository root.
"""
import os
import json, os, time, matplotlib
matplotlib.use('Agg')
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); os.chdir(D)
nb = json.load(open('code/pipeline.ipynb', encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3): exec(cells[i], G)
exec(cells[5].split('bench = {}')[0], G); exec(cells[9].split('fc = pd.DataFrame')[0], G)
exec(open('code/model.py', encoding='utf-8').read(), G)
OUT7 = os.path.join(D, 'results/main'); os.makedirs(OUT7, exist_ok=True); G['OUT7'] = OUT7
FIGD = os.path.join(D, 'results', 'figures'); os.makedirs(FIGD, exist_ok=True); G['FIGD'] = FIGD
exec(r'''
import json
from scipy import stats
RES = {}; SMOOTH = {}
def save(): json.dump(RES, open(f'{OUT7}/jobE_main.json', 'w'), indent=1, default=float)
for a, d in pairs.items():
    t0 = time.time(); o, (m1, r1), (m0, r0), (c0, c1) = fit_w(d)
    LR = 2*(r1.llf - r0.llf); s = summ_w(m1, r1)
    s.update(LR_mu=LR, p_mix=0.5*stats.chi2.sf(max(LR, 0), 1), p_chi2=stats.chi2.sf(max(LR, 0), 1), llf_fixed=r0.llf, hl_A_fixed=summ_w(m0, r0)['hl_A'],
             llf_clock=c1.llf, LR_w_vs_clock=2*(r1.llf - c1.llf), aic_gain_mu=r0.aic - r1.aic, params=list(r1.params), params_fixed=list(r0.params))
    ss = m1.smooth(r1.params); fs = m1.filter(r1.params)
    iN = o.index[o.is_adr == 0].values; iA = o.index[o.is_adr == 1].values
    S = pd.DataFrame({'date': d.date.values, 'q': d.q.values, 'mu': ss.smoothed_state[1, iA], 'uA': ss.smoothed_state[2, iA], 'uN': ss.smoothed_state[3, iA],
                      'e_hat': ss.smoothed_state[0, iA] - ss.smoothed_state[0, iN],
                      'mu_filt': fs.filtered_state[1, iA], 'e_filt': fs.filtered_state[0, iA] - fs.filtered_state[0, iN]})
    S['adr'] = a; SMOOTH[a] = S
    yr = pd.to_datetime(S.date).dt.year; vq = S.q.var()
    s.update(mu_mean_1418=100*S.mu[(yr >= 2014) & (yr <= 2018)].mean(), mu_mean_2226=100*S.mu[(yr >= 2022) & (yr <= 2026)].mean(),
             vshare_mu=S.mu.var()/vq, vshare_mu_uN=(S.mu - S.uN).var()/vq)
    rng = np.random.default_rng(SEED + 7); sims = []
    for k in range(40):
        y = sim_from(m1, r1, rng); ds = pd.DataFrame({'date': d.date.values, 'ln': y[iN], 'la': y[iA]}); ds['q'] = ds.la - ds.ln
        sd = same_date_vecm(ds); sims.append([sd['sd_half_life_days'], sd['sd_GG_ADR']])
    Sm = np.array(sims); obs = same_date_vecm(d)
    s.update(enc_obs_hl=obs['sd_half_life_days'], enc_hl_med=np.median(Sm[:, 0]), enc_hl_q05=np.quantile(Sm[:, 0], .05), enc_hl_q95=np.quantile(Sm[:, 0], .95),
             enc_obs_GG=obs['sd_GG_ADR'], enc_GG_med=np.median(Sm[:, 1]), enc_GG_q05=np.quantile(Sm[:, 1], .05), enc_GG_q95=np.quantile(Sm[:, 1], .95))
    if s['sigma_mu_pct'] > 1e-3:
        mo = AltCloseW(o.y, o.is_adr, o.h_next, tv=True, ou_mu=True); bp = list(r1.params)
        ro = fit_best(mo, [bp[:6] + [km, bp[6]] for km in (1e-3, 0.01, 0.05)])
        s.update(ou_llf=ro.llf, ou_LR=2*(ro.llf - r1.llf), ou_kappa_mu=dict(zip(mo.param_names, ro.params))['kappa_mu'], ou_hl_A=summ_w(mo, ro)['hl_A'])
    RES[a] = s; save()
    print(a, {k: (round(float(v), 4) if not isinstance(v, list) else '') for k, v in s.items()}, f'{time.time()-t0:.0f}s', flush=True)
pd.concat(SMOOTH.values()).to_csv(f'{OUT7}/smoothed_states_w.csv', index=False)
for a, d in pairs.items():
    t0 = time.time(); RES[a]['oos'] = oos_w(d); save(); print(a, 'oos', {k: round(float(v), 4) for k, v in RES[a]['oos'].items()}, f'{time.time()-t0:.0f}s', flush=True)
import matplotlib.pyplot as plt
plt.rcParams.update({'savefig.dpi': 300, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(len(pairs), 1, figsize=(7.2, 1.7*len(pairs)), sharex=True, layout='constrained')
for ax, a in zip(axes, pairs):
    S = SMOOTH[a]; ax.plot(pd.to_datetime(S.date), 100*S.q, color='#B0B0B0', lw=0.5, label='Same-date premium')
    ax.plot(pd.to_datetime(S.date), 100*S.mu, color='#1f4e9c', lw=1.4, label='Smoothed slow premium $\\mu_t$')
    ax.axhline(0, color='black', lw=0.5); ax.set_ylabel(f'{a}\n(%)'); ax.grid(axis='y', color='#EEEEEE', lw=0.6)
axes[0].legend(loc='upper right', frameon=False, fontsize=8, ncols=2); axes[-1].set_xlabel('Date')
plt.savefig(f'{FIGD}/fig1_premium_and_slow_component.png', bbox_inches='tight'); plt.close()
bench = {a: same_date_vecm(d) for a, d in pairs.items()}
cmp = pd.DataFrame({'Same-date VECM: ADR share (Gonzalo–Granger)': {a: bench[a]['sd_GG_ADR'] for a in pairs},
                    'Continuous-time model: NSE share of pricing-error variance ($\\Pi_N$)': {a: RES[a]['PiN'] for a in pairs}})
fig, ax = plt.subplots(figsize=(6, 3.2), layout='constrained'); yy = np.arange(len(cmp))
ax.scatter(cmp.iloc[:, 0], yy, marker='o', facecolors='white', edgecolors='#7F7F7F', s=45, label=cmp.columns[0], zorder=3)
ax.scatter(cmp.iloc[:, 1], yy, marker='D', color='#1f4e9c', s=40, label=cmp.columns[1], zorder=3)
for i in range(len(cmp)): ax.plot(cmp.iloc[i, :2], [i, i], color='#CCCCCC', lw=1, zorder=1)
ax.set_yticks(yy, cmp.index); ax.set_xlim(-0.03, 1.03); ax.set_xlabel('Share')
ax.grid(axis='x', color='#EEEEEE'); fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', frameon=False, fontsize=8)
plt.savefig(f'{FIGD}/fig2_price_discovery_comparison.png', bbox_inches='tight'); plt.close()
print('JOB E DONE')
''', G)
