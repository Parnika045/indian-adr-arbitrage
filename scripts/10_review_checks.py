"""Robustness checks added after review (results in results/main/review_checks.json).

1. H6 conversion-flow regression: moving-block bootstrap of whole quarters (block length 4,
   4,999 replications) and a version with firm-specific linear trends (Table 7, last two rows).
2. 2017 HDFC Bank RBI event: placebo-date distribution of the 20-day mean change (Section 7.1).
3. Wipro ADR: actual traded prices, undoing Yahoo's split adjustments (footnote on tick size).
4. RMSE gains of the model over the ARIMA(1,1,1) benchmark (Section 6.5).

Run from the repository root or from scripts/.
"""
import json, os
import numpy as np
import pandas as pd

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(D, 'results/main')
RES = {}

# ---------- 1. H6: baseline FE, block bootstrap, firm trends ----------
P = pd.read_csv(os.path.join(OUT, 'receipt_supply_panel.csv'), parse_dates=['quarter_end'])
d = P[~P.merger.astype(bool) & P.d_dr.notna()
      & ~((P.adr == 'IBN') & (P.quarter_end == '2025-12-31'))].copy()


def fe_ols(df, X, trend=False):
    df = df.copy()
    cols = list(X)
    if trend:
        t0 = df.quarter_end.min()
        df['tt'] = (df.quarter_end - t0).dt.days / 91.3
        for a in df.adr.unique():
            df[f'tr_{a}'] = np.where(df.adr == a, df.tt, 0.0)
        cols += [f'tr_{a}' for a in df.adr.unique()]
    Y = df.d_dr - df.groupby('adr').d_dr.transform('mean')
    Z = df[cols] - df.groupby('adr')[cols].transform('mean')
    b = np.linalg.lstsq(Z.values, Y.values, rcond=None)[0]
    return dict(zip(cols, b))


base = fe_ols(d, ['mu_pos', 'mu_neg'])
Q = np.sort(d.quarter_end.unique())
nQ, L = len(Q), 4
rng = np.random.default_rng(2027)
by_q = {q: d[d.quarter_end == q] for q in Q}


def block_sample():
    starts = rng.integers(0, nQ - L + 1, size=int(np.ceil(nQ / L)))
    qs = np.concatenate([Q[s:s + L] for s in starts])[:nQ]
    return pd.concat([by_q[q] for q in qs], ignore_index=True)


bs = np.array([[r['mu_pos'], r['mu_neg']] for r in
               (fe_ols(block_sample(), ['mu_pos', 'mu_neg']) for _ in range(4999))])
for j, k in enumerate(['mu_pos', 'mu_neg']):
    c = bs[:, j] - bs[:, j].mean()
    RES[f'H6_boot_{k}'] = dict(est=base[k], se=float(bs[:, j].std()),
                               ci95=[float(np.quantile(bs[:, j], .025)), float(np.quantile(bs[:, j], .975))],
                               p_two_sided=float((np.abs(c) >= abs(base[k])).mean()), reps=len(bs))

tr = fe_ols(d, ['mu_pos', 'mu_neg'], trend=True)
RES['H6_trend'] = {k: float(tr[k]) for k in ('mu_pos', 'mu_neg')}
bt = np.array([[r['mu_pos'], r['mu_neg']] for r in
               (fe_ols(block_sample(), ['mu_pos', 'mu_neg'], trend=True) for _ in range(1999))])
RES['H6_trend'].update(se_neg=float(bt[:, 1].std()),
                       ci95_neg=[float(np.quantile(bt[:, 1], .025)), float(np.quantile(bt[:, 1], .975))],
                       p_neg=float((np.abs(bt[:, 1] - bt[:, 1].mean()) >= abs(tr['mu_neg'])).mean()),
                       se_pos=float(bt[:, 0].std()))

# ---------- 2. 2017 HDB event: placebo dates ----------
S = pd.read_csv(os.path.join(OUT, 'smoothed_states_w.csv'), parse_dates=['date'])
H = S[S.adr == 'HDB'].reset_index(drop=True)
q = 100 * H.q.values
ev = int(np.where(H.date == '2017-02-17')[0][0])


def stat(t):
    return q[t:t + 20].mean() - q[t - 20:t].mean()


obs = stat(ev)
pl = np.array([stat(t) for t in range(20, len(q) - 20) if abs(t - ev) > 40])
RES['event_placebo'] = dict(obs=float(obs), n_placebo=len(pl), share_as_low=float((pl <= obs).mean()),
                            share_abs_as_large=float((np.abs(pl) >= abs(obs)).mean()),
                            p05=float(np.quantile(pl, .05)), p01=float(np.quantile(pl, .01)), min=float(pl.min()))

# ---------- 3. Wipro actual traded ADR price ----------
_cwd = os.getcwd(); os.chdir(D)
exec(open('code/get_prices.py', encoding='utf-8').read())   # downloads the price file if missing, then checks it
ensure_prices(); os.chdir(_cwd)
R = pd.read_csv(os.path.join(D, 'data/adr_history_raw.csv'), parse_dates=['date'])
w = R[['date', 'WIT|Close', 'WIT|Stock Splits']].dropna(subset=['WIT|Close']).sort_values('date').reset_index(drop=True)
sp = w['WIT|Stock Splits'].replace(0, 1).fillna(1).values
fut = np.append(np.cumprod(sp[::-1])[::-1][1:], 1.0)   # product of splits strictly after each date
w['actual'] = w['WIT|Close'] * fut
w = w[(w.date >= '2014-01-02') & (w.date <= '2026-12-23')]
RES['WIT_price'] = dict(adj_min=float(w['WIT|Close'].min()), adj_max=float(w['WIT|Close'].max()),
                        act_min=float(w.actual.min()), act_max=float(w.actual.max()),
                        tick_pct_max=float(100 * 0.01 / w.actual.min()), tick_pct_min=float(100 * 0.01 / w.actual.max()),
                        tick_pct_median=float(100 * 0.01 / w.actual.median()))

# ---------- 4. RMSE gains over ARIMA ----------
E = json.load(open(os.path.join(OUT, 'jobE_main.json')))
RES['arima_gain_pct'] = {a: float(100 * (1 - E[a]['oos']['RMSE_model'] / E[a]['oos']['RMSE_ARIMA'])) for a in E}

json.dump(RES, open(os.path.join(OUT, 'review_checks.json'), 'w'), indent=1, default=float)
print(json.dumps(RES, indent=1, default=float))
