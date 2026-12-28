"""Parametric bootstrap of the w model, one pair per run (Table 3 intervals). Set A to INFY, WIT, HDB, IBN or RDY.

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
exec(cells[5].split('bench = {}')[0], G); exec(cells[9].split('fc = pd.DataFrame')[0], G)
exec(open('review_common.py', encoding='utf-8').read(), G)
OUT7 = os.path.join(D, 'results_v7'); os.makedirs(OUT7, exist_ok=True); G['OUT7'] = OUT7; G['A'] = 'INFY'
exec(r'''
import json
d = pairs[A]; t0 = time.time(); o, (m1, r1), _, _ = fit_w(d); print(A, 'fitted', round(r1.llf, 2), f'{time.time()-t0:.0f}s', flush=True)
rng = np.random.default_rng(SEED); out = []; t1 = time.time()
for b in range(199):
    try:
        y = sim_from(m1, r1, rng); mb = AltCloseW(y, m1.isA, m1.h, tv=True)
        rb = mb.fit(start_params=r1.params, method='lbfgs', maxiter=100, disp=False); s = summ_w(mb, rb)
        out.append([s['hl_A'], s['PiN'], s['sigma_mu_pct'], s['sdA_pct'], s['w']])
    except Exception as ex: print('  rep failed', ex)
    if (b + 1) % 20 == 0: print(f'  {A} {b+1}/199 ({(time.time()-t1)/60:.1f} min)', flush=True)
    if time.time() - t1 > 40*60: print(f'  {A}: cap reached at {len(out)} reps', flush=True); break
B = np.array(out); R = {'reps': len(B)}
for j, c in enumerate(['hl_A', 'PiN', 'sigma_mu_pct', 'sdA_pct', 'w']):
    R[c + '_p05'] = float(np.quantile(B[:, j], .05)); R[c + '_p95'] = float(np.quantile(B[:, j], .95))
json.dump(R, open(f'{OUT7}/boot_{A}.json', 'w'), indent=1); print(A, R, flush=True)
''', G)
