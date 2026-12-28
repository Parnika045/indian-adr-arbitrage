"""Job F1: band tests under the w model, smoothed and real time (Table 5)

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
OUT7 = os.path.join(D, 'results_v7'); os.makedirs(OUT7, exist_ok=True); G['OUT7'] = OUT7
exec(r'''
import json
RES = {}
def save(): json.dump(RES, open(f'{OUT7}/jobF1_band.json', 'w'), indent=1, default=float)
BURN = 250
for a, d in pairs.items():
    t0 = time.time(); o, (m1, r1), _, _ = fit_w(d)
    ss = m1.smooth(r1.params); fs = m1.filter(r1.params)
    iN = o.index[o.is_adr == 0].values; iA = o.index[o.is_adr == 1].values; q = d.q.values
    z_s = q - ss.smoothed_state[1, iA] - (ss.smoothed_state[0, iA] - ss.smoothed_state[0, iN])
    z_f = (q - fs.filtered_state[1, iA] - (fs.filtered_state[0, iA] - fs.filtered_state[0, iN]))[BURN:]
    RES[a] = {'sd_q_minus_mu_pct': 100*(q - ss.smoothed_state[1, iA]).std(), 'sd_e_hat_pct': 100*(ss.smoothed_state[0, iA] - ss.smoothed_state[0, iN]).std(),
              'smoothed': band_test(z_s), 'filtered': band_test(z_f)}
    save(); print(a, json.dumps(RES[a], default=lambda x: round(float(x), 4)), f'{time.time()-t0:.0f}s', flush=True)
print('JOB F1 DONE')
''', G)
