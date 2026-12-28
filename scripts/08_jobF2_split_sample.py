"""Job F2: split-sample w-model estimates (Table B.5)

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
fn = f'{OUT7}/jobF2_split.json'
RES = json.load(open(fn)) if os.path.exists(fn) else {}
print('already saved:', {a: list(v) for a, v in RES.items()})
def save(): json.dump(RES, open(fn, 'w'), indent=1, default=float)
for a, d in pairs.items():
    for lab, dd in (('2014_2019', d[d.date < '2020-01-01'].reset_index(drop=True)), ('2020_2026', d[d.date >= '2020-01-01'].reset_index(drop=True))):
        if lab in RES.get(a, {}): continue
        t0 = time.time(); o, (m1, r1), (m0, r0), _ = fit_w(dd)
        RES.setdefault(a, {})[lab] = dict(n=len(dd), LR_mu=2*(r1.llf - r0.llf), **summ_w(m1, r1))
        save(); print(a, lab, {k: round(float(v), 4) for k, v in RES[a][lab].items()}, f'{time.time()-t0:.0f}s', flush=True)
print('JOB F2 DONE')
''', G)
