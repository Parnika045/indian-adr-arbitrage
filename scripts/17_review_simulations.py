"""Review simulations: one job per call (pair, kind, replications).
The paper uses: INFY/IBN power 200, INFY/IBN size 200, INFY band 199, WIT band 199 plus
three extra WIT band runs with seed tags 1-3 and 40 replications each. Each run stops at a time cap
(240 min; 130 min for tagged runs), so the saved sample counts are 184, 118, 121, 122, 180 and 86+37+39+39.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import json, time, matplotlib
matplotlib.use('Agg')
import sys
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); os.chdir(D)
# usage: python 17_review_simulations.py PAIR KIND NREP [SEED_TAG]   (KIND: power, size or band)
PAIR, KIND, NREP = sys.argv[1], sys.argv[2], int(sys.argv[3]); TAG = sys.argv[4] if len(sys.argv) > 4 else ''
nb = json.load(open('code/pipeline.ipynb', encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3): exec(cells[i], G)
exec(cells[5].split('bench = {}')[0], G); exec(cells[9].split('fc = pd.DataFrame')[0], G)
exec(open('code/model.py', encoding='utf-8').read(), G)
OUT7 = os.path.join(D, 'results/main'); G['OUT7'] = OUT7; G['A'] = PAIR; G['KIND'] = KIND; G['NREP'] = NREP; G['TAG'] = TAG
exec(r'''
import json
d = pairs[A]; t0 = time.time()
o, (m1, r1), (m0, r0), _ = fit_w(d)
print(A, KIND, 'fitted', round(r1.llf, 2), round(r0.llf, 2), f'{time.time()-t0:.0f}s', flush=True)
fn = f'{OUT7}/mc_{KIND}_{A}{("_s" + TAG) if TAG else ""}.json'
rng = np.random.default_rng(20270100 + int(TAG)) if TAG else np.random.default_rng(20261228 + (0 if KIND == 'power' else 1 if KIND == 'size' else 2))
out = []; t1 = time.time()
def refit(y):
    mb1 = AltCloseW(y, m1.isA, m1.h, tv=True); mb0 = AltCloseW(y, m1.isA, m1.h, tv=False)
    s1 = [list(r1.params), list(r0.params[:5]) + [2e-3, r0.params[5]]]
    rb0 = fit_best(mb0, [list(r0.params), list(r1.params[:5]) + [r1.params[6]]])
    s1.append(list(rb0.params[:5]) + [1e-4, rb0.params[5]])
    rb1 = fit_best(mb1, s1)
    return mb1, rb1, mb0, rb0
def save(final=False):
    R = dict(pair=A, kind=KIND, reps=len(out), true=summ_w(m1, r1) if KIND != 'size' else summ_w(m0, r0), rows=out, done=final)
    json.dump(R, open(fn, 'w'), default=float)
for b in range(NREP):
    try:
        if KIND in ('power', 'band'): y = sim_from(m1, r1, rng)
        else: y = sim_from(m0, r0, rng)
        mb1, rb1, mb0, rb0 = refit(y)
        s = summ_w(mb1, rb1); LR = max(2*(rb1.llf - rb0.llf), 0.0)
        row = dict(hl_A=s['hl_A'], sigma_mu_pct=s['sigma_mu_pct'], PiN=s['PiN'], w=s.get('w'), sdA_pct=s['sdA_pct'], LR=LR)
        if KIND == 'band':
            ss = mb1.smooth(rb1.params); fs = mb1.filter(rb1.params)
            iA = np.where(mb1.isA == 1)[0]; iN = iA - 1; q = y[iA] - y[iN]
            z_s = q - ss.smoothed_state[1, iA] - (ss.smoothed_state[0, iA] - ss.smoothed_state[0, iN])
            z_f = (q - fs.filtered_state[1, iA] - (fs.filtered_state[0, iA] - fs.filtered_state[0, iN]))[250:]
            for lab, z in (('s', z_s), ('f', z_f)):
                sf = band_search(z, True); af = band_search(z, False)
                row['LR_band_' + lab] = len(z)*np.log(sf['ssr']/af['ssr']); row['gU_' + lab] = af['gU']; row['gL_' + lab] = af['gL']
        out.append(row)
    except Exception as ex:
        print('  rep failed', repr(ex)[:120], flush=True)
    if (b + 1) % 10 == 0:
        save(); print(f'  {A} {KIND} {b+1}/{NREP} ({(time.time()-t1)/60:.1f} min)', flush=True)
    if time.time() - t1 > 170*60: print('time cap reached', flush=True); break
save(True); print('DONE', A, KIND, len(out), flush=True)
''', G)
