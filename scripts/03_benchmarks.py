"""Table 4: same-date VECM, same-date regression, staggered regression and symmetric band-TAR.

Runs sections 1-5 of code/pipeline.ipynb (data, pairs, model, benchmarks) and saves the
benchmark table. The band-TAR p-values use 999 residual-bootstrap replications (seed 2027).

Run from the repository root or from scripts/. Writes results/main/table4_benchmarks.csv.
"""
import json
import os

D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(D)
nb = json.load(open(os.path.join(D, 'code', 'pipeline.ipynb'), encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {'__name__': '__main__'}
for i in (0, 1, 2, 3, 5):
    exec(cells[i], G)
os.makedirs(os.path.join(D, 'results', 'main'), exist_ok=True)
G['bench'].to_csv(os.path.join(D, 'results', 'main', 'table4_benchmarks.csv'))
