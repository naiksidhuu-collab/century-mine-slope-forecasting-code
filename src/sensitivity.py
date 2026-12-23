"""Hyperparameter sensitivity of the residual boosted-tree model (24 h, chronological design).
One setting changed at a time from the fixed defaults. Usage: python -I sensitivity.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
BASE = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
VARIANTS = [('default', {})] + [(f'{k}={v}', {k: v}) for k, vs in
            [('learning_rate', [0.02, 0.1]), ('max_leaf_nodes', [15, 63]), ('min_samples_leaf', [20, 100]),
             ('max_iter', [200, 800]), ('l2_regularization', [0.0, 10.0])] for v in vs]
k = 4; y = 'y_24h'; rows = []
for name, ch in VARIANTS:
    kw = {**BASE, **ch}; errs = []
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        m = HGB(early_stopping=False, random_state=0, **kw).fit(tr[ALL], tr[y] - cv_pred(tr, k))
        cv = cv_pred(te, k)
        errs.append(pd.DataFrame({'period': te.period.astype(str).values, 'ml': np.abs(cv + m.predict(te[ALL]) - te[y]).values, 'cv': np.abs(cv - te[y]).values}))
    E = pd.concat(errs); r = {'setting': name}
    for per, s in list(E.groupby('period')) + [('all', E)]:
        r[f'MAE_{per}'] = s.ml.mean(); r[f'ratio_vs_cv_{per}'] = s.ml.mean() / s.cv.mean()
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(OUT + '/sensitivity_hgb_24h.csv', index=False)
