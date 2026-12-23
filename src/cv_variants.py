"""Constant-velocity extrapolation with different velocity windows (6 h, 1, 3, 7 days; missing values fall back to the 1-day, then 3-day velocity, then zero), and a version whose window is
chosen per test window by MAE on training-period forecast origins only (nested, no test data).
Usage: python -I cv_variants.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
VW = {'cv_6h': 'v_6h', 'cv_1d': 'v_1d', 'cv_3d': 'v_3d', 'cv_7d': 'v_7d'}
def pred(df, col, k):
    v = df[col]
    for alt in ['v_1d', 'v_3d']: v = v.fillna(df[alt])   # same fallback as the primary constant-velocity baseline
    return v.fillna(0.0).values * k / STEPS_PER_DAY
rows, chosen = [], []
for hname, k in H.items():
    y = f'y_{hname}'
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        sc = {nm: np.mean(np.abs(pred(tr, c, k) - tr[y])) for nm, c in VW.items()}
        best = min(sc, key=sc.get); chosen.append(dict(horizon=hname, window=str(a.date()), chosen=best, **{f'train_MAE_{n}': v for n, v in sc.items()}))
        o = pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'horizon': hname})
        for nm, c in VW.items(): o[nm] = pred(te, c, k)
        o['cv_tuned'] = o[best]; rows.append(o)
pd.concat(rows).to_pickle(OUT + '/forecasts_cv_variants.pkl'); pd.DataFrame(chosen).to_csv(OUT + '/cv_tuned_chosen.csv', index=False)
