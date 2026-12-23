"""Validation-design sensitivity for the 24 h residual boosted trees against constant velocity: (1) all test windows
boundaries moved one week later (the first window, 1-8 Feb, is kept, so the test period itself is unchanged and only the
training cut-offs move), (2) fortnightly test windows (the last one runs to the end of the test period, 7 Aug), (3)
sliding 28-day training instead of expanding training. Every scheme covers the same test origins (1 Feb to 7 Aug 2014).
Writes the start and end of every test window, with the first and last origin and counts, to window_sensitivity_windows.csv.
Usage: python -I window_sensitivity.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
k, y = 4, 'y_24h'
shifted = [(str((pd.Timestamp(a) + pd.Timedelta('7D')).date()), str((pd.Timestamp(b) + pd.Timedelta('7D')).date())) for a, b in WINDOWS]
shifted[-1] = (shifted[-1][0], '2014-08-07')
fort = [(str(d.date()), str((d + pd.Timedelta('14D')).date())) for d in pd.date_range('2014-02-01', '2014-07-31', freq='14D')]
fort[-1] = (fort[-1][0], '2014-08-07')   # the 14-day grid ends on 2 Aug; extend the last window to the end of the test period
DESIGNS = {'main (expanding, 7 windows)': (WINDOWS, None), 'windows shifted +7 days': ([('2014-02-01', shifted[0][0])] + shifted, None),
           'fortnightly windows': (fort, None), 'sliding 28-day training': (WINDOWS, 28)}
rows, wrows = [], []
for name, (wins, slide) in DESIGNS.items():
    errs = []
    for a, b in wins:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]
        if slide: tr = tr[tr.g > a - pd.Timedelta(hours=6 * k) - pd.Timedelta(days=slide)]
        te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        wrows.append(dict(design=name, window_start=str(a.date()), window_end=str(b.date()), first_origin=te.g.min(), last_origin=te.g.max(), n_test=len(te), n_train=len(tr),
                          used=bool(len(te) and len(tr) >= 500), **{f'n_{p}': int((te.period == p).sum()) for p in ['pre_failure', 'failure_accel', 'post_failure']}))
        if len(te) == 0 or len(tr) < 500: continue
        cv = cv_pred(te, k); m = HGB(**KW).fit(tr[ALL], tr[y] - cv_pred(tr, k))
        errs.append(pd.DataFrame({'period': te.period.astype(str).values, 'ml': np.abs(cv + m.predict(te[ALL]) - te[y]).values, 'cv': np.abs(cv - te[y]).values}))
    E = pd.concat(errs)
    for per, s in list(E.groupby('period')) + [('all', E)]:
        rows.append(dict(design=name, period=per, n=len(s), MAE_hgb_residual=s.ml.mean(), MAE_cv=s.cv.mean(), ratio=s.ml.mean() / s.cv.mean()))
    print(name, flush=True)
pd.DataFrame(rows).to_csv(OUT + '/window_sensitivity_24h.csv', index=False)
WR = pd.DataFrame(wrows); WR.to_csv(OUT + '/window_sensitivity_windows.csv', index=False)
pd.set_option('display.width', 250); print(WR.to_string())
