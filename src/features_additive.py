"""Additive feature-group experiments for the residual boosted trees at 24 h (identical folds and settings):
A kinematic; B +rain; C +microseismic; D +spatial; E +dv/v; F all. Also Spearman correlations among kinematic features.
Usage: python -I features_additive.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
cl = pd.read_csv(W + '/prism_clusters.csv', index_col=0).cluster; P['cluster'] = P.Prism.map(cl)
SETS = {'A_kinematic': KIN, 'B_kin_rain': KIN + RAIN, 'C_kin_seismic': KIN + SEIS, 'D_kin_spatial': KIN + SPA, 'E_kin_dvv': KIN + DVV, 'F_all': ALL}
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
k, y = 4, 'y_24h'; rows = []
for design in ['temporal', 'heldout_cluster']:
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr_all = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te_all = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        for c in ([None] if design == 'temporal' else sorted(P.cluster.unique())):
            tr = tr_all if c is None else tr_all[tr_all.cluster != c]; te = te_all if c is None else te_all[te_all.cluster == c]
            if len(te) == 0 or len(tr) < 500: continue
            o = pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'y': te[y].values, 'period': te.period.astype(str).values, 'design': design, 'cluster': -1 if c is None else c,
                              'const_velocity': cv_pred(te, k).values})
            for nm, cols in SETS.items():
                o[nm] = o.const_velocity + HGB(**KW).fit(tr[cols], tr[y] - cv_pred(tr, k)).predict(te[cols])
            rows.append(o); print(design, a.date(), c, flush=True)
R = pd.concat(rows); R.to_pickle(OUT + '/forecasts_features.pkl')
out = []
for (d, per), s in list(R.groupby(['design', 'period'])) + [((d, 'all'), s) for d, s in R.groupby('design')]:
    for nm in SETS:
        e = s[nm] - s.y; out.append(dict(design=d, period=per, feature_set=nm, n=len(s), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                                         ratio_vs_cv=e.abs().mean() / (s.const_velocity - s.y).abs().mean(), ratio_vs_A=e.abs().mean() / (s.A_kinematic - s.y).abs().mean()))
pd.DataFrame(out).to_csv(OUT + '/features_additive_24h.csv', index=False)
P[KIN].corr(method='spearman').round(3).to_csv(OUT + '/kinematic_feature_spearman.csv')
