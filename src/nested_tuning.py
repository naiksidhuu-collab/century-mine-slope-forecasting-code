"""Nested chronological tuning of the residual boosted trees. For every outer test window (and held-out cluster),
hyperparameters are chosen on an inner split of the training data only: inner-fit = training rows up to the 80th
percentile of training time minus the horizon embargo, inner-validation = the later 20%. The chosen setting is then
refitted on all training rows. Usage: python -I nested_tuning.py <work dir> <out dir>"""
import sys, os, itertools, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
cl = pd.read_csv(W + '/prism_clusters.csv', index_col=0).cluster; P['cluster'] = P.Prism.map(cl)
SPACE = list(itertools.product([0.02, 0.05, 0.1], [15, 31, 63], [20, 40, 100]))   # learning rate, leaves, min samples per leaf
def model(lr, leaves, msl): return HGB(max_iter=400, learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=1.0, early_stopping=False, random_state=0)
rows, chosen = [], []
for hname, k in H.items():
    y = f'y_{hname}'
    for design in (['temporal', 'heldout_cluster'] if hname == '24h' else ['temporal']):
        for a, b in WINDOWS:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            tr_all = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te_all = P[(P.g >= a) & (P.g < b) & P[y].notna()]
            for c in ([None] if design == 'temporal' else sorted(P.cluster.unique())):
                tr = tr_all if c is None else tr_all[tr_all.cluster != c]; te = te_all if c is None else te_all[te_all.cluster == c]
                if len(te) == 0 or len(tr) < 500: continue
                cut = tr.g.quantile(0.8); fi = tr[tr.g <= cut - pd.Timedelta(hours=6 * k)]; va = tr[tr.g > cut]
                score = {}
                for s in SPACE:
                    m = model(*s).fit(fi[ALL], fi[y] - cv_pred(fi, k))
                    score[s] = np.mean(np.abs(cv_pred(va, k) + m.predict(va[ALL]) - va[y]))
                best = min(score, key=score.get)
                m = model(*best).fit(tr[ALL], tr[y] - cv_pred(tr, k))
                chosen.append(dict(horizon=hname, design=design, window=str(a.date()), cluster=-1 if c is None else c, learning_rate=best[0], leaves=best[1], min_samples_leaf=best[2], inner_val_MAE=score[best]))
                rows.append(pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'horizon': hname, 'design': design, 'cluster': -1 if c is None else c,
                                          'hgb_residual_tuned': cv_pred(te, k).values + m.predict(te[ALL])}))
                print(hname, design, a.date(), c, best, flush=True)
pd.concat(rows).to_pickle(OUT + '/forecasts_tuned.pkl'); pd.DataFrame(chosen).to_csv(OUT + '/tuning_chosen.csv', index=False)
