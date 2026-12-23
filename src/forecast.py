"""Phase 3 step 2: Task A walk-forward forecasting, temporal and held-out-prism-cluster designs,
with conformalised quantile intervals. Usage: python -I forecast.py <panel.pkl dir> <results dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')
IN, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(IN + '/panel.pkl')
P = P[P.g >= '2014-01-08'].copy()                     # 7-day warm-up for features
loc = P.groupby('Prism')[['E', 'N']].first()
km = KMeans(5, n_init=20, random_state=0).fit(loc.values)
P['cluster'] = P.Prism.map(dict(zip(loc.index, km.labels_)))
loc.assign(cluster=km.labels_).to_csv(OUT + '/prism_clusters.csv')
SEED = 0
def hgb(loss='squared_error', q=None):
    kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
              early_stopping=False, random_state=SEED)
    return HGB(loss=loss, quantile=q, **kw) if q else HGB(loss=loss, **kw)

def ridge_fit_pred(Xtr, ytr, Xte):
    med = Xtr.median().fillna(0.0); A = Xtr.fillna(med); B = Xte.fillna(med)
    mu, sd = A.mean(), A.std().replace(0, 1)
    m = Ridge(alpha=10.0).fit((A - mu) / sd, ytr)
    return m.predict((B - mu) / sd)

ALPHA = 0.1   # 90% intervals
rows, preds = [], []
for hname, k in H.items():
    y = f'y_{hname}'
    for design in ['temporal', 'heldout_cluster']:
        for (a, b) in WINDOWS:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            train_all = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]   # embargo = horizon
            test_all = P[(P.g >= a) & (P.g < b) & P[y].notna()]
            groups = [None] if design == 'temporal' else sorted(P.cluster.unique())
            for c in groups:
                tr = train_all if c is None else train_all[train_all.cluster != c]
                te = test_all if c is None else test_all[test_all.cluster == c]
                if len(te) == 0 or len(tr) < 500: continue
                base_tr, base_te = cv_pred(tr, k), cv_pred(te, k)
                out = pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'y': te[y].values, 'period': te.period.astype(str).values,
                                    'v_1d': te.v_1d.values, 'horizon': hname, 'design': design, 'window': str(a.date()), 'cluster': -1 if c is None else c})
                out['persistence'] = 0.0
                out['const_velocity'] = base_te.values
                out['inverse_velocity'] = iv_pred(te, k)
                # kinematics-informed: learn the residual over constant-velocity extrapolation
                m = hgb().fit(tr[ALL], tr[y] - base_tr); out['hgb_residual'] = base_te.values + m.predict(te[ALL])
                # same model without the kinematic prior (direct target), for the ablation of the prior
                md = hgb().fit(tr[ALL], tr[y]); out['hgb_direct'] = md.predict(te[ALL])
                out['ridge_residual'] = base_te.values + ridge_fit_pred(tr[ALL], tr[y] - base_tr, te[ALL])
                # conformalised quantile regression on the residual: last 25% of training time = calibration
                if design == 'temporal':
                    cut = tr.g.quantile(0.75); fit, cal = tr[tr.g <= cut - pd.Timedelta(hours=6 * k)], tr[tr.g > cut]
                    if len(cal) > 200 and len(fit) > 500:
                        r_fit = fit[y] - cv_pred(fit, k)
                        lo_m = hgb('quantile', ALPHA / 2).fit(fit[ALL], r_fit); hi_m = hgb('quantile', 1 - ALPHA / 2).fit(fit[ALL], r_fit)
                        bc = cv_pred(cal, k)
                        lo_c, hi_c = bc + lo_m.predict(cal[ALL]), bc + hi_m.predict(cal[ALL])
                        sc = np.maximum(lo_c - cal[y], cal[y] - hi_c).values
                        qhat = np.quantile(sc, min(1, np.ceil((len(sc) + 1) * (1 - ALPHA)) / len(sc)))
                        out['qr_lo'] = base_te.values + lo_m.predict(te[ALL]); out['qr_hi'] = base_te.values + hi_m.predict(te[ALL])
                        out['cqr_lo'] = out.qr_lo - qhat; out['cqr_hi'] = out.qr_hi + qhat
                        out['qhat'] = qhat
                        # adaptive conformal inference (Gibbs & Candes 2021) with feedback delayed by the horizon
                        gamma = 0.005; at = ALPHA; times = np.sort(out.g.unique()); hist = {}
                        lo_w = np.empty(len(out)); hi_w = np.empty(len(out)); gi = out.groupby('g').indices
                        for i, t in enumerate(times):
                            done = t - np.timedelta64(6 * k, 'h')
                            for tt in [x for x in hist if x <= done]:
                                at = at + gamma * (ALPHA - hist.pop(tt))
                            lev = float(np.clip(1 - at, 0, 1)); q = np.quantile(sc, lev) if lev < 1 else sc.max() * 2
                            ix = gi[t]; lo_w[ix] = out.qr_lo.values[ix] - q; hi_w[ix] = out.qr_hi.values[ix] + q
                            yy = out.y.values[ix]; hist[t] = float(np.mean((yy < lo_w[ix]) | (yy > hi_w[ix])))
                        out['aci_lo'] = lo_w; out['aci_hi'] = hi_w
                preds.append(out)
                print(hname, design, a.date(), c, len(tr), len(te), flush=True)
pr = pd.concat(preds, ignore_index=True)
pr.to_pickle(OUT + '/forecasts.pkl')
print('done', pr.shape)
