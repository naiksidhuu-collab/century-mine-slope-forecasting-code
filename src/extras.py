"""Phase 3 step 4: Task B risk classification, Task C inverse-velocity case study, feature-group ablation, SHAP.
Usage: python -I extras.py <panel dir> <results dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, HistGradientBoostingClassifier as HGC
from sklearn.metrics import average_precision_score, roc_auc_score
warnings.filterwarnings('ignore')
IN, OUT = sys.argv[1], sys.argv[2]
PARTS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['B', 'C', 'ablation', 'shap']
P = pd.read_pickle(IN + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)

# ---------------- Task B: will mean velocity over the next 24 h exceed a threshold?
k = 4; rows = []; allp = []
for thr in ((2, 10, 50) if 'B' in PARTS else ()):
    lab = f'exc_{thr}'; P[lab] = np.where(P.vfut_24h.notna(), (P.vfut_24h > thr).astype(float), np.nan)
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[lab].notna()]; te = P[(P.g >= a) & (P.g < b) & P[lab].notna()]
        if tr[lab].nunique() < 2 or len(te) == 0: continue
        clf = HGC(**KW).fit(tr[ALL], tr[lab])
        # alarm threshold fixed on training data at a 5% false-alarm rate
        p_tr = clf.predict_proba(tr[ALL])[:, 1]; v_tr = tr.v_1d.fillna(-1e9)
        th_ml = np.quantile(p_tr[tr[lab] == 0], 0.95); th_v = np.quantile(v_tr[tr[lab] == 0], 0.95)
        allp.append(pd.DataFrame({'thr': thr, 'window': str(a.date()), 'period': te.period.astype(str).values, 'Prism': te.Prism.values, 'g': te.g.values,
                                  'y': te[lab].values, 'p_ml': clf.predict_proba(te[ALL])[:, 1], 'v_now': te.v_1d.fillna(-1e9).values,
                                  'alarm_ml': clf.predict_proba(te[ALL])[:, 1] > th_ml, 'alarm_v': te.v_1d.fillna(-1e9).values > th_v}))
B = pd.concat(allp) if allp else pd.DataFrame(columns=['thr','period'])
for (thr, per), s in list(B.groupby(['thr', 'period'])) + [((t, 'all'), s) for t, s in B.groupby('thr')]:
    if s.y.nunique() < 2: rows.append(dict(threshold_mm_day=thr, period=per, n=len(s), positives=int(s.y.sum()))); continue
    r = dict(threshold_mm_day=thr, period=per, n=len(s), positives=int(s.y.sum()), base_rate=s.y.mean())
    for nm, sc, al in [('ml', 'p_ml', 'alarm_ml'), ('velocity_now', 'v_now', 'alarm_v')]:
        r[f'PR_AUC_{nm}'] = average_precision_score(s.y, s[sc]); r[f'ROC_AUC_{nm}'] = roc_auc_score(s.y, s[sc])
        r[f'recall_{nm}'] = s.loc[s.y == 1, al].mean(); r[f'false_alarm_{nm}'] = s.loc[s.y == 0, al].mean()
    rows.append(r)
TB = pd.DataFrame(rows)
if 'B' in PARTS: TB.to_csv(OUT + '/metrics_taskB.csv', index=False)
print(TB.round(3).to_string())

# ---------------- Task C: inverse-velocity failure-time forecasts before the 23 Feb onset (single event)
onset = pd.Timestamp('2014-02-23')
pre = P[(P.g >= '2014-02-12') & (P.g < onset)]
movers = pre.groupby('Prism').v_1d.max().nlargest(15).index if 'C' in PARTS else []
rowsC = []
for p in movers:
    s = P[(P.Prism == p) & (P.g >= '2014-02-08') & (P.g < onset)].set_index('g')
    for t in s.index[s.index >= '2014-02-14']:
        w = s.loc[t - pd.Timedelta('3D'):t]
        w = w[w.v_1d > 3 * NOISE_V]
        if len(w) < 6: continue
        x = (w.index - t).total_seconds().values / 86400; u = 1 / w.v_1d.values
        bb, aa = np.polyfit(x, u, 1); r2 = np.corrcoef(x, u)[0, 1] ** 2
        tf = t + pd.Timedelta(days=-aa / bb) if bb < 0 else pd.NaT
        rowsC.append(dict(Prism=p, t_forecast=t, v_now=s.loc[t, 'v_1d'], slope=bb, r2=r2, predicted_failure=tf,
                          error_days=(tf - onset).total_seconds() / 86400 if pd.notna(tf) else np.nan))
TC = pd.DataFrame(rowsC, columns=['Prism','t_forecast','v_now','slope','r2','predicted_failure','error_days'])
if 'C' in PARTS: TC.to_csv(OUT + '/taskC_inverse_velocity.csv', index=False)
TC['days_before_onset'] = (onset - pd.to_datetime(TC.t_forecast)).dt.total_seconds() / 86400
summ = TC.groupby(pd.cut(TC.days_before_onset, [0, 1, 2, 3, 5, 7, 9])).agg(n=('Prism', 'size'), share_accel=('slope', lambda x: (x < 0).mean()),
                                                                        median_err_days=('error_days', 'median'), mad_err=('error_days', lambda x: (x - x.median()).abs().median()))
if 'C' in PARTS: print(summ.round(2)); summ.to_csv(OUT + '/taskC_summary.csv')

# ---------------- Ablation: drop one feature group at a time (temporal design, 24 h, residual model)
y = 'y_24h'; res = []
# review 3: also drop all exogenous groups at once ('exogenous': rain, seismic, dv/v) and the two groups whose real-time
# availability is not documented ('seismic+dvv'), so the main results can be checked with kinematic and spatial features only
DROPS = {None: [], **{g: GROUPS[g] for g in GROUPS}, 'seismic+dvv': SEIS + DVV, 'exogenous': RAIN + SEIS + DVV}
for drop in (list(DROPS) if 'ablation' in PARTS else []):
    feats = [f for f in ALL if f not in DROPS[drop]]
    errs = []
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=24)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        m = HGB(**KW).fit(tr[feats], tr[y] - cv_pred(tr, k))
        e = cv_pred(te, k) + m.predict(te[feats]) - te[y]
        errs.append(pd.DataFrame({'period': te.period.astype(str).values, 'ae': np.abs(e.values)}))
    E = pd.concat(errs)
    r = {'dropped': drop or 'none', 'MAE_all': E.ae.mean()}; r.update({f'MAE_{k_}': v for k_, v in E.groupby('period').ae.mean().items()}); res.append(r)
AB = pd.DataFrame(res)
if res: AB.to_csv(OUT + '/ablation_taskA_24h.csv', index=False); print(AB.round(3).to_string())

# ---------------- SHAP for the residual model trained up to the failure onset and up to 1 Apr
import shap
for cut, lo, hi in [] if 'shap' not in PARTS else [('2014-02-23', '2014-02-23', '2014-04-01'), ('2014-04-01', '2014-04-01', '2014-08-07')]:
    tr = P[(P.g <= pd.Timestamp(cut) - pd.Timedelta(hours=24)) & P[y].notna()]
    te = P[(P.g >= lo) & (P.g < hi) & P[y].notna()].sample(n=min(3000, (P.g >= lo).sum()), random_state=0)
    m = HGB(**KW).fit(tr[ALL], tr[y] - cv_pred(tr, k))
    sv = shap.TreeExplainer(m).shap_values(te[ALL])
    imp = pd.Series(np.abs(sv).mean(0), index=ALL).sort_values(ascending=False)
    imp.to_csv(OUT + f'/shap_mean_abs_train_to_{cut}.csv'); print('SHAP', cut); print(imp.head(12).round(3))
    np.save(OUT + f'/shap_values_{cut}.npy', sv); te[ALL].to_pickle(OUT + f'/shap_X_{cut}.pkl')
