"""Operational metrics for the illustrative 24 h exceedance task (thresholds 2, 10, 50 mm/day are illustrative, not
mine alarm levels). Uses the same classifiers and training-set alarm thresholds as extras.py (5% training false-alarm
rate). Reports precision, recall, F1, false alarms per prism-day, missed-event rate and detection delay, where an
event is a run of consecutive valid exceedance labels for one prism and delay is the time from the event's first
origin to its first alarm. Usage: python -I alarms_revision.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
k = 4; allp = []
for thr in (2, 10, 50):
    lab = f'exc_{thr}'; P[lab] = np.where(P.vfut_24h.notna(), (P.vfut_24h > thr).astype(float), np.nan)
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[lab].notna()]; te = P[(P.g >= a) & (P.g < b) & P[lab].notna()]
        if tr[lab].nunique() < 2 or len(te) == 0: continue
        clf = HGC(**KW).fit(tr[ALL], tr[lab]); p_tr = clf.predict_proba(tr[ALL])[:, 1]; v_tr = tr.v_1d.fillna(-1e9)
        th_ml = np.quantile(p_tr[tr[lab] == 0], 0.95); th_v = np.quantile(v_tr[tr[lab] == 0], 0.95)
        p = clf.predict_proba(te[ALL])[:, 1]
        allp.append(pd.DataFrame({'thr': thr, 'period': te.period.astype(str).values, 'Prism': te.Prism.values, 'g': te.g.values, 'y': te[lab].values,
                                  'p_ml': p, 'v_now': te.v_1d.fillna(-1e9).values, 'alarm_ml': p > th_ml, 'alarm_v': te.v_1d.fillna(-1e9).values > th_v}))
B = pd.concat(allp).sort_values(['thr', 'Prism', 'g'])
# events: consecutive positive labels (gap <= 6 h between valid origins) per prism
B['new_event'] = (B.y == 1) & ~((B.groupby(['thr', 'Prism']).y.shift(1) == 1) & (B.groupby(['thr', 'Prism']).g.diff() <= pd.Timedelta('6h')))
B['event_id'] = B.new_event.cumsum().where(B.y == 1)
rows = []
for (thr, per), s in list(B.groupby(['thr', 'period'])) + [((t, 'all'), s) for t, s in B.groupby('thr')]:
    prism_days = len(s) / 4.0
    r = dict(threshold_mm_day=thr, period=per, n=len(s), positives=int(s.y.sum()), events=int(s.event_id.nunique()), prism_days=prism_days)
    for nm, al, sc in [('ml', 'alarm_ml', 'p_ml'), ('velocity_now', 'alarm_v', 'v_now')]:
        tp = int((s[al] & (s.y == 1)).sum()); fp = int((s[al] & (s.y == 0)).sum()); fn = int((~s[al] & (s.y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / (tp + fn) if tp + fn else np.nan
        ev = s[s.y == 1].groupby('event_id')
        det = ev.apply(lambda e: e[al].any()); delay = ev.apply(lambda e: (e.g[e[al]].min() - e.g.min()).total_seconds() / 3600 if e[al].any() else np.nan)
        r.update({f'precision_{nm}': prec, f'recall_{nm}': rec, f'F1_{nm}': 2 * prec * rec / (prec + rec) if prec and rec else np.nan,
                  f'PR_AUC_{nm}': average_precision_score(s.y, s[sc]) if s.y.nunique() == 2 else np.nan,
                  f'false_alarms_per_prism_day_{nm}': fp / prism_days, f'missed_event_rate_{nm}': 1 - det.mean() if len(det) else np.nan,
                  f'median_detection_delay_h_{nm}': delay.median() if len(det) else np.nan})
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT + '/alarms_revision.csv', index=False)
pd.set_option('display.width', 250); print(pd.DataFrame(rows).round(3).T)
