"""Confusion counts for the illustrative 24 h exceedance task, by threshold and regime (major revision, comment 4).
Rules: 'ml' and 'velocity' as in alarms_revision.py (thresholds at a 5% false-alarm rate among training negatives; the
classifier's from its in-sample training probabilities). Added check 'ml_heldout_threshold': the classifier is fitted on
the first 75% of the training period (ending one horizon before the rest) and its threshold is set at a 5% false-alarm rate
on the last 25%, i.e. on probabilities it did not see in fitting; that model is then applied to the test window.
Exposure: prism-days = valid origins / 4 (6 h steps). Usage: python -I alarms_confusion.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
k = 4; allp = []; thr_rows = []
for thr in (2, 10, 50):
    lab = f'exc_{thr}'; P[lab] = np.where(P.vfut_24h.notna(), (P.vfut_24h > thr).astype(float), np.nan)
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[lab].notna()]; te = P[(P.g >= a) & (P.g < b) & P[lab].notna()]
        if tr[lab].nunique() < 2 or len(te) == 0: continue
        clf = HGC(**KW).fit(tr[ALL], tr[lab]); p_tr = clf.predict_proba(tr[ALL])[:, 1]; v_tr = tr.v_1d.fillna(-1e9)
        th_ml = np.quantile(p_tr[tr[lab] == 0], 0.95); th_v = np.quantile(v_tr[tr[lab] == 0], 0.95)
        cut = tr.g.quantile(0.75); fit, cal = tr[tr.g <= cut - pd.Timedelta(hours=6 * k)], tr[tr.g > cut]
        alarm_h = np.full(len(te), np.nan)
        if fit[lab].nunique() == 2 and (cal[lab] == 0).sum() >= 30:
            c2 = HGC(**KW).fit(fit[ALL], fit[lab]); th_h = np.quantile(c2.predict_proba(cal[ALL])[:, 1][cal[lab].values == 0], 0.95)
            alarm_h = (c2.predict_proba(te[ALL])[:, 1] > th_h).astype(float)
        thr_rows.append(dict(thr=thr, window=str(a.date()), th_ml_in_sample=th_ml, th_velocity=th_v,
                             train_false_alarm_ml=(p_tr[tr[lab] == 0] > th_ml).mean(), train_false_alarm_velocity=(v_tr[tr[lab] == 0] > th_v).mean()))
        allp.append(pd.DataFrame({'thr': thr, 'period': te.period.astype(str).values, 'Prism': te.Prism.values, 'y': te[lab].values,
                                  'ml': (clf.predict_proba(te[ALL])[:, 1] > th_ml).astype(float), 'velocity': (te.v_1d.fillna(-1e9).values > th_v).astype(float),
                                  'ml_heldout_threshold': alarm_h}))
B = pd.concat(allp); rows = []
for (thr, per), s in list(B.groupby(['thr', 'period'])) + [((t, 'all'), s) for t, s in B.groupby('thr')]:
    for rule in ('ml', 'velocity', 'ml_heldout_threshold'):
        x = s[s[rule].notna()]; al = x[rule] == 1; y = x.y == 1
        tp, fp, fn, tn = int((al & y).sum()), int((al & ~y).sum()), int((~al & y).sum()), int((~al & ~y).sum())
        rows.append(dict(threshold_mm_day=thr, period=per, rule=rule, n=len(x), prisms=x.Prism.nunique(), prism_days=len(x) / 4, TP=tp, FP=fp, FN=fn, TN=tn,
                         sensitivity=tp / (tp + fn) if tp + fn else np.nan, specificity=tn / (tn + fp) if tn + fp else np.nan,
                         precision=tp / (tp + fp) if tp + fp else np.nan, false_alarms_per_prism_day=fp / (len(x) / 4) if len(x) else np.nan, missed_exceedances=fn))
pd.DataFrame(rows).to_csv(OUT + '/alarms_confusion.csv', index=False); pd.DataFrame(thr_rows).to_csv(OUT + '/alarms_thresholds.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
# Supplementary Table S34 (markdown; every value from the rows above)
RN = {'ml': 'Classifier, in-sample threshold', 'velocity': 'Current 1-day velocity', 'ml_heldout_threshold': 'Classifier, held-out threshold'}
PN = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
md = ['**Table S34.** Exceedance alarms by threshold, regime and rule (24 h, chronological design). Thresholds for the classifier and velocity rules were set at a 5% false-alarm rate on training data; '
      'the held-out-threshold rule fits the classifier on the first 75% of each training period and sets its threshold on the last 25%. Blank rows: no held-out threshold could be set (one class only in the fitting part). '
      'Prism-days are valid forecast origins divided by four.', '',
      '| Threshold (mm/day) | Regime | Rule | Origins | TP | FP | FN | TN | Sensitivity | Specificity | Precision | False alarms per prism-day |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    f = lambda v: '' if pd.isna(v) else f'{v:.2f}'
    md.append(f"| {r['threshold_mm_day']} | {PN[r['period']]} | {RN[r['rule']]} | {r['n']:,} | {r['TP']:,} | {r['FP']:,} | {r['FN']:,} | {r['TN']:,} | {f(r['sensitivity'])} | {f(r['specificity'])} | {f(r['precision'])} | {f(r['false_alarms_per_prism_day'])} |")
open(OUT + '/supp_table_S34.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
