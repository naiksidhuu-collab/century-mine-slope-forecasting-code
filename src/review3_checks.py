"""Review round 3, checks asked for by the Deep Review comments (exploratory, added after the results; 24 h, chronological design).
1. 1-day CV with the true elapsed time: the pipeline's 1-day velocity divides the change of the carried-forward displacement over
   4 bins by one day (nominal window). Here the same change is divided by the actual time between the two underlying readings,
   24 h + age(t - 24 h) - age(t), and the CV forecast and its comparisons are recomputed. No model is refitted.
2. Residual boosted trees anchored on 3-day CV: same features, settings, windows and embargo as the main residual trees, but the
   target is the correction to the 3-day CV forecast. Compared with 3-day CV and with the main (1-day anchored) residual trees.
Shared two-way block bootstrap for all intervals.  Usage: python -I review3_checks.py <work dir> <out dir> [n_boot]"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
BS = bootstrap.load(W, NB)
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
F = pd.read_pickle(W + '/forecasts_all.pkl'); F = F[(F.horizon == '24h') & (F.design == 'temporal')].copy()
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
k = 4; y = 'y_24h'
# 1. elapsed-time velocity
A = P[['Prism', 'g', 'age_h']].copy(); A0 = A.rename(columns={'age_h': 'age_prev'}); A0['g'] = A0.g + pd.Timedelta('24h')
F = F.merge(A, on=['Prism', 'g'], how='left').merge(A0, on=['Prism', 'g'], how='left')
el_days = (24 + F.age_prev - F.age_h) / 24
F['cv_elapsed'] = np.where(F.v_1d.notna() & el_days.notna() & (el_days > 0), F.const_velocity / el_days, F.const_velocity)
F['stale_start'] = F.age_prev > 0
# 2. residual trees anchored on 3-day CV
def cv3(df): return df.v_3d.fillna(df.v_1d).fillna(0.0) * k / STEPS_PER_DAY
preds = []
for a, b in WINDOWS:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
    m = HGB(**KW).fit(tr[ALL], tr[y] - cv3(tr))
    preds.append(pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'hgb_residual_cv3d': (cv3(te) + m.predict(te[ALL])).values}))
F = F.merge(pd.concat(preds), on=['Prism', 'g'], how='left')
rows = []
PAIRS = [('cv_elapsed', 'const_velocity'), ('hgb_residual', 'cv_elapsed'), ('hgb_residual', 'const_velocity'), ('cv_3d', 'cv_elapsed'),
         ('hgb_residual_cv3d', 'cv_3d'), ('hgb_residual_cv3d', 'hgb_residual'), ('hgb_residual', 'cv_3d')]
for per in ['pre_failure', 'failure_accel', 'post_failure', 'all']:
    s = F if per == 'all' else F[F.period == per]
    for a, b in PAIRS:
        x = s[s[a].notna() & s[b].notna()]
        la, lb = (x[a] - x.y).abs().values, (x[b] - x.y).abs().values; r = BS.compare(x, la, lb, '24h', per)
        rows.append(dict(period=per, model=a, reference=b, n=len(x), MAE_model=la.mean(), MAE_ref=lb.mean(), **r))
R = pd.DataFrame(rows); R.to_csv(OUT + '/r3_checks.csv', index=False)
print(R[['period', 'model', 'reference', 'n', 'MAE_model', 'MAE_ref', 'ratio', 'ratio_lo', 'ratio_hi']].round(3).to_string())
print('share of 24 h origins with a stale 1-day start point:', round(float(F.stale_start.mean()), 3))
# Supplementary Table S33 (markdown, every value from R)
NM = {'const_velocity': '1-day CV (nominal day)', 'cv_elapsed': '1-day CV (elapsed time)', 'cv_3d': '3-day CV', 'hgb_residual': 'Residual trees (1-day CV anchor)', 'hgb_residual_cv3d': 'Residual trees (3-day CV anchor)'}
PN = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
md = ['**Table S33.** Checks added after the results (24 h, chronological design): 1-day CV with the true elapsed time, and residual trees anchored on 3-day CV. '
      'MAE ratio of model to reference with 95% two-way block-bootstrap interval (2000 replicates).', '',
      '| Regime | Model | Reference | n | MAE model (mm) | MAE reference (mm) | Ratio (95% interval) |', '|---|---|---|---|---|---|---|']
for _, x in R.iterrows():
    md.append(f"| {PN[x.period]} | {NM[x.model]} | {NM[x.reference]} | {x.n:,} | {x.MAE_model:.2f} | {x.MAE_ref:.2f} | {x.ratio:.2f} ({x.ratio_lo:.2f}–{x.ratio_hi:.2f}) |")
open(OUT + '/supp_table_S33.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
