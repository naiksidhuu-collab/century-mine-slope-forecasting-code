"""Residual boosted trees refitted without the microseismic and dv/v features, whose real-time availability and exact timing
are not documented (24 h, chronological design; same settings, windows and embargo as the main residual trees; same as the
'seismic+dvv' ablation in extras.py). Compared with 1-day, 3-day and tuned CV and with the main residual trees, with the shared
two-way block bootstrap. Writes r4_available_features.csv and supp_table_S35.md. Usage: python -I available_features_check.py <work> <out> [n_boot]"""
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
k = 4; y = 'y_24h'; FEATS = [f for f in ALL if f not in SEIS + DVV]
cv1 = lambda d: d.v_1d.fillna(d.v_3d).fillna(0.0) * k / STEPS_PER_DAY
preds = []
for a, b in WINDOWS:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
    m = HGB(**KW).fit(tr[FEATS], tr[y] - cv1(tr))
    preds.append(pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'hgb_residual_available': (cv1(te) + m.predict(te[FEATS])).values}))
F = F.merge(pd.concat(preds), on=['Prism', 'g'], how='left')
rows = []
for per in ['pre_failure', 'failure_accel', 'post_failure', 'all']:
    s = F if per == 'all' else F[F.period == per]
    for ref in ['const_velocity', 'cv_3d', 'cv_tuned', 'hgb_residual']:
        x = s[s.hgb_residual_available.notna() & s[ref].notna()]
        la, lb = (x.hgb_residual_available - x.y).abs().values, (x[ref] - x.y).abs().values; r = BS.compare(x, la, lb, '24h', per)
        rows.append(dict(period=per, model='hgb_residual_available', reference=ref, n=len(x), MAE_model=la.mean(), MAE_ref=lb.mean(), **r))
R = pd.DataFrame(rows); R.to_csv(OUT + '/r4_available_features.csv', index=False)
NM = {'const_velocity': '1-day CV', 'cv_3d': '3-day CV', 'cv_tuned': 'Tuned CV', 'hgb_residual': 'Residual trees, all features'}
PN = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
md = ['**Table S35.** Residual boosted trees without microseismic and dv/v features (time-verifiable inputs only), 24 h, chronological design: MAE ratio to each reference with 95% two-way block-bootstrap interval (2000 replicates).', '',
      '| Regime | Reference | n | MAE model (mm) | MAE reference (mm) | Ratio (95% interval) |', '|---|---|---|---|---|---|']
for _, x in R.iterrows(): md.append(f"| {PN[x.period]} | {NM[x.reference]} | {x.n:,} | {x.MAE_model:.2f} | {x.MAE_ref:.2f} | {x.ratio:.2f} ({x.ratio_lo:.2f}–{x.ratio_hi:.2f}) |")
open(OUT + '/supp_table_S35.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print(R[['period', 'reference', 'n', 'MAE_model', 'MAE_ref', 'ratio', 'ratio_lo', 'ratio_hi']].round(3).to_string())
