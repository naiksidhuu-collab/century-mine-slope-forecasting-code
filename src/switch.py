"""Regime-switch test, protocol time-stamped before its results (see PREREGISTRATION_regime_switch.md). Usage: python -I switch.py <work dir> <results dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
cl = pd.read_csv(W + '/prism_clusters.csv', index_col=0).cluster; P['cluster'] = P.Prism.map(cl)
pr = pd.read_pickle(W + '/forecasts.pkl')
pr = pr.merge(P[['Prism', 'g', 'v_3d']], on=['Prism', 'g'], how='left')
KW = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
GRID = [1, 2, 3, 5, 10, 20, 50, np.inf]
def speed(df): return df.v_1d.fillna(df.v_3d).abs()          # NaN if both missing -> ML used (comparison NaN < c is False, handled below)
def switch(ml, cv, sp, c): return np.where(sp.isna() | (sp < c), ml, cv)
pr['switch_A'] = switch(pr.hgb_residual, pr.const_velocity, speed(pr), 3.0)
pr['switch_B'] = np.nan; pr['c_B'] = np.nan; chosen = []
for (h, des, win, c_), idx in pr.groupby(['horizon', 'design', 'window', 'cluster']).groups.items():
    k = H[h]; y = f'y_{h}'; a = pd.Timestamp(win)
    tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]
    if c_ != -1: tr = tr[tr.cluster != c_]
    cut = tr.g.quantile(0.75)
    fit = tr[tr.g <= cut - pd.Timedelta(hours=6 * k)]; val = tr[tr.g > cut]
    m = HGB(**KW).fit(fit[ALL], fit[y] - cv_pred(fit, k))
    cvv = cv_pred(val, k); mlv = cvv + m.predict(val[ALL]); sp = speed(val)
    maes = [np.mean(np.abs(switch(mlv, cvv, sp, c) - val[y])) for c in GRID]
    best = GRID[int(np.argmin(maes))]
    s = pr.loc[idx]; pr.loc[idx, 'switch_B'] = switch(s.hgb_residual, s.const_velocity, speed(s), best); pr.loc[idx, 'c_B'] = best
    chosen.append(dict(horizon=h, design=des, window=win, cluster=c_, c_chosen=best, n_val=len(val), val_share_fast=float((sp >= 3).mean())))
    print(h, des, win, c_, best, flush=True)
pd.DataFrame(chosen).to_csv(OUT + '/switch_chosen_cutoffs.csv', index=False)
# Two interval sets are reported (decision of the third review round):
#  'protocol'  : the 95% prism bootstrap named in the time-stamped protocol (docs/PREREGISTRATION_regime_switch.md, "as Phase 3"),
#                i.e. the Phase 3 evaluate.py settings: 500 resamples of prisms, numpy default_rng(0), drawn in this loop order.
#                The protocol file itself records neither the seed nor the number of resamples.
#  'harmonised': the shared two-way block bootstrap (bootstrap.py) used for every other interval in the paper.
BS = bootstrap.load(W); rng = np.random.default_rng(0); rows = []
for (h, d, perd), s in list(pr.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in pr.groupby(['horizon', 'design'])]:
    for a_ in ['switch_A', 'switch_B']:
        for b_ in ['const_velocity', 'hgb_residual']:
            la, lb = (s[a_] - s.y).abs().values, (s[b_] - s.y).abs().values
            stat, p, nt = dm_test(la, lb, s.g.values, lag=max(1, H[h]))
            pids = s.Prism.values; up = np.unique(pids); gi = {q: np.where(pids == q)[0] for q in up}
            rat = [la[i].mean() / lb[i].mean() for i in (np.concatenate([gi[q] for q in rng.choice(up, len(up))]) for _ in range(500))]
            r = BS.compare(s, la, lb, h, perd)
            rows.append(dict(horizon=h, design=d, period=perd, model=a_, reference=b_, MAE_model=la.mean(), MAE_ref=lb.mean(), MAE_ratio=r['ratio'],
                             ci_lo=r['ratio_lo'], ci_hi=r['ratio_hi'], ci_lo_protocol=np.percentile(rat, 2.5), ci_hi_protocol=np.percentile(rat, 97.5),
                             DM_stat=stat, DM_p=p, share_ml_used=float((s[a_] == s.hgb_residual).mean())))
T = pd.DataFrame(rows); T.to_csv(OUT + '/switch_tests.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T[(T.horizon == '24h')].round(3).to_string())
print(T[(T.horizon != '24h') & (T.reference == 'const_velocity')].round(3).to_string())
