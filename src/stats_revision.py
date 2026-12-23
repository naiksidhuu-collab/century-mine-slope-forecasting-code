"""Dependence-aware uncertainty for Task A. Two-way block bootstrap: prisms are resampled with replacement within
their spatial cluster, and calendar blocks of 3 days (longer than the 72 h horizon) are resampled with replacement
within each regime (bootstrap.py, the one bootstrap used throughout; weights are shared by every model, reference and
design). Spatial, temporal and horizon-overlap dependence inside prisms and blocks is preserved. 2,000 replicates.
Reports MAE and RMSE with 95% CIs, MAE ratios and MAE differences (mm) against references with 95% CIs, Diebold-Mariano
p-values (HAC lag = horizon in steps, and 28 steps as a robustness check), and Holm-adjusted p-values for the primary
family (H1-H3, 24 h). Usage: python -I stats_revision.py <work dir> <out dir> [n_boot]"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
W, OUT = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
KEY = ['Prism', 'g', 'horizon', 'design', 'cluster']
F = pd.read_pickle(W + '/forecasts.pkl')
F = F.merge(pd.read_pickle(W + '/forecasts_lstm.pkl')[KEY + ['lstm_direct', 'lstm_residual']], on=KEY, how='left')
F = F.merge(pd.read_pickle(W + '/forecasts_tuned.pkl')[KEY + ['hgb_residual_tuned']], on=KEY, how='left')
F = F.merge(pd.read_pickle(W + '/forecasts_kalman.pkl')[KEY + ['kalman_llt']], on=KEY, how='left')
V = pd.read_pickle(W + '/forecasts_cv_variants.pkl')[['Prism', 'g', 'horizon', 'cv_3d', 'cv_tuned']]
F = F.merge(V, on=['Prism', 'g', 'horizon'], how='left'); F.loc[F.design != 'temporal', 'cv_tuned'] = np.nan
F.to_pickle(OUT + '/forecasts_all.pkl')
BS = bootstrap.load(W, NB)
MODELS = ['persistence', 'const_velocity', 'cv_3d', 'cv_tuned', 'kalman_llt', 'inverse_velocity', 'ridge_residual', 'hgb_direct', 'hgb_residual',
          'hgb_residual_tuned', 'lstm_direct', 'lstm_residual']
PAIRS = [(m, 'const_velocity') for m in MODELS if m != 'const_velocity'] + [('hgb_residual', 'hgb_direct'), ('lstm_residual', 'lstm_direct'),
         ('hgb_residual', 'cv_3d'), ('hgb_residual', 'cv_tuned'), ('lstm_residual', 'cv_tuned'), ('kalman_llt', 'cv_tuned'),
         ('hgb_residual_tuned', 'hgb_residual'), ('lstm_residual', 'hgb_residual')]
ci = bootstrap.ci
mrows, crows = [], []
groups = list(F.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in F.groupby(['horizon', 'design'])]
for (h, d, per), s in groups:
    k = H[h]
    for m in MODELS:
        x = s[s[m].notna()]
        if len(x) == 0: continue
        e = (x[m] - x.y).values
        bm, b2 = BS.means(x, [np.abs(e), e ** 2], h, per); br = np.sqrt(b2)
        mrows.append(dict(horizon=h, design=d, period=per, model=m, n=len(x), prisms=x.Prism.nunique(), MAE=np.abs(e).mean(), MAE_lo=ci(bm)[0], MAE_hi=ci(bm)[1],
                          RMSE=np.sqrt((e ** 2).mean()), RMSE_lo=ci(br)[0], RMSE_hi=ci(br)[1]))
    for a, b in PAIRS:
        x = s[s[a].notna() & s[b].notna()]
        if len(x) == 0: continue
        la, lb = (x[a] - x.y).abs().values, (x[b] - x.y).abs().values
        r = BS.compare(x, la, lb, h, per)
        _, p1, nt = dm_test(la, lb, x.g.values, lag=max(1, k)); _, p2, _ = dm_test(la, lb, x.g.values, lag=28)
        crows.append(dict(horizon=h, design=d, period=per, model=a, reference=b, n=len(x), MAE_model=la.mean(), MAE_ref=lb.mean(),
                          ratio=r['ratio'], ratio_lo=r['ratio_lo'], ratio_hi=r['ratio_hi'], skill_pct=100 * (1 - r['ratio']),
                          diff_mm=r['diff_mm'], diff_lo=r['diff_lo'], diff_hi=r['diff_hi'],
                          p_boot=r['p_boot'], DM_p_lag_h=p1, DM_p_lag28=p2, n_times=nt))
    print(h, d, per, flush=True)
M = pd.DataFrame(mrows); C = pd.DataFrame(crows)
# primary family (24 h, both designs): H1 pre-failure gain, H2 failure-period loss, H3 residual vs direct (all periods)
fam = [('pre_failure', 'hgb_residual', 'const_velocity', 'H1'), ('failure_accel', 'hgb_residual', 'const_velocity', 'H2'), ('all', 'hgb_residual', 'hgb_direct', 'H3')]
C['hypothesis'] = ''; C['DM_p_holm'] = np.nan
idx = []
for per, a, b, hy in fam:
    for d in ['temporal', 'heldout_cluster']:
        i = C[(C.horizon == '24h') & (C.design == d) & (C.period == per) & (C.model == a) & (C.reference == b)].index; C.loc[i, 'hypothesis'] = hy; idx += list(i)
p = C.loc[idx, 'DM_p_lag_h'].values; order = np.argsort(p); adj = np.empty(len(p)); run = 0
for r, j in enumerate(order): run = max(run, min(1, (len(p) - r) * p[j])); adj[j] = run
C.loc[idx, 'DM_p_holm'] = adj
M.to_csv(OUT + '/stats_metrics_ci.csv', index=False); C.to_csv(OUT + '/stats_comparisons_ci.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(C.loc[idx].round(3).to_string())
