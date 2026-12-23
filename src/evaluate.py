"""Phase 3 step 3: metrics, skill, Diebold-Mariano, two-way block-bootstrap CIs (bootstrap.py), interval coverage.
Usage: python -I evaluate.py <results dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
R = sys.argv[1]
pr = pd.read_pickle(R + '/forecasts.pkl')
MODELS = ['persistence', 'const_velocity', 'inverse_velocity', 'ridge_residual', 'hgb_direct', 'hgb_residual']
rows = []
for (h, d, per), s in pr.groupby(['horizon', 'design', 'period']):
    for m in MODELS:
        e = s[m] - s.y
        rows.append(dict(horizon=h, design=d, period=per, model=m, n=len(s), prisms=s.Prism.nunique(), MAE=mae(e), RMSE=rmse(e)))
M = pd.DataFrame(rows)
ref = M[M.model == 'const_velocity'].set_index(['horizon', 'design', 'period']).MAE
per = M[M.model == 'persistence'].set_index(['horizon', 'design', 'period']).MAE
M['skill_vs_cv'] = 1 - M.MAE / M.set_index(['horizon', 'design', 'period']).index.map(ref)
M['skill_vs_persist'] = 1 - M.MAE / M.set_index(['horizon', 'design', 'period']).index.map(per)
# all periods pooled
rows = []
for (h, d), s in pr.groupby(['horizon', 'design']):
    for m in MODELS:
        e = s[m] - s.y; rows.append(dict(horizon=h, design=d, period='all', model=m, n=len(s), prisms=s.Prism.nunique(), MAE=mae(e), RMSE=rmse(e)))
A = pd.DataFrame(rows)
A['skill_vs_cv'] = 1 - A.MAE / A.groupby(['horizon', 'design']).MAE.transform(lambda x: x[A.loc[x.index, 'model'] == 'const_velocity'].iloc[0])
A['skill_vs_persist'] = 1 - A.MAE / A.groupby(['horizon', 'design']).MAE.transform(lambda x: x[A.loc[x.index, 'model'] == 'persistence'].iloc[0])
M = pd.concat([M, A]); M.to_csv(R + '/metrics_taskA.csv', index=False)
# DM tests + two-way block bootstrap of the MAE ratio, absolute loss
BS = bootstrap.load(R); tests = []
for (h, d, perd), s in list(pr.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in pr.groupby(['horizon', 'design'])]:
    for a_, b_ in [('hgb_residual', 'const_velocity'), ('hgb_residual', 'inverse_velocity'), ('hgb_residual', 'hgb_direct'), ('const_velocity', 'persistence')]:
        la, lb = (s[a_] - s.y).abs().values, (s[b_] - s.y).abs().values
        stat, p, nt = dm_test(la, lb, s.g.values, lag=max(1, H[h]))
        r = BS.compare(s, la, lb, h, perd)   # two-way block bootstrap, weights shared across models and designs
        tests.append(dict(horizon=h, design=d, period=perd, model=a_, reference=b_, MAE_ratio=r['ratio'],
                          ratio_ci_lo=r['ratio_lo'], ratio_ci_hi=r['ratio_hi'], DM_stat=stat, DM_p=p, n_times=nt))
T = pd.DataFrame(tests); T.to_csv(R + '/tests_taskA.csv', index=False)
# interval coverage (temporal design only)
c = pr[(pr.design == 'temporal') & pr.cqr_lo.notna()]
cov = []
for (h, perd), s in list(c.groupby(['horizon', 'period'])) + [((h, 'all'), s) for h, s in c.groupby('horizon')]:
    cov.append(dict(horizon=h, period=perd, n=len(s),
                    coverage_qr=((s.y >= s.qr_lo) & (s.y <= s.qr_hi)).mean(), width_qr=(s.qr_hi - s.qr_lo).median(),
                    coverage_cqr=((s.y >= s.cqr_lo) & (s.y <= s.cqr_hi)).mean(), width_cqr=(s.cqr_hi - s.cqr_lo).median(),
                    coverage_aci=((s.y >= s.aci_lo) & (s.y <= s.aci_hi)).mean(), width_aci=(s.aci_hi - s.aci_lo).median()))
C = pd.DataFrame(cov); C.to_csv(R + '/coverage_taskA.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20); pd.set_option('display.max_rows', 400)
print(M[(M.horizon == '24h')].pivot_table(index=['design', 'period'], columns='model', values='MAE').round(2))
print(M[(M.horizon == '24h')].pivot_table(index=['design', 'period'], columns='model', values='skill_vs_cv').round(3))
print(T[T.horizon == '24h'].round(3).to_string())
print(C.round(3).to_string())
