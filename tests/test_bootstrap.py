"""Checks on the shared bootstrap (bootstrap.py) and on the CSVs built with it.
Usage: python -I tests/test_bootstrap.py <work dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import bootstrap
W = sys.argv[1]; fails = []
def check(ok, msg): print(('PASS ' if ok else 'FAIL ') + msg); fails.append(msg) if not ok else None

# 1. weights do not depend on the order in which keys are requested
a = bootstrap.load(W, 50); b = bootstrap.load(W, 50)
wa = a.weights('24h', 'pre_failure'); b.weights('72h', 'all'); wb = b.weights('24h', 'pre_failure')
check(all(np.array_equal(x, y) for x, y in zip(wa, wb)), 'replicate weights are order-independent')

# 2. untrained baselines: identical intervals in the chronological and held-out designs when the rows are identical
F = pd.read_pickle(W + '/forecasts_all.pkl')
M = pd.read_csv(W + '/stats_metrics_ci.csv')
for m in ['persistence', 'const_velocity', 'cv_3d']:
    for (h, per), s in M[M.model == m].groupby(['horizon', 'period']):
        t = s.set_index('design')
        if not {'temporal', 'heldout_cluster'} <= set(t.index): continue
        rows = [F[(F.horizon == h) & (F.design == d) & ((F.period == per) if per != 'all' else True)][['Prism', 'g']].sort_values(['Prism', 'g']).values for d in ['temporal', 'heldout_cluster']]
        same_rows = rows[0].shape == rows[1].shape and (rows[0] == rows[1]).all()
        same_ci = np.allclose(t.loc['temporal', ['MAE', 'MAE_lo', 'MAE_hi']].astype(float), t.loc['heldout_cluster', ['MAE', 'MAE_lo', 'MAE_hi']].astype(float))
        check(same_ci or not same_rows, f'{m} {h} {per}: same CI in both designs' + ('' if same_rows else ' (rows differ between designs; not required)'))

# 3. the same comparison reported by stats_revision (Tables 6, 9) and revision2 (Table 7, S29) has the same interval
S = pd.read_csv(W + '/stats_comparisons_ci.csv'); R = pd.read_csv(W + '/rev2_strong_baselines.csv')
k = ['horizon', 'design', 'period', 'model', 'reference']
J = S.merge(R, on=k, suffixes=('_s', '_r'))
check(len(J) > 0, f'{len(J)} comparisons appear in both stats_comparisons_ci and rev2_strong_baselines')
for c in ['ratio', 'ratio_lo', 'ratio_hi', 'diff_lo', 'diff_hi']:
    check(np.allclose(J[c + '_s'], J[c + '_r'], equal_nan=True), f'{c} identical in both files')
print('ALL PASS' if not fails else f'{len(fails)} FAILED'); sys.exit(1 if fails else 0)
