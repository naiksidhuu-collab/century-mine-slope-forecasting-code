"""Analyses added at the second review round (all exploratory; settings fixed before the first run).
1. Stronger kinematic references: learned models and the Kalman filter against 3-day CV and training-tuned CV, every
   horizon and regime, with the shared two-way block bootstrap (bootstrap.py, 2,000 replicates) and Diebold-Mariano tests as stats_revision.py.
2. Observation freshness: 24 h accuracy by age of the last real reading at the forecast origin and by whether the 1-day
   velocity start point was observed or carried forward; strict-freshness re-estimate of the H1-H3 effect sizes.
3. Accuracy by speed class and acceleration class at the origin, against 1-day and 3-day CV.
4. Errors in units of the stable-prism measurement noise (robust SD per reading, measured by data_inventory.py).
5. Lost against surviving prisms: readings, active bins and valid 24 h forecasts per regime, all within the test period
   (1 Feb to 7 Aug 2014), and accuracy by the
   prism's 7-day velocity on 21 Feb.
Usage: python -I revision2.py <work dir> <out dir> [n_boot]"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
W, OUT = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
_INV = pd.read_csv(OUT + '/data_inventory.csv').set_index('key')['value']
SIGMA = float(_INV['noise_sigma_mm'])   # measured robust SD of stable-prism LOS readings, mm (data_inventory.py; was a hard-coded 0.6 before review 3)
F = pd.read_pickle(W + '/forecasts_all.pkl')
P = pd.read_pickle(W + '/panel.pkl')
BS = bootstrap.load(W, NB)

def compare(s, pairs, k, extra, h, per):
    """Ratio and difference with bootstrap CIs (weights of key (h, per)) and DM p-values for each pair on rows s."""
    out = []
    if len(s) == 0: return out
    for a, b in pairs:
        x = s[s[a].notna() & s[b].notna()]
        if len(x) < 30: continue
        la, lb = (x[a] - x.y).abs().values, (x[b] - x.y).abs().values; r = BS.compare(x, la, lb, h, per)
        try:
            _, p1, _ = dm_test(la, lb, x.g.values, lag=max(1, k)); _, p2, _ = dm_test(la, lb, x.g.values, lag=28)
        except Exception:
            p1 = p2 = np.nan
        out.append(dict(**extra, model=a, reference=b, n=len(x), prisms=x.Prism.nunique(), MAE_model=la.mean(), MAE_ref=lb.mean(),
                        ratio=r['ratio'], ratio_lo=r['ratio_lo'], ratio_hi=r['ratio_hi'], diff_mm=r['diff_mm'],
                        diff_lo=r['diff_lo'], diff_hi=r['diff_hi'], diff_in_sigma=(la.mean() - lb.mean()) / SIGMA, DM_p_lag_h=p1, DM_p_lag28=p2))
    return out

# ---------- 1. stronger references
PAIRS1 = [(m, r) for r in ['cv_3d', 'cv_tuned'] for m in ['hgb_residual', 'hgb_residual_tuned', 'lstm_residual', 'kalman_llt', 'ridge_residual', 'hgb_direct', 'lstm_direct']] \
         + [('cv_3d', 'const_velocity'), ('cv_tuned', 'const_velocity'), ('cv_tuned', 'cv_3d')]
rows = []
groups = list(F.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in F.groupby(['horizon', 'design'])]
for (h, d, per), s in groups:
    rows += compare(s, PAIRS1, H[h], dict(horizon=h, design=d, period=per), h, per); print('strong', h, d, per, flush=True)
pd.DataFrame(rows).to_csv(OUT + '/rev2_strong_baselines.csv', index=False)

# ---------- 2. freshness (24 h)
obs = P.set_index(['Prism', 'g']).observed
F24 = F[F.horizon == '24h'].copy()
F24 = F24.merge(P[['Prism', 'g', 'age_h', 'a_1d']], on=['Prism', 'g'], how='left')
start = obs.reindex(pd.MultiIndex.from_arrays([F24.Prism, F24.g - pd.Timedelta('24h')])).values
F24['start_observed'] = pd.Series(start, index=F24.index).fillna(False).astype(bool)
F24['fresh'] = np.select([(F24.age_h == 0) & F24.start_observed, F24.age_h == 0], ['origin and start observed', 'origin observed, start carried forward'], 'origin carried forward')
F24['age_class'] = pd.cut(F24.age_h, [-1, 0, 6, 12, 24], labels=['0 h', '6 h', '12 h', '18-24 h']).astype(str)
MODS = ['const_velocity', 'cv_3d', 'cv_tuned', 'kalman_llt', 'hgb_residual', 'lstm_residual']
fr = []
for col in ['fresh', 'age_class']:
    for (d, per, c), s in list(F24.groupby(['design', 'period', col])) + [((d, 'all', c), s) for (d, c), s in F24.groupby(['design', col])]:
        r = dict(design=d, period=per, grouping=col, cls=c, n=len(s), prisms=s.Prism.nunique())
        for m in MODS:
            x = s[s[m].notna()]; r['MAE_' + m] = (x[m] - x.y).abs().mean() if len(x) else np.nan
        for m in MODS[1:]: r['ratio_' + m + '_vs_cv1d'] = r['MAE_' + m] / r['MAE_const_velocity']
        r['ratio_hgb_residual_vs_cv3d'] = r['MAE_hgb_residual'] / r['MAE_cv_3d']; fr.append(r)
FR = pd.DataFrame(fr); FR.to_csv(OUT + '/rev2_freshness.csv', index=False)
share = F24[F24.design == 'temporal'].groupby('period').fresh.value_counts(normalize=True).rename('share').reset_index()
share.to_csv(OUT + '/rev2_freshness_shares.csv', index=False)
# strict freshness: re-estimate the primary effects using only fully observed origins
strict = F24[F24.fresh == 'origin and start observed']
fam = [('pre_failure', 'hgb_residual', 'const_velocity', 'H1'), ('failure_accel', 'hgb_residual', 'const_velocity', 'H2'), ('all', 'hgb_residual', 'hgb_direct', 'H3'),
       ('pre_failure', 'hgb_residual', 'cv_3d', 'vs 3-day CV'), ('failure_accel', 'hgb_residual', 'cv_3d', 'vs 3-day CV')]
srows = []
for d in ['temporal', 'heldout_cluster']:
    for per, a, b, hy in fam:
        for lab, base in [('all valid origins', F24), ('fully observed origins', strict)]:
            s = base[(base.design == d) & ((base.period == per) if per != 'all' else True)]
            for r in compare(s, [(a, b)], 4, dict(design=d, period=per, test=hy, sample=lab), '24h', per): srows.append(r)
pd.DataFrame(srows).to_csv(OUT + '/rev2_strict_freshness.csv', index=False); print('freshness done', flush=True)

# ---------- 3. speed and acceleration classes (24 h)
F24['speed_class'] = speed_class(F24.v_1d)
F24['acc_class'] = np.select([F24.a_1d <= -2, F24.a_1d >= 2], ['decelerating (a <= -2)', 'accelerating (a >= 2)'], 'steady (|a| < 2)')
F24.loc[F24.a_1d.isna(), 'acc_class'] = 'unknown'
sc = []
for col in ['speed_class', 'acc_class']:
    for (d, per, c), s in F24.groupby(['design', 'period', col]):
        r = dict(design=d, period=per, grouping=col, cls=c, n=len(s))
        for m in MODS:
            x = s[s[m].notna()]; r['MAE_' + m] = (x[m] - x.y).abs().mean() if len(x) else np.nan
        for m in ['hgb_residual', 'lstm_residual', 'kalman_llt', 'cv_3d']: r['ratio_' + m + '_vs_cv1d'] = r['MAE_' + m] / r['MAE_const_velocity']
        for m in ['hgb_residual', 'lstm_residual', 'kalman_llt']: r['ratio_' + m + '_vs_cv3d'] = r['MAE_' + m] / r['MAE_cv_3d']
        sc.append(r)
pd.DataFrame(sc).to_csv(OUT + '/rev2_speed_acc_classes.csv', index=False)

# ---------- 4. noise units (24 h, both designs)
M = pd.read_csv(W + '/stats_metrics_ci.csv'); M = M[M.horizon == '24h'].copy()
M['MAE_in_sigma'] = M.MAE / SIGMA; M['increment_noise_sd_mm'] = SIGMA * np.sqrt(2)
M[['design', 'period', 'model', 'n', 'MAE', 'MAE_lo', 'MAE_hi', 'MAE_in_sigma', 'increment_noise_sd_mm']].to_csv(OUT + '/rev2_noise_units.csv', index=False)

# ---------- 5. lost vs surviving prisms
LS = pd.read_csv(W + '/rev_lost_vs_surviving_prisms.csv', index_col=0); grp = LS.group
P['group'] = P.Prism.map(grp).fillna('other (not active at onset)')
T0, T1 = pd.Timestamp(WINDOWS[0][0]), pd.Timestamp(WINDOWS[-1][1])   # every column of the table covers the test period only
pan = P[(P.g >= T0) & (P.g < T1)].groupby(['group', 'period'], observed=True).agg(active_bins=('observed', 'size'), observed_bins=('observed', 'sum'), prisms=('Prism', 'nunique')).reset_index()
pan['period'] = pan.period.astype(str)
F24['group'] = F24.Prism.map(grp).fillna('other (not active at onset)')
fc = F24[F24.design == 'temporal'].groupby(['group', 'period']).size().rename('valid_24h_forecasts').reset_index()
raw = pd.read_csv(os.environ.get('DATA', 'data') + '/radar-deformation-data/South_West_Corner_06082014.csv', skiprows=3)
raw['t'] = pd.to_datetime(raw.Date + ' ' + raw.Time, format='%d-%b-%y %H:%M:%S'); raw = raw.drop_duplicates(['Prism', 't'])
rw = raw.assign(group=raw.Prism.map(grp).fillna('other (not active at onset)')).groupby('group').size().rename('unique_readings_whole_record')
rw.to_csv(OUT + '/rev2_lost_readings.csv')   # whole record, for main-text Table 4
raw = raw[(raw.t >= T0) & (raw.t < T1)].copy(); raw['group'] = raw.Prism.map(grp).fillna('other (not active at onset)')
raw['period'] = pd.cut(raw.t, [pd.Timestamp('2013-01-01'), pd.Timestamp('2014-02-23'), pd.Timestamp('2014-04-01'), pd.Timestamp('2015-01-01')],
                       labels=['pre_failure', 'failure_accel', 'post_failure'], right=False).astype(str)
rd = raw.groupby(['group', 'period']).size().rename('unique_readings').reset_index()
pan.merge(rd, on=['group', 'period'], how='left').merge(fc, on=['group', 'period'], how='left').to_csv(OUT + '/rev2_lost_contribution.csv', index=False)
F24['v7d_21Feb'] = F24.Prism.map(LS.v7d_at_21Feb)
F24['v7d_class'] = pd.cut(F24.v7d_21Feb, [-np.inf, 1, 3, 10, np.inf], right=False, labels=['<1', '1-3', '3-10', '>=10']).astype(str)
vc = []
for (d, per, c), s in F24[F24.v7d_21Feb.notna()].groupby(['design', 'period', 'v7d_class']):
    r = dict(design=d, period=per, v7d_class=c, n=len(s), prisms=s.Prism.nunique(), lost_prisms=s[s.group == 'lost'].Prism.nunique())
    for m in MODS:
        x = s[s[m].notna()]; r['MAE_' + m] = (x[m] - x.y).abs().mean() if len(x) else np.nan
    r['ratio_hgb_residual_vs_cv1d'] = r['MAE_hgb_residual'] / r['MAE_const_velocity']; r['ratio_hgb_residual_vs_cv3d'] = r['MAE_hgb_residual'] / r['MAE_cv_3d']
    r['ratio_lstm_residual_vs_cv1d'] = r['MAE_lstm_residual'] / r['MAE_const_velocity']; vc.append(r)
pd.DataFrame(vc).to_csv(OUT + '/rev2_by_preonset_velocity.csv', index=False)
print('done')
