"""Revision audit: panel denominators, forecast counts, target availability, prism loss at the failure onset,
common-prism and inverse-probability-weighted evaluation. Usage: python -I audit_revision.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); F = pd.read_pickle(W + '/forecasts.pkl')
ONSET = pd.Timestamp('2014-02-23')
out = {}
# ---- 1. panel denominators
grid = pd.date_range(P.g.min(), P.g.max(), freq='6h')
Q = P[P.g >= '2014-01-08']; g8 = grid[grid >= '2014-01-08']
out['grid_start'] = str(grid.min()); out['grid_end'] = str(grid.max()); out['n_prisms'] = P.Prism.nunique()
out['cartesian_all'] = len(grid) * P.Prism.nunique(); out['cartesian_from_8jan'] = len(g8) * P.Prism.nunique()
out['steps_from_8jan'] = len(g8)
out['active_rows_all'] = len(P); out['active_rows_from_8jan'] = len(Q); out['observed_share_from_8jan'] = Q.observed.mean()
span = P.groupby('Prism').g.agg(['min', 'max'])
out['prisms_starting_after_8jan'] = int((span['min'] > pd.Timestamp('2014-01-08')).sum())
out['prisms_ending_before_6aug'] = int((span['max'] < pd.Timestamp('2014-08-06')).sum())
pd.Series(out).to_csv(OUT + '/rev_panel_denominators.csv', header=['value'])
# ---- 2. forecast origins and valid targets by horizon and regime (test windows only)
rows = []
t0, t1 = pd.Timestamp(WINDOWS[0][0]), pd.Timestamp(WINDOWS[-1][1])
T = Q[(Q.g >= t0) & (Q.g < t1)]
for h in H:
    for per, s in list(T.groupby('period', observed=True)) + [('all', T)]:
        rows.append(dict(horizon=h, period=per, active_origins=len(s), observed_origins=int(s.observed.sum()),
                         valid_targets=int(s[f'y_{h}'].notna().sum()), share_of_active=s[f'y_{h}'].notna().mean(),
                         share_of_observed=s[f'y_{h}'].notna().sum() / max(1, s.observed.sum()), prisms=s.loc[s[f'y_{h}'].notna(), 'Prism'].nunique()))
pd.DataFrame(rows).to_csv(OUT + '/rev_forecast_counts.csv', index=False)
# feature staleness: share of valid 24 h origins whose v_1d used a carried-forward endpoint
s24 = T[T.y_24h.notna()]

stale = P.groupby('Prism')['observed'].shift(4)
pd.Series({'share_v1d_missing_at_valid_origins': s24.v_1d.isna().mean(),
           'share_v1d_start_point_carried_forward': (~stale.loc[s24.index].fillna(False).astype(bool)).mean(),
           'share_using_v3d_fallback': (s24.v_1d.isna() & s24.v_3d.notna()).mean(),
           'share_zero_fallback': (s24.v_1d.isna() & s24.v_3d.isna()).mean()}).to_csv(OUT + '/rev_feature_staleness.csv', header=['value'])
# ---- 3. target availability vs velocity (observed origins only; does a valid 24 h target exist?)
O = T[T.observed].copy(); O['valid'] = O.y_24h.notna().astype(int)
O['vbin'] = pd.cut(O.v_1d.abs(), [-0.01, 1, 3, 10, 50, 1e6], labels=['<1', '1-3', '3-10', '10-50', '>50'])
av = O.groupby(['period', 'vbin'], observed=True).valid.agg(['mean', 'size']).reset_index()
av.to_csv(OUT + '/rev_target_availability_by_velocity.csv', index=False)
X = np.c_[np.log1p(O.v_1d.abs().fillna(0)), pd.get_dummies(O.period.astype(str)).values.astype(float)]
lr = LogisticRegression(C=1e6, max_iter=2000).fit(X, O.valid)
pd.Series({'coef_log1p_abs_v1d': lr.coef_[0][0], 'n': len(O)}).to_csv(OUT + '/rev_target_availability_logit.csv', header=['value'])
# ---- 4. prisms lost at the onset vs survivors (pre-onset kinematics, all known before 22 Feb 00:00)
last = P[P.observed].groupby('Prism').g.max(); first = P[P.observed].groupby('Prism').g.min()
lost = last[(last >= '2014-02-20') & (last < '2014-02-27')].index
surv = last[(last >= '2014-03-15') & (first < '2014-02-01')].index
pre = P[(P.g >= '2014-02-15') & (P.g < '2014-02-22')]
ref_t = pd.Timestamp('2014-02-21 18:00')
def summ(ids):
    s = pre[pre.Prism.isin(ids)]
    d = pd.DataFrame({'v1d_median_15_21Feb': s.groupby('Prism').v_1d.median(), 'v1d_max_15_21Feb': s.groupby('Prism').v_1d.max(),
                      'v7d_at_21Feb': P[(P.g == ref_t)].set_index('Prism').v_7d.reindex(ids),
                      'disp_since_1Feb_at_21Feb': (P[P.g == ref_t].set_index('Prism').d_ff - P[P.g == pd.Timestamp('2014-02-01 06:00')].set_index('Prism').d_ff).reindex(ids)})
    return d
L, S = summ(lost), summ(surv)
rows = []
for c in L.columns:
    a, b = L[c].dropna(), S[c].dropna()
    rows.append(dict(variable=c, lost_n=len(a), lost_median=a.median(), lost_q25=a.quantile(.25), lost_q75=a.quantile(.75),
                     surv_n=len(b), surv_median=b.median(), surv_q25=b.quantile(.25), surv_q75=b.quantile(.75),
                     mannwhitney_p=mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan))
pd.DataFrame(rows).to_csv(OUT + '/rev_lost_vs_surviving.csv', index=False)
pd.concat([L.assign(group='lost'), S.assign(group='surviving')]).to_csv(OUT + '/rev_lost_vs_surviving_prisms.csv')
# observation-loss model: P(lost | pre-onset velocity), prisms reporting before 1 Feb and still active on 19 Feb
cand = last[(last >= '2014-02-20') & (first < '2014-02-01')].index
D = summ(cand).dropna(subset=['v7d_at_21Feb']); D['lost'] = D.index.isin(lost).astype(int)
lm = LogisticRegression(C=1e6, max_iter=2000).fit(np.log1p(D[['v7d_at_21Feb']].clip(lower=0)), D.lost)
grid_v = np.array([0, 1, 3, 10, 30, 100.])
pd.DataFrame({'v7d_mm_per_day': grid_v, 'p_lost': lm.predict_proba(np.log1p(grid_v)[:, None])[:, 1]}).assign(
    coef=lm.coef_[0][0], n=len(D), n_lost=int(D.lost.sum())).to_csv(OUT + '/rev_loss_model.csv', index=False)
# ---- 5. common-prism and IPW evaluation of the 24 h residual trees vs constant velocity
MODELS = ['const_velocity', 'hgb_residual', 'inverse_velocity', 'persistence']
f = F[(F.horizon == '24h')].copy()
try:
    lf = pd.read_pickle(W + '/forecasts_lstm.pkl')[['Prism', 'g', 'horizon', 'design', 'cluster', 'lstm_residual']]
    f = f.merge(lf, on=['Prism', 'g', 'horizon', 'design', 'cluster'], how='left'); MODELS.append('lstm_residual')
except FileNotFoundError: pass
rows = []
for d, s in f.groupby('design'):
    per_pr = s.groupby(['Prism', 'period']).size().unstack(fill_value=0)
    common = per_pr[(per_pr > 0).all(1)].index           # prisms with valid 24 h targets in all three regimes
    pre_lost = s[s.Prism.isin(lost)]
    for label, sub in [('all prisms', s), ('common prisms (all 3 regimes)', s[s.Prism.isin(common)]), ('lost prisms only', pre_lost)]:
        for per, x in sub.groupby('period'):
            if len(x) == 0: continue
            r = dict(design=d, population=label, period=per, n=len(x), prisms=x.Prism.nunique())
            for m in MODELS:
                if m in x and x[m].notna().all(): r[f'MAE_{m}'] = (x[m] - x.y).abs().mean()
            r['ratio_hgb_res_vs_cv'] = r['MAE_hgb_residual'] / r['MAE_const_velocity']
            if 'MAE_lstm_residual' in r: r['ratio_lstm_res_vs_cv'] = r['MAE_lstm_residual'] / r['MAE_const_velocity']
            rows.append(r)
    # IPW: weight each valid forecast by 1 / P(valid target | |v_1d| bin, period), estimated on observed origins
    pv = O.groupby(['period', 'vbin'], observed=True).valid.mean()
    x = s.merge(P[['Prism', 'g', 'v_1d']].rename(columns={'v_1d': 'v0'}), on=['Prism', 'g'], how='left')
    x['vbin'] = pd.cut(x.v0.abs(), [-0.01, 1, 3, 10, 50, 1e6], labels=['<1', '1-3', '3-10', '10-50', '>50'])
    x['w'] = 1 / x.set_index(['period', 'vbin']).index.map(lambda k: pv.get(k, np.nan)).astype(float)
    x['w'] = x.w.fillna(x.w.median())
    for per, z in x.groupby('period'):
        r = dict(design=d, population='all prisms, IPW by velocity', period=per, n=len(z), prisms=z.Prism.nunique())
        for m in MODELS:
            if m in z and z[m].notna().all(): r[f'MAE_{m}'] = np.average((z[m] - z.y).abs(), weights=z.w)
        r['ratio_hgb_res_vs_cv'] = r['MAE_hgb_residual'] / r['MAE_const_velocity']
        if 'MAE_lstm_residual' in r: r['ratio_lstm_res_vs_cv'] = r['MAE_lstm_residual'] / r['MAE_const_velocity']
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT + '/rev_censoring_evaluation.csv', index=False)
print('lost', len(lost), 'surviving', len(surv))
