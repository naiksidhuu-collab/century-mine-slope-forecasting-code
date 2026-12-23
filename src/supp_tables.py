"""Write Supplementary Tables S16-S27 (revision) as Markdown from the result CSVs. Usage: python -I supp_tables.py <work dir> <out.md>"""
import sys, os, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fmt import rci
W, OUT = sys.argv[1], sys.argv[2]
REG = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
DES = {'temporal': 'Chronological', 'heldout_cluster': 'Held-out clusters'}
NAME = {'persistence': 'Persistence', 'const_velocity': 'CV, 1-day', 'cv_3d': 'CV, 3-day', 'cv_tuned': 'CV, tuned window', 'kalman_llt': 'Kalman LLT',
        'inverse_velocity': 'Inverse velocity', 'ridge_residual': 'Ridge, residual', 'hgb_direct': 'Trees, direct', 'hgb_residual': 'Trees, residual',
        'hgb_residual_tuned': 'Trees, residual, nested tuning', 'lstm_direct': 'LSTM, direct', 'lstm_residual': 'LSTM, residual'}
f2 = lambda x: '' if pd.isna(x) else f'{x:.2f}'
def md(df):
    cols = list(df.columns); s = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    for _, r in df.iterrows(): s += '| ' + ' | '.join(str(v) for v in r.values) + ' |\n'
    return s
out = []
def sec(title, note, df): out.append(f'**{title}** {note}\n\n' + md(df))

# S16 inverse-velocity sensitivity (24 h)
iv = pd.read_csv(W + '/iv_sensitivity.csv'); iv = iv[iv.horizon == '24h']
t = iv.pivot_table(index='setting', columns='period', values='MAE_iv', sort=False)[['pre_failure', 'failure_accel', 'post_failure']]
r = iv.pivot_table(index='setting', columns='period', values='ratio_iv_vs_cv', sort=False)[['pre_failure', 'failure_accel', 'post_failure']]
d = pd.DataFrame({'Setting': t.index})
for p in t.columns: d[REG[p] + ' MAE (ratio)'] = [f'{a:.2f} ({b:.2f})' for a, b in zip(t[p], r[p])]
sec('Table S16.', 'Inverse-velocity (IV) sensitivity at 24 h: MAE in mm, and in brackets the ratio to constant velocity (CV) computed from the same velocity estimate. Settings are changed one at a time from the default (3-day fit window, minimum velocity 3 mm/day, cap 10 times current velocity, 1-day velocity); grid rows combine window and threshold.', d)

# S17 denominators, forecast counts, availability
fc = pd.read_csv(W + '/rev_forecast_counts.csv')
d = pd.DataFrame({'Horizon': fc.horizon, 'Regime': fc.period.map(REG), 'Active origins': fc.active_origins, 'Observed origins': fc.observed_origins,
                  'Valid targets': fc.valid_targets, 'Share of observed': fc.share_of_observed.map(f2), 'Prisms': fc.prisms})
sec('Table S17a.', 'Forecast origins and valid targets in the test windows by horizon and regime. A target is valid when both endpoints are observed (endpoint tolerance: the bin labelled by its end time must contain a reading).', d)
pd_ = pd.read_csv(W + '/rev_panel_denominators.csv', index_col=0)
sec('Table S17b.', 'Panel denominators (reconciles the panel counts reported in Section 3.1).', pd_.reset_index().rename(columns={pd_.index.name or 'index': 'Quantity', 'value': 'Value'}))
av = pd.read_csv(W + '/rev_target_availability_by_velocity.csv')
d = pd.DataFrame({'Regime': av.period.map(REG), 'Speed bin (mm/day)': av.vbin, 'Share with valid 24 h target': av['mean'].map(f2), 'Observed origins': av['size']})
sec('Table S17c.', 'Share of observed origins with a valid 24 h target, by speed at the origin.', d)
st = pd.read_csv(W + '/rev_feature_staleness.csv', index_col=0)
sec('Table S17d.', 'Staleness of velocity features at valid 24 h origins.', pd.DataFrame({'Quantity': st.index, 'Share': st.value.map(lambda x: f'{x:.3f}')}))

# S18 censoring
lv = pd.read_csv(W + '/rev_lost_vs_surviving.csv')
d = pd.DataFrame({'Variable': lv.variable, 'Lost: n, median (IQR)': [f'{a}, {b:.1f} ({c:.1f}-{e:.1f})' for a, b, c, e in zip(lv.lost_n, lv.lost_median, lv.lost_q25, lv.lost_q75)],
                  'Surviving: n, median (IQR)': [f'{a}, {b:.1f} ({c:.1f}-{e:.1f})' for a, b, c, e in zip(lv.surv_n, lv.surv_median, lv.surv_q25, lv.surv_q75)],
                  'Mann-Whitney p': lv.mannwhitney_p.map(lambda x: f'{x:.4f}')})
sec('Table S18a.', 'Prisms lost on 22-23 Feb against prisms that survived the onset (first reading before 1 Feb, last after 15 Mar). Velocities in mm/day, displacement in mm.', d)
lm = pd.read_csv(W + '/rev_loss_model.csv')
sec('Table S18b.', f'Logistic model of prism loss on 7-day velocity at 21 Feb (n = {lm.n.iloc[0]}, {lm.n_lost.iloc[0]} lost; coefficient on log(1 + v) = {lm.coef.iloc[0]:.2f}).',
    pd.DataFrame({'7-day velocity (mm/day)': lm.v7d_mm_per_day, 'P(lost)': lm.p_lost.map(f2)}))
ce = pd.read_csv(W + '/rev_censoring_evaluation.csv')
d = pd.DataFrame({'Design': ce.design.map(DES), 'Population': ce.population, 'Regime': ce.period.map(REG), 'n': ce.n, 'Prisms': ce.prisms,
                  'MAE CV': ce.MAE_const_velocity.map(f2), 'Trees ratio': ce.ratio_hgb_res_vs_cv.map(f2), 'LSTM ratio': ce.ratio_lstm_res_vs_cv.map(f2)})
sec('Table S18c.', 'Censoring sensitivity at 24 h: all prisms, prisms present in all three regimes, lost prisms only, and inverse-probability weighting (IPW) by regime and speed bin. Ratios are residual model MAE over CV MAE.', d)

# S19 Kalman
kc = pd.read_csv(W + '/kalman_chosen_params.csv'); kc = kc[kc.design == 'temporal']
kc = kc[kc.horizon == '24h']
sec('Table S19a.', 'Kalman local linear trend: noise variances chosen on training data for each 24 h test window (chronological design; all horizons in results/kalman_chosen_params.csv). q_level and q_slope are state noise variances, r is observation noise variance (mm^2).',
    kc[['horizon', 'window', 'q_level', 'q_slope', 'r']].assign(train_MAE=kc.train_MAE.map(f2)).rename(columns={'train_MAE': 'Training MAE'}))
kg = pd.read_csv(W + '/kalman_fixed_grid_by_regime.csv'); kg = kg[kg.horizon == '24h']
k = kg.pivot_table(index=['q_level', 'q_slope', 'r'], columns='period', values='ratio_vs_cv')[['pre_failure', 'failure_accel', 'post_failure']].reset_index()
k.columns = ['q_level', 'q_slope', 'r'] + [REG[c] for c in k.columns[3:]]
for c in k.columns[3:]: k[c] = k[c].map(f2)
sec('Table S19b.', 'Exploratory, post hoc: Kalman filter with fixed parameters over the full grid, 24 h ratio to CV by regime. Not a valid forecast, because the setting is chosen after seeing test data.', k)

# S20 CV variants
cv = pd.read_csv(W + '/cv_tuned_chosen.csv')
sec('Table S20.', 'CV velocity window chosen on training-period forecasts for each test window (6-hour, 1-, 3- or 7-day velocity), with training MAE (mm) of each option.',
    cv.assign(**{c: cv[c].map(f2) for c in cv.columns if c.startswith('train')}))

# S21 tuning
tu = pd.read_csv(W + '/tuning_chosen.csv')
tu = tu[tu.horizon == '24h']
sec('Table S21.', 'Nested chronological tuning of residual boosted trees at 24 h (all horizons in results/tuning_chosen.csv): settings chosen on the latest 20% of each training period (search space: learning rate 0.02, 0.05, 0.1; leaves 15, 31, 63; minimum samples per leaf 20, 40, 100). Cluster -1 denotes the chronological design.',
    tu.assign(inner_val_MAE=tu.inner_val_MAE.map(f2)).rename(columns={'inner_val_MAE': 'Inner validation MAE'}))

# S22 bootstrap comparisons vs CV
c = pd.read_csv(W + '/stats_comparisons_ci.csv'); c = c[(c.reference == 'const_velocity') & (c.horizon == '24h')]
c = c.sort_values(['horizon', 'design', 'model', 'period'])
d = pd.DataFrame({'Horizon': c.horizon, 'Design': c.design.map(DES), 'Model': c.model.map(NAME), 'Regime': c.period.map(REG), 'n': c.n,
                  'Ratio (95% CI)': [f'{a:.2f} ({rci(b, e, sep="-")})' for a, b, e in zip(c.ratio, c.ratio_lo, c.ratio_hi)],
                  'Difference mm (95% CI)': [f'{a:+.2f} ({b:.2f} to {e:.2f})' for a, b, e in zip(c.diff_mm, c.diff_lo, c.diff_hi)],
                  'DM p (lag h)': c.DM_p_lag_h.map(lambda x: f'{x:.3g}'), 'DM p (lag 28)': c.DM_p_lag28.map(lambda x: f'{x:.3g}')})
sec('Table S22.', 'All 24 h comparisons with 1-day CV (6 h and 72 h comparisons are in results/stats_comparisons_ci.csv): MAE ratio and difference with 95% two-way block-bootstrap intervals (2,000 replicates) and Diebold-Mariano p-values (unadjusted, descriptive). Full MAE and RMSE intervals for every model are in results/stats_metrics_ci.csv.', d)

# S23 calibration by speed
cr = pd.read_csv(W + '/coverage_revision.csv'); cr = cr[cr.horizon == '24h']
M = {'split': 'Split CQR', 'rolling': 'Rolling 7-day', 'velocity': 'Speed-conditioned', 'aci': 'ACI'}
d = pd.DataFrame({'Regime': cr.period.map(REG), 'Speed (mm/day)': cr.speed, 'Method': cr.method.map(M), 'n': cr.n,
                  'Coverage': cr.coverage.map(f2), 'Median width (mm)': cr.width_median.map(f2), 'Interval score': cr.interval_score_mean.map(f2)})
sec('Table S23a.', '24 h coverage, width and interval score of 90% intervals (other horizons in results/coverage_revision.csv) by regime, speed at forecast time and calibration method.', d)
cw = pd.read_csv(W + '/coverage_weekly.csv'); cw = cw[cw.horizon == '24h']
w = cw.pivot_table(index='week', columns='method', values='coverage')[['split', 'rolling', 'velocity', 'aci']]
w.columns = [M[x] for x in w.columns]; w = w.map(f2).reset_index().rename(columns={'week': 'Week starting'})
sec('Table S23b.', 'Weekly empirical coverage of 24 h 90% intervals (coverage drift).', w)

# S24 alarms
al = pd.read_csv(W + '/alarms_revision.csv')
d = pd.DataFrame({'Threshold (mm/day)': al.threshold_mm_day, 'Regime': al.period.map(REG), 'Events': al.events,
                  'Precision ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.precision_ml, al.precision_velocity_now)],
                  'Recall ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.recall_ml, al.recall_velocity_now)],
                  'F1 ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.F1_ml, al.F1_velocity_now)],
                  'PR-AUC ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.PR_AUC_ml, al.PR_AUC_velocity_now)],
                  'False alarms per prism-day ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.false_alarms_per_prism_day_ml, al.false_alarms_per_prism_day_velocity_now)],
                  'Missed-event rate ML / V': [f'{a:.2f} / {b:.2f}' for a, b in zip(al.missed_event_rate_ml, al.missed_event_rate_velocity_now)],
                  'Median delay h ML / V': [f'{a:.0f} / {b:.0f}' for a, b in zip(al.median_detection_delay_h_ml, al.median_detection_delay_h_velocity_now)]})
sec('Table S24.', '24 h threshold-exceedance alarms: ML classifier (ML) against current velocity (V). Thresholds are illustrative, not site trigger levels. An event is a run of consecutive exceedances for one prism.', d)

# S25 window sensitivity
ws = pd.read_csv(W + '/window_sensitivity_24h.csv')
sec('Table S25.', 'Validation-design sensitivity: residual trees against CV at 24 h under alternative test-window schemes.',
    pd.DataFrame({'Scheme': ws.design, 'Regime': ws.period.map(REG), 'n': ws.n, 'MAE trees': ws.MAE_hgb_residual.map(f2), 'MAE CV': ws.MAE_cv.map(f2), 'Ratio': ws.ratio.map(f2)}))

# S26 additive features + Spearman
fa = pd.read_csv(W + '/features_additive_24h.csv')
sec('Table S26a.', 'Additive feature-group experiments at 24 h (A kinematic; B +rainfall; C +microseismic; D +spatial; E +dv/v; F all). Ratios to CV and to group A.',
    pd.DataFrame({'Design': fa.design.map(DES), 'Regime': fa.period.map(REG), 'Feature set': fa.feature_set, 'n': fa.n, 'MAE': fa.MAE.map(f2), 'Ratio vs CV': fa.ratio_vs_cv.map(f2), 'Ratio vs A': fa.ratio_vs_A.map(f2)}))
sp = pd.read_csv(W + '/kinematic_feature_spearman.csv', index_col=0)
sec('Table S26b.', 'Spearman correlations among kinematic features at training origins.', sp.map(f2).reset_index().rename(columns={'index': ''}))

# S27 instrument step
ss = pd.read_csv(W + '/step_sensitivity.csv')
keep = ['cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual', 'H3_resid_vs_direct']
d = ss[['horizon', 'design', 'sample', 'period', 'n']].copy(); d['design'] = d.design.map(DES); d['period'] = d.period.map(REG)
for k_ in keep: d[NAME.get(k_, 'Residual / direct trees')] = ss[k_].map(f2)
sec('Table S27.', 'Sensitivity to the 21 May 2014 instrument step: ratios to 1-day CV with and without forecasts whose origins fall between 18 May 12:00 and 28 May 12:00 (last column: residual over direct trees).', d)
open(OUT, 'w').write('\n'.join(out)); print('written', OUT, sum(len(x) for x in out))
