"""Main-text Tables 1-10 and Supplementary Tables S1-S15 as Markdown, generated from the result CSVs; nothing typed by hand.
Tables 1 and 5 carry no results: their text is kept in docs/manuscript/table1_literature.csv and table5_status.csv.
Regime labels everywhere: pre-onset; onset and acceleration; peak and deceleration.
A file missing from <results dir> is read from [fallback dir] (used only to rebuild the pre-fix tables for comparison).
Usage: python -I make_tables.py <results dir> <out dir> [fallback dir]"""
import sys, os, csv, importlib.metadata as md, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fmt import rci
from common import GROUPS
R, OUT = sys.argv[1], sys.argv[2]; FB = sys.argv[3] if len(sys.argv) > 3 else None
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
def rd(f, **kw):
    p = os.path.join(R, f)
    if not os.path.exists(p) and FB: p = os.path.join(FB, f)
    return pd.read_csv(p, **kw)
REG = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
PERS = ['pre_failure', 'failure_accel', 'post_failure']; PERA = PERS + ['all']
DES = {'temporal': 'Chronological', 'heldout_cluster': 'Held-out clusters'}
MOD = {'persistence': 'Persistence', 'const_velocity': 'CV, 1-day velocity', 'cv_3d': 'CV, 3-day velocity', 'cv_tuned': 'CV, tuned window',
       'kalman_llt': 'Kalman local linear trend', 'inverse_velocity': 'Inverse velocity', 'ridge_residual': 'Ridge, residual', 'hgb_direct': 'Boosted trees, direct',
       'hgb_residual': 'Boosted trees, residual', 'hgb_residual_tuned': 'Boosted trees, residual, nested tuning', 'lstm_direct': 'LSTM, direct', 'lstm_residual': 'LSTM, residual'}
MINUS = '−'
def f2(x, nd=2): return '' if pd.isna(x) else f'{x:.{nd}f}'.replace('-', MINUS)
def sg(x, nd=2): return '' if pd.isna(x) else (('+' if x >= 0 else MINUS) + f'{abs(x):.{nd}f}')
def ig(x): return '' if pd.isna(x) else f'{int(round(x)):,}'
def pv(p): return '' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')
def rat(r, a='ratio', lo='ratio_lo', hi='ratio_hi', sep='–'): return f'{f2(r[a])} ({rci(r[lo], r[hi], sep=sep)})'
def dif(r): return f"{sg(r['diff_mm'])} ({f2(r['diff_lo'])} to {f2(r['diff_hi'])})"
def table(cols, rows): return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])
main, supp = [], []
def T(lst, key, caption, cols, rows): lst.append(f'### {key}\n\n{caption}\n\n' + table(cols, rows))

# ---------------- Table 1 (literature) and Table 5 (status): text only
for key, fn, cap in [('Table 1', 'table1_literature.csv', 'Validation practice in recent displacement-forecasting studies whose full text we checked.'),
                     ('Table 5', 'table5_status.csv', 'Status of the analyses.')]:
    rows = list(csv.reader(open(os.path.join(ROOT, 'docs', 'manuscript', fn))))
    main.append((key, f'### {key}\n\n{cap}\n\n' + table(rows[0], rows[1:])))

# ---------------- Table 2: data used
I = rd('data_inventory.csv').set_index('key').value
def dd(s): return pd.Timestamp(s).strftime('%-d %b %Y')
def per(a, b):
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return f"{a.strftime('%-d %b')} to {dd(b)}" if a.year == b.year else f"{dd(a)} to {dd(b)}"
rows = [['ATS prism export, south-west wall (Quikslope5)', 'Coordinates (local mine grid, m) and atmospherically corrected slope-distance change (mm)',
         per(I.sw_first_date, I.sw_last_date), f"{ig(float(I.sw_rows))} rows ({ig(float(I.sw_unique_readings))} unique readings), {ig(float(I.sw_prisms))} prisms",
         f"Irregular; median interval between a prism's readings {float(I.sw_median_interval_h_all):.1f} h"],
        ['ATS prism export, west wall', 'Coordinates and cumulative 3D movement (inspected; not used in any analysis, no line-of-sight column)', per(I.ww_first_date, I.ww_last_date),
         f"{ig(float(I.ww_readings))} readings, {ig(float(I.ww_prisms))} prisms", f"Median {float(I.ww_median_interval_h):.1f} h"],
        ['Bureau of Meteorology station 029167 (Century Mine)', 'Daily rainfall to 09:00', '2013 to 2014', f"{ig(float(I.rain_days))} days, {ig(float(I.rain_missing_days))} missing", 'Daily'],
        ['Borehole geophone array', 'Located microseismic events (time, local magnitude, potency, location)', per(I.events_first_date, I.events_last_date), f"{ig(float(I.events_n))} events", 'Event-based'],
        ['Ambient-noise interferometry', 'Array-mean seismic velocity change (dv/v)', per(I.dvv_first_date, I.dvv_last_date), f"{ig(float(I.dvv_n))} values", f"{float(I.dvv_median_spacing_days):.0f} days"]]
T(main, 'Table 2', 'Data used (de Wit, 2025).', ['Source', 'Content', 'Period', 'Size', 'Sampling'], rows)

# ---------------- Table 3: data accounting
Dn = rd('rev_panel_denominators.csv', index_col=0).value; RC = rd('reading_counts.csv', index_col=0).value if os.path.exists(os.path.join(R, 'reading_counts.csv')) or FB else None
FC = rd('rev_forecast_counts.csv')
act, sh = float(Dn.active_rows_from_8jan), float(Dn.observed_share_from_8jan)
fa = FC[(FC.horizon == '24h') & (FC.period == 'all')].iloc[0]
vt = FC[FC.period == 'all'].set_index('horizon').valid_targets; v24 = FC[FC.horizon == '24h'].set_index('period').valid_targets
rows = [['Prisms', ig(float(Dn.n_prisms))],
        ['Rows in the export / unique readings after removing one exact duplicate', f"{ig(float(I.sw_rows))} / {ig(float(I.sw_unique_readings))}"],
        ['Six-hour steps, 8 Jan to 6 Aug 2014', ig(float(Dn.steps_from_8jan))],
        [f"Possible prism-bins ({ig(float(Dn.n_prisms))} × {ig(float(Dn.steps_from_8jan))})", ig(float(Dn.cartesian_from_8jan))],
        ["Active prism-bins (between each prism's first and last reading)", ig(act)],
        ['Active prism-bins with at least one reading', f"{ig(act * sh)} ({100 * sh:.1f}%)"],
        ['Active forecast origins in the seven test windows / with a reading', f"{ig(fa.active_origins)} / {ig(fa.observed_origins)}"],
        ['Valid targets at 6, 24 and 72 h', '; '.join(ig(vt[h]) for h in ['6h', '24h', '72h'])],
        ['Valid 24 h targets by regime: pre-onset; onset and acceleration; peak and deceleration', '; '.join(ig(v24[p]) for p in PERS)]]
T(main, 'Table 3', 'Data accounting, south-west wall prism export.', ['Quantity', 'Value'], rows)

# ---------------- Table 4: lost and surviving prisms
LV = rd('rev_lost_vs_surviving.csv').set_index('variable'); LP = rd('rev_lost_vs_surviving_prisms.csv', index_col=0)
LR = rd('rev2_lost_readings.csv', index_col=0).iloc[:, 0]; LC = rd('rev2_lost_contribution.csv')
def mq(r, g, nd):
    q = lambda x: f'{x:.{nd}f}' if nd else f'{x:.0f}'
    return f"{q(r[g + '_median'])} ({q(r[g + '_q25'])}–{q(r[g + '_q75'])}), n = {int(r[g + '_n'])}"
vf = lambda g: ' / '.join(ig(LC[(LC.group == g) & (LC.period == p)].valid_24h_forecasts.sum()) for p in PERS)
rows = [['Prisms', ig((LP.group == 'lost').sum()), ig((LP.group == 'surviving').sum()), ''],
        ['Unique readings, whole record', ig(LR.get('lost')), ig(LR.get('surviving')), ''],
        ['Valid 24 h forecasts: pre-onset / onset and acceleration / peak and deceleration', vf('lost'), vf('surviving'), '']]
for var, lab, nd in [('v1d_median_15_21Feb', 'Median 1-day velocity, 15–21 Feb (mm/day)', 1), ('v1d_max_15_21Feb', 'Maximum 1-day velocity, 15–21 Feb (mm/day)', 0),
                     ('v7d_at_21Feb', '7-day velocity on 21 Feb (mm/day)', 1), ('disp_since_1Feb_at_21Feb', 'Displacement, 1–21 Feb (mm)', 0)]:
    r = LV.loc[var]; rows.append([lab, mq(r, 'lost', nd), mq(r, 'surv', nd), pv(r.mannwhitney_p)])
T(main, 'Table 4', 'Prisms lost on 22–23 February compared with surviving prisms; medians with interquartile ranges; Mann-Whitney tests.', ['Quantity', 'Lost', 'Surviving', 'p'], rows)

# ---------------- Table 6: primary tests
C = rd('stats_comparisons_ci.csv')
H = C[C.hypothesis.fillna('').str.startswith('H')].copy(); H['_o'] = H.hypothesis + H.design.map({'temporal': '0', 'heldout_cluster': '1'}); H = H.sort_values('_o')
TXT = {'H1': 'Residual trees vs 1-day CV, pre-onset', 'H2': 'Residual trees vs 1-day CV, onset and acceleration', 'H3': 'Residual vs direct trees, all regimes'}
rows = [[r.hypothesis, TXT[r.hypothesis], DES[r.design].replace(' clusters', ' clusters'), f"{f2(r.MAE_model)} / {f2(r.MAE_ref)}", rat(r), dif(r), pv(r.DM_p_lag_h), pv(r.DM_p_lag28), pv(r.DM_p_holm)] for _, r in H.iterrows()]
T(main, 'Table 6', 'Pre-specified primary tests at 24 h. Ratio and difference are model over or minus reference, with 95% two-way block-bootstrap intervals. Holm correction over the six tests.',
  ['Hypothesis', 'Comparison', 'Design', 'MAE, model / reference (mm)', 'Ratio (95% CI)', 'Difference, mm (95% CI)', 'DM p, lag h', 'DM p, lag 28', 'Holm p'], rows)

# ---------------- Table 7: 24 h ratios to three CV references
S3 = rd('rev2_strong_baselines.csv'); CC = pd.concat([S3.assign(_src='rev2'), C.assign(_src='stats')])   # strong-baseline comparisons come from rev2_strong_baselines.csv (as in the manuscript)
REF = {'const_velocity': '1-day CV', 'cv_3d': '3-day CV', 'cv_tuned': 'Tuned CV'}
LAB7 = {'hgb_residual': 'Residual trees', 'hgb_residual_tuned': 'Residual trees, nested tuning', 'lstm_residual': 'Residual LSTM', 'kalman_llt': 'Kalman local linear trend', 'cv_3d': '3-day CV', 'cv_tuned': 'Tuned CV'}
ORDER7 = [('hgb_residual', 'const_velocity', 'temporal'), ('hgb_residual', 'cv_3d', 'temporal'), ('hgb_residual', 'cv_tuned', 'temporal'), ('hgb_residual', 'cv_3d', 'heldout_cluster'),
          ('hgb_residual_tuned', 'cv_3d', 'temporal'), ('lstm_residual', 'const_velocity', 'temporal'), ('lstm_residual', 'cv_3d', 'temporal'), ('lstm_residual', 'cv_tuned', 'temporal'),
          ('lstm_residual', 'cv_3d', 'heldout_cluster'), ('kalman_llt', 'cv_3d', 'temporal'), ('cv_3d', 'const_velocity', 'temporal'), ('cv_tuned', 'const_velocity', 'temporal')]
rows = []
for m, ref, d in ORDER7:
    s = CC[(CC.horizon == '24h') & (CC.model == m) & (CC.reference == ref) & (CC.design == d)].drop_duplicates('period').set_index('period')
    rows.append([LAB7[m], REF[ref], DES[d]] + [rat(s.loc[p]) if p in s.index else '' for p in PERA])
T(main, 'Table 7', '24 h MAE ratios of learned models and the Kalman filter to three constant-velocity (CV) references, with 95% two-way block-bootstrap intervals. Tuned CV is available for the chronological design only. Values below 1 favour the model.',
  ['Model', 'Reference', 'Design'] + [REG[p] for p in PERA], rows)

# ---------------- Table 8: 24 h MAE, chronological
M = rd('stats_metrics_ci.csv'); M8 = M[(M.horizon == '24h') & (M.design == 'temporal')]
STAT = {'persistence': 'Pre-specified', 'const_velocity': 'Pre-specified', 'cv_3d': 'Added after first results', 'cv_tuned': 'Added after first results', 'kalman_llt': 'Added after first results',
        'inverse_velocity': 'Pre-specified', 'ridge_residual': 'Pre-specified', 'hgb_direct': 'Pre-specified', 'hgb_residual': 'Pre-specified', 'hgb_residual_tuned': 'Added after first results',
        'lstm_direct': 'Added after first results', 'lstm_residual': 'Added after first results'}
LAB8 = {**MOD, 'const_velocity': 'CV, 1-day velocity (primary reference)', 'cv_tuned': 'CV, velocity window tuned on training data'}
nn = M8[M8.model == 'const_velocity'].set_index('period').n
rows = []
for m in STAT:
    s = M8[M8.model == m].set_index('period')
    if s.empty: continue
    rows.append([LAB8[m], STAT[m]] + [f"{f2(s.loc[p, 'MAE'])} ({f2(s.loc[p, 'MAE_lo'])}–{f2(s.loc[p, 'MAE_hi'])})" for p in PERA])
T(main, 'Table 8', '24 h MAE (mm) with 95% two-way block-bootstrap intervals, chronological design. Held-out cluster values are in Supplementary Table S22.',
  ['Model', 'Status'] + [f"{REG[p]} (n = {ig(nn[p])})" for p in PERA], rows)

# ---------------- Table 9: ratios to 1-day CV at 6 and 72 h, chronological
rows = []
for m in ['cv_3d', 'cv_tuned', 'kalman_llt', 'hgb_residual', 'hgb_residual_tuned', 'lstm_residual', 'inverse_velocity']:
    s = C[(C.model == m) & (C.reference == 'const_velocity') & (C.design == 'temporal')].set_index(['horizon', 'period'])
    rows.append([MOD[m]] + [rat(s.loc[(h, p)]) if (h, p) in s.index else '' for h in ['6h', '72h'] for p in PERS])
T(main, 'Table 9', 'MAE ratio to 1-day CV at 6 and 72 h (95% CI), chronological design.', ['Model'] + [f"{h[:-1]} h {k}" for h in ['6h', '72h'] for k in ['pre', 'onset', 'peak']], rows)

# ---------------- Table 10: intervals at 24 h
CR = rd('coverage_revision.csv'); CR = CR[CR.horizon == '24h']
def cr(per, sp, m): return CR[(CR.period == per) & (CR.speed == sp) & (CR.method == m)].iloc[0]
rows = []
for per, sp, lab in [('pre_failure', 'all', 'Pre-onset, all speeds'), ('pre_failure', '>=10', 'Pre-onset, ≥10 mm/day'), ('failure_accel', 'all', 'Onset and acceleration, all speeds'),
                     ('failure_accel', '>=10', 'Onset and acceleration, ≥10 mm/day'), ('post_failure', 'all', 'Peak and deceleration, all speeds'), ('post_failure', '>=10', 'Peak and deceleration, ≥10 mm/day'), ('all', 'all', 'All')]:
    a, b = cr(per, sp, 'split'), cr(per, sp, 'velocity')
    rows.append([lab, ig(a.n), 'Split / speed-conditioned', f"{a.coverage:.2f} / {b.coverage:.2f}", f"{a.width_median:.1f} / {b.width_median:.1f}", f"{a.interval_score_mean:.1f} / {b.interval_score_mean:.1f}"])
T(main, 'Table 10', 'Reliability, sharpness and interval score of nominal 90% intervals at 24 h, chronological design. Coverage is empirical, not guaranteed.',
  ['Regime', 'Forecasts', 'Calibration', 'Coverage', 'Median width (mm)', 'Interval score'], rows)

# ================= Supplement
# S2: features. Definitions are text (docs/manuscript/tableS2_features.csv, grouped as in the supplement); the feature names must equal common.GROUPS
S2 = list(csv.reader(open(os.path.join(ROOT, 'docs', 'manuscript', 'tableS2_features.csv'), encoding='utf-8')))
listed = [f.strip() for r in S2[1:] for f in r[1].split(',')]
assert sorted(listed) == sorted(f for fs in GROUPS.values() for f in fs), 'tableS2_features.csv does not list the features in common.GROUPS'
T(supp, 'S2', 'Features.', S2[0], S2[1:])

# S3: MAE by model, regime and design
MA = rd('metrics_taskA.csv')
for h in ['6h', '24h', '72h']:
    rows = []
    for m in ['persistence', 'const_velocity', 'inverse_velocity', 'ridge_residual', 'hgb_direct', 'hgb_residual']:
        s = MA[(MA.horizon == h) & (MA.model == m)].set_index(['design', 'period']).MAE
        rows.append([MOD[m].replace('CV, 1-day velocity', 'Constant velocity')] + [f2(s.get((d, p))) for d in ['temporal', 'heldout_cluster'] for p in PERA])
    T(supp, f'S3 {h}', f'MAE (mm) by model, regime and design, {h[:-1]} h.', ['Model'] + [f"{'Chrono' if d == 'temporal' else 'Held-out'}, {REG[p] if p != 'all' else 'All'}" for d in ['temporal', 'heldout_cluster'] for p in PERA], rows)

# S4: pairwise tests at 24 h
TA = rd('tests_taskA.csv'); TA = TA[TA.horizon == '24h']
LAB4 = {('const_velocity', 'persistence'): 'Constant velocity vs persistence', ('hgb_residual', 'const_velocity'): 'Residual trees vs constant velocity',
        ('hgb_residual', 'hgb_direct'): 'Residual trees vs direct trees', ('hgb_residual', 'inverse_velocity'): 'Residual trees vs inverse velocity'}
rows = []
for (m, ref), lab in LAB4.items():
    for d in (['temporal'] if ref == 'persistence' else ['temporal', 'heldout_cluster']):
        for p in PERS:
            r = TA[(TA.model == m) & (TA.reference == ref) & (TA.design == d) & (TA.period == p)].iloc[0]
            rows.append([lab, 'Chrono' if d == 'temporal' else 'Held-out', REG[p], f"{f2(r.MAE_ratio)} ({rci(r.ratio_ci_lo, r.ratio_ci_hi, sep=' to ')})", pv(r.DM_p)])
T(supp, 'S4', 'Pairwise tests at 24 h: MAE ratio (model / reference) with a 95% two-way block-bootstrap interval (bootstrap.py, 2,000 replicates) and the two-sided Diebold-Mariano p-value (Newey-West, lag 4).',
  ['Comparison', 'Design', 'Period', 'Ratio (95% CI)', 'DM p'], rows)

# S5: interval coverage
CA = rd('coverage_taskA.csv')
rows = [[f"{r.horizon[:-1]} h", REG[r.period], ig(r.n), f2(r.coverage_qr), f2(r.coverage_cqr), f2(r.coverage_aci), f2(r.width_qr, 1), f2(r.width_cqr, 1), f2(r.width_aci, 1)]
        for h in ['6h', '24h', '72h'] for p in PERA for _, r in CA[(CA.horizon == h) & (CA.period == p)].iterrows()]
T(supp, 'S5', 'Interval coverage (target 0.90), chronological design. Widths are medians.', ['Horizon', 'Period', 'n', 'Coverage QR', 'Coverage CQR', 'Coverage ACI', 'Width QR (mm)', 'Width CQR (mm)', 'Width ACI (mm)'], rows)

# S6: exceedance
TB = rd('metrics_taskB.csv')
rows = [[int(r.threshold_mm_day), REG[r.period], ig(r.n), ig(r.positives), f2(r.PR_AUC_ml), f2(r.PR_AUC_velocity_now), f2(r.ROC_AUC_ml), f2(r.ROC_AUC_velocity_now), f2(r.recall_ml), f2(r.recall_velocity_now), f2(r.false_alarm_ml), f2(r.false_alarm_velocity_now)]
        for t in sorted(TB.threshold_mm_day.unique()) for p in PERA for _, r in TB[(TB.threshold_mm_day == t) & (TB.period == p)].iterrows()]
T(supp, 'S6', 'Task B: 24-hour velocity exceedance.', ['Threshold (mm/day)', 'Period', 'n', 'Positives', 'PR-AUC ML', 'PR-AUC velocity', 'ROC-AUC ML', 'ROC-AUC velocity', 'Recall ML', 'Recall velocity', 'False alarm ML', 'False alarm velocity'], rows)

# S7: inverse-velocity back-analysis
TC = rd('taskC_summary.csv')
def bin_lab(s): a, b = s.strip('(]').split(', '); return f'{int(float(a))} to {int(float(b))}'
rows = [[bin_lab(r.days_before_onset), ig(r.n), f2(r.share_accel), f2(r.median_err_days) if pd.notna(r.median_err_days) else 'none', f2(r.mad_err) if pd.notna(r.mad_err) else 'none'] for _, r in TC.iterrows()]
T(supp, 'S7', 'Task C: inverse-velocity back-analysis of the 23 Feb onset time.', ['Days before onset', 'Forecasts', 'Share accelerating', 'Median error (days)', 'MAD of error (days)'], rows)

# S8: ablation
AB = rd('ablation_taskA_24h.csv')
GL = {'none': 'None', 'kinematic': 'Kinematic', 'spatial': 'Spatial', 'rain': 'Rainfall', 'seismic': 'Seismic', 'dvv': 'dv/v'}
rows = [[GL.get(r.dropped, r.dropped)] + [f2(r[f'MAE_{p}']) for p in PERA] for _, r in AB.iterrows()]
T(supp, 'S8', 'Feature-group ablation: 24 h, chronological design, residual boosted trees; MAE (mm).', ['Group removed'] + [REG[p] for p in PERA], rows)

# S9: SHAP
a = rd('shap_mean_abs_train_to_2014-02-23.csv', index_col=0).iloc[:, 0]; b = rd('shap_mean_abs_train_to_2014-04-01.csv', index_col=0).iloc[:, 0]
top = a.sort_values(ascending=False).head(12).index
T(supp, 'S9', f'Mean absolute SHAP values (mm), 24 h residual model; the 12 largest of {len(a)} features.', ['Feature', 'Trained to 23 Feb', 'Trained to 1 Apr'], [[f, f2(a[f]), f2(b[f])] for f in top])

# S10: regime switch, protocol and harmonised intervals
SW = rd('switch_tests.csv'); SW = SW[(SW.horizon == '24h') & (SW.reference == 'const_velocity')]
if 'ci_lo_protocol' not in SW: SW = SW.assign(ci_lo_protocol=SW.ci_lo, ci_hi_protocol=SW.ci_hi, ci_lo=np.nan, ci_hi=np.nan)
RL = {'switch_A': 'A (3 mm/day)', 'switch_B': 'B (training-chosen)'}
for lab, lo, hi, cap in [('S10a', 'ci_lo_protocol', 'ci_hi_protocol', 'as specified in the protocol: 95% prism bootstrap, 500 resamples, seed 0 (Phase 3 settings)'),
                         ('S10b', 'ci_lo', 'ci_hi', 'harmonised: shared two-way block bootstrap, 2,000 replicates')]:
    rows = []
    for m in ['switch_A', 'switch_B']:
        for d in ['temporal', 'heldout_cluster']:
            s = SW[(SW.model == m) & (SW.design == d)].set_index('period')
            rows.append([RL[m], 'Chrono' if d == 'temporal' else 'Held-out'] + [f"{f2(s.loc[p, 'MAE_ratio'])} ({rci(s.loc[p, lo], s.loc[p, hi], sep=' to ')})" if pd.notna(s.loc[p, lo]) else f2(s.loc[p, 'MAE_ratio']) for p in PERA])
    T(supp, lab, f'Regime switch: MAE ratio to constant velocity at 24 h; intervals {cap}.', ['Rule', 'Design'] + [REG[p] for p in PERA], rows)
CU = rd('switch_chosen_cutoffs.csv'); CU = CU[CU.design == 'temporal']
cut = lambda x: 'infinity' if np.isinf(x) else f'{x:g}'
rows = [[pd.Timestamp(w).strftime('%-d %b')] + [cut(CU[(CU.window == w) & (CU.horizon == h)].c_chosen.iloc[0]) for h in ['6h', '24h', '72h']] for w in sorted(CU.window.unique())]
T(supp, 'S10 cut-offs', 'Cut-offs chosen by rule B, chronological design (mm/day; infinity means the ML forecast is always used).', ['Test window start', '6 h', '24 h', '72 h'], rows)

# S11: software versions (installed) and settings
PKG = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'shap', 'matplotlib', 'torch']
def ver(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return 'not installed'
supp.append(('S11', '### S11\n\nSoftware versions read from the running environment.\n\n' + table(['Package', 'Version'], [['Python', sys.version.split()[0]]] + [[p, ver(p)] for p in PKG])))

# S12: hyperparameter sensitivity
SE = rd('sensitivity_hgb_24h.csv')
def slab(s):
    if s == 'default': return 'Default'
    k, v = s.split('='); v = float(v); v = f'{v:g}'
    return {'learning_rate': f'Learning rate {v}', 'max_leaf_nodes': f'{v} leaves', 'min_samples_leaf': f'{v} samples per leaf', 'max_iter': f'{v} iterations', 'l2_regularization': f'L2 penalty {v}'}[k]
rows = [[slab(r.setting)] + [f2(r[f'ratio_vs_cv_{p}']) for p in PERA] for _, r in SE.iterrows()]
T(supp, 'S12', 'Hyperparameter sensitivity of the residual boosted trees (24 h, chronological): MAE ratio to constant velocity.', ['Setting'] + [REG[p] for p in PERA], rows)

# S13: LSTM tests
LT = rd('lstm_tests.csv')
rows = []
for h in ['6h', '24h', '72h']:
    for d in ['temporal', 'heldout_cluster']:
        for m in ['lstm_direct', 'lstm_residual']:
            for ref in ['const_velocity', 'hgb_residual']:
                for p in PERA:
                    s = LT[(LT.horizon == h) & (LT.design == d) & (LT.model == m) & (LT.reference == ref) & (LT.period == p)]
                    if s.empty: continue
                    r = s.iloc[0]
                    rows.append([f"{h[:-1]} h", DES[d], REG[p], m.replace('lstm_', 'LSTM '), 'Constant velocity' if ref == 'const_velocity' else 'Boosted trees, residual', f2(r.MAE_model), f2(r.MAE_ref),
                                 f"{f2(r.MAE_ratio)} ({rci(r.ci_lo, r.ci_hi)})", pv(r.DM_p)])
T(supp, 'S13', 'LSTM forecasts: MAE ratio to the reference with a 95% two-way block-bootstrap interval and Diebold-Mariano p-value (Newey-West). Seed 0.',
  ['Horizon', 'Design', 'Regime', 'Model', 'Reference', 'MAE model (mm)', 'MAE reference (mm)', 'Ratio (95% CI)', 'DM p'], rows)

# S14: seeds
rows = []
for s_ in range(5):
    f = 'lstm_tests.csv' if s_ == 0 else f'lstm_tests_seed{s_}.csv'
    x = rd(f); x = x[(x.horizon == '24h') & (x.design == 'temporal') & (x.model == 'lstm_residual') & (x.reference == 'const_velocity')].set_index('period')
    rows.append([s_] + [f2(x.loc[p, 'MAE_ratio']) for p in PERA])
T(supp, 'S14', 'LSTM random-seed check (24 h, chronological, residual LSTM): MAE ratio to constant velocity.', ['Seed'] + [REG[p] for p in PERA], rows)

def write(lst, fn, title):
    txt = f'# {title}\n\nGenerated by src/make_tables.py from the CSVs in results/. Do not edit by hand.\n\n' + '\n\n'.join(x[1] if isinstance(x, tuple) else x for x in lst) + '\n'
    open(os.path.join(OUT, fn), 'w').write(txt)
main.sort(key=lambda x: int((x[1] if isinstance(x, tuple) else x).split('\n')[0].split()[-1]))
write(main, 'tables_main.md', 'Main-text Tables 1 to 10')
write(supp, 'tables_supp_S1_S15.md', 'Supplementary Tables S2 to S14')
print('tables written to', OUT)
