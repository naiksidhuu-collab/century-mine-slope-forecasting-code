"""Supplementary Tables S28-S32 (second review round) as Markdown.

Usage: python -I supp_tables_rev2.py <work_dir> <out_md>
Reads stats_comparisons_ci.csv and the rev2_*.csv files written by stats_revision.py and revision2.py.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fmt import rci

import pandas as pd

W, OUT = sys.argv[1], sys.argv[2]
REG = {'pre_failure': 'Pre-onset', 'failure_accel': 'Onset and acceleration', 'post_failure': 'Peak and deceleration', 'all': 'All'}
DES = {'temporal': 'Chronological', 'heldout_cluster': 'Held-out clusters'}
MOD = {'const_velocity': '1-day CV', 'cv_3d': '3-day CV', 'cv_tuned': 'Tuned CV', 'kalman_llt': 'Kalman LLT', 'persistence': 'Persistence',
       'hgb_residual': 'Residual trees', 'hgb_residual_tuned': 'Residual trees (nested tuning)', 'hgb_direct': 'Direct trees',
       'ridge_residual': 'Residual ridge', 'lstm_residual': 'Residual LSTM', 'lstm_direct': 'Direct LSTM', 'inverse_velocity': 'Inverse velocity'}
ORD = ['pre_failure', 'failure_accel', 'post_failure', 'all']
PO = {p: i for i, p in enumerate(ORD)}
DO = {'temporal': 0, 'heldout_cluster': 1}
CLS = {'<1': '<1', '1-3': '1–3', '<3': '<3', '3-10': '3–10', '>=10': '≥10',
       'accelerating (a >= 2)': 'accelerating (a ≥ 2)', 'decelerating (a <= -2)': 'decelerating (a ≤ −2)', 'steady (|a| < 2)': 'steady (−2 < a < 2)', 'unknown': 'unknown'}
CO = {k: i for i, k in enumerate(CLS)}


def srt(df, cls=None):
    df = df.assign(_d=df.design.map(DO), _p=df.period.map(PO))
    keys = ['_d', '_p']
    if cls:
        df = df.assign(_c=df[cls].map(CO)); keys.append('_c')
    return df.sort_values(keys)


def ci(r, a='ratio', lo='ratio_lo', hi='ratio_hi'):
    return f"{r[a]:.2f} ({rci(r[lo], r[hi])})"   # ends within 0.005 of 1 printed to 3 decimals (fmt.py)


def p(v):
    return '<0.001' if v < 0.001 else f"{v:.3f}"


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


md = []

# ---------- S28: hypotheses
S = pd.read_csv(f'{W}/stats_comparisons_ci.csv')
H = S[S.hypothesis.isin(['H1', 'H2', 'H3']) & (S.horizon == '24h')].copy()
TXT = {'H1': ('ML adds skill over kinematic extrapolation during slow deformation', 'Residual trees vs 1-day CV, pre-onset, 24 h', 'Ratio below 1'),
       'H2': ('The advantage deteriorates during accelerating deformation', 'Residual trees vs 1-day CV, onset and acceleration, 24 h', 'Ratio above 1'),
       'H3': ('Residual learning beats direct learning', 'Residual vs direct trees, all regimes, 24 h', 'Ratio below 1')}
rows = []
for h in ['H1', 'H2', 'H3']:
    for d in ['temporal', 'heldout_cluster']:
        r = H[(H.hypothesis == h) & (H.design == d)].iloc[0]
        rows.append([h, TXT[h][0], TXT[h][1], DES[d], ci(r), f"{r.diff_mm:+.2f} ({r.diff_lo:+.2f} to {r.diff_hi:+.2f})", p(r.DM_p_lag_h), p(r.DM_p_lag28), p(r.DM_p_holm), TXT[h][2]])
md += ['## S28. Hypotheses, comparisons, tests and adjustment',
       'Status: comparisons (model, reference, horizon, regimes, designs) specified before any result; hypotheses formalised afterwards; not externally preregistered. '
       'Effect sizes are primary: MAE ratio and MAE difference (mm) with 95% two-way block-bootstrap intervals (prisms within spatial clusters, 3-day blocks within regimes; 2,000 replicates), conditional on this single event. '
       'DM p-values use the cross-prism mean loss differential per origin with a Newey-West variance at lag h (primary) and lag 28 (7 days, sensitivity). '
       'Holm adjustment is over these six tests only, because they are the only comparisons whose model, reference, horizon and designs were fixed before the results. '
       'With the 7-day lag, H2 on held-out clusters gives p = 0.059; its bootstrap interval excludes 1. All other p-values in the supplement are unadjusted and descriptive.',
       table(['Hypothesis', 'Question', 'Comparison', 'Design', 'MAE ratio (95% CI)', 'MAE difference, mm (95% CI)', 'DM p, lag h', 'DM p, lag 28', 'Holm p (lag h)', 'Supported if'], rows)]

# ---------- S29: strong baselines
B = pd.read_csv(f'{W}/rev2_strong_baselines.csv')
md += ['## S29. Forecast skill against 3-day and tuned constant velocity',
       'Status: added after first results, exploratory. MAE ratio (95% two-way block-bootstrap interval) of each model to the stated reference; below 1 favours the model. '
       'Tuned CV chooses its velocity window on training data in each walk-forward window and exists in the chronological design only. LSTM held-out forecasts exist at 24 h only.']
for ref in ['cv_3d', 'cv_tuned', 'const_velocity']:
    sub = B[B.reference == ref]
    if sub.empty:
        continue
    rows = []
    for (hz, d, m), g in sub.groupby(['horizon', 'design', 'model'], sort=False):
        g = g.set_index('period')
        rows.append([hz.replace('h', ' h'), DES[d], MOD.get(m, m)] + [ci(g.loc[q]) if q in g.index else '–' for q in ORD])
    rows.sort(key=lambda r: (int(r[0].split()[0]), r[1], r[2]))
    md += [f"**Reference: {MOD[ref]}**", table(['Horizon', 'Design', 'Model', 'Pre-onset', 'Onset and acceleration', 'Peak and deceleration', 'All'], rows)]

# ---------- S30: speed and acceleration classes
C = srt(pd.read_csv(f'{W}/rev2_speed_acc_classes.csv').assign(_g=lambda d: d.grouping.ne('speed_class')), 'cls').sort_values(['_g', '_d', '_p', '_c'])
rows = []
for _, r in C.iterrows():
    rows.append([DES[r.design], REG.get(r.period, r.period), 'Speed (mm/day)' if r.grouping == 'speed_class' else '1-day acceleration (mm/day²)', CLS.get(r.cls, r.cls), f"{int(r.n):,}",
                 f"{r.MAE_const_velocity:.2f}", f"{r.MAE_cv_3d:.2f}", f"{r.ratio_hgb_residual_vs_cv1d:.2f}", f"{r.ratio_hgb_residual_vs_cv3d:.2f}",
                 f"{r.ratio_lstm_residual_vs_cv3d:.2f}", f"{r.ratio_kalman_llt_vs_cv3d:.2f}"])
md += ['## S30. Forecast skill by speed and acceleration at the origin (24 h)',
       'Status: added after first results, exploratory. Speed is the absolute 1-day velocity at the origin; acceleration classes: decelerating (a ≤ −2), steady (−2 < a < 2), accelerating (a ≥ 2 mm/day²); unknown where the acceleration cannot be computed. MAE in mm; ratios are MAE ratios.',
       table(['Design', 'Regime', 'Grouping', 'Class', 'Forecasts', 'MAE 1-day CV', 'MAE 3-day CV', 'Trees / 1-day CV', 'Trees / 3-day CV', 'LSTM / 3-day CV', 'Kalman / 3-day CV'], rows)]

# ---------- S31: by pre-onset velocity
V = srt(pd.read_csv(f'{W}/rev2_by_preonset_velocity.csv'), 'v7d_class')
rows = []
for _, r in V.iterrows():
    rows.append([DES[r.design], REG.get(r.period, r.period), CLS.get(r.v7d_class, r.v7d_class), int(r.prisms), int(r.lost_prisms), f"{int(r.n):,}", f"{r.MAE_const_velocity:.2f}",
                 f"{r.ratio_hgb_residual_vs_cv1d:.2f}", f"{r.ratio_hgb_residual_vs_cv3d:.2f}", f"{r.ratio_lstm_residual_vs_cv1d:.2f}"])
md += ['## S31. Forecast skill by pre-onset velocity class (24 h)',
       'Status: added after first results, exploratory. Prisms grouped by their absolute 7-day velocity on 21 Feb 2014 (mm/day); prisms without a reading 7 days earlier are not classed. '
       'Lost prisms contribute pre-onset forecasts (and one onset-period forecast). After the onset each class contains only its surviving prisms.',
       table(['Design', 'Regime', '7-day velocity class', 'Prisms', 'Of which lost', 'Forecasts', 'MAE 1-day CV (mm)', 'Trees / 1-day CV', 'Trees / 3-day CV', 'LSTM / 1-day CV'], rows)]

L = pd.read_csv(f'{W}/rev2_lost_contribution.csv').assign(_p=lambda d: d.period.map(PO)).sort_values(['group', '_p'])
rows = [[{'lost': 'Lost', 'surviving': 'Surviving'}.get(r.group, 'Other'), REG.get(r.period, r.period), int(r.prisms), f"{int(r.unique_readings) if pd.notna(r.unique_readings) else 0:,}", f"{int(r.active_bins):,}", f"{int(r.observed_bins):,}", f"{int(r.valid_24h_forecasts) if pd.notna(r.valid_24h_forecasts) else 0:,}"] for _, r in L.iterrows()]
md += ['**Contribution of lost, surviving and other prisms.** Lost: the 25 prisms that stopped on 22 and 23 Feb. Surviving: the 113 prisms reporting before 1 Feb and after 15 Mar. Other: the remaining 22 prisms (started late or stopped at other times). All columns cover the test period, 1 Feb to 7 Aug 2014.',
       table(['Group', 'Regime', 'Prisms', 'Readings', 'Active prism-bins', 'Observed prism-bins', 'Valid 24 h forecasts'], rows)]

# ---------- S32: freshness
F = srt(pd.read_csv(f'{W}/rev2_freshness.csv').query("grouping == 'fresh'"))
SH = pd.read_csv(f'{W}/rev2_freshness_shares.csv')
rows = []
for _, r in F.iterrows():
    rows.append([DES[r.design], REG.get(r.period, r.period), r.cls, f"{int(r.n):,}", f"{r.MAE_const_velocity:.2f}", f"{r.MAE_cv_3d:.2f}",
                 f"{r.ratio_hgb_residual_vs_cv1d:.2f}", f"{r.ratio_lstm_residual_vs_cv1d:.2f}", f"{r.ratio_hgb_residual_vs_cv3d:.2f}"])
shares = '; '.join(f"{REG.get(r.period, r.period)} {100 * r.share:.0f}%" for _, r in SH[SH.fresh.str.contains('carried')].assign(_p=lambda d: d.period.map(PO)).sort_values('_p').iterrows())
md += ['## S32. Fresh and stale observations',
       'Status: added after first results, exploratory. Every scored origin has a reading at the origin, because targets require observed endpoints. '
       'The 1-day velocity start point (24 h before the origin) may be carried forward from an earlier reading (at most 24 h). '
       f'Share of valid 24 h origins with a carried-forward start point: {shares}.',
       table(['Design', 'Regime', 'Origin class', 'Forecasts', 'MAE 1-day CV (mm)', 'MAE 3-day CV (mm)', 'Trees / 1-day CV', 'LSTM / 1-day CV', 'Trees / 3-day CV'], rows)]
T = pd.read_csv(f'{W}/rev2_strict_freshness.csv').query("sample == 'fully observed origins'").assign(_d=lambda d: d.design.map(DO)).sort_values('_d', kind='stable')
rows = [[r.test, DES[r.design], REG.get(r.period, r.period), f"{MOD.get(r.model, r.model)} vs {MOD.get(r.reference, r.reference)}", f"{int(r.n):,}", ci(r),
         f"{r.diff_mm:+.2f}", p(r.DM_p_lag_h)] for _, r in T.iterrows()]
md += ['**Strict-freshness re-estimate.** The primary comparisons repeated on fully observed origins only (origin and velocity start point both observed); results on all valid origins are in S28 and S29. Unadjusted p-values.',
       table(['Test', 'Design', 'Regime', 'Comparison', 'Forecasts', 'MAE ratio (95% CI)', 'Difference (mm)', 'DM p, lag h'], rows)]

N = pd.read_csv(f'{W}/rev2_noise_units.csv')
N = srt(N[N.model.isin(['const_velocity', 'cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual'])])
rows = [[DES[r.design], REG.get(r.period, r.period), MOD.get(r.model, r.model), f"{int(r.n):,}", f"{r.MAE:.2f} ({r.MAE_lo:.2f}–{r.MAE_hi:.2f})", f"{r.MAE_in_sigma:.1f}"] for _, r in N.iterrows()]
_inv = pd.read_csv(W + '/data_inventory.csv').set_index('key')['value']; _s = float(_inv['noise_sigma_mm'])
md += [f'**Errors relative to measurement noise (24 h).** σ = {_s:.2f} mm per reading (robust SD on stable prisms, data_inventory.py); the noise SD of a displacement increment is √2·σ = {_s * 2 ** 0.5:.2f} mm. MAE in mm with 95% block-bootstrap interval, and in units of σ.',
       table(['Design', 'Regime', 'Model', 'Forecasts', 'MAE (95% CI)', 'MAE / σ'], rows)]

open(OUT, 'w').write('\n\n'.join(md) + '\n')
print('wrote', OUT)
