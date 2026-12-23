"""Revised figures 2, 3, 5, 6 and 7 (Figure 4 is drawn by fig_schematic.py). Reads only results CSVs (figure_data.py and the
analysis scripts). Usage: python -I figures_revision.py <results dir> <figure dir>"""
import sys, os, numpy as np, pandas as pd, matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 300})
C = {'const_velocity': '#191919', 'cv_3d': '#8c8c8c', 'kalman_llt': '#00b894', 'hgb_residual': '#257de0', 'lstm_residual': '#f47230', 'hgb_residual_tuned': '#6a4ce2', 'inverse_velocity': '#f2a600'}
LAB = {'const_velocity': 'Constant velocity (1-day)', 'cv_3d': 'Constant velocity (3-day)', 'kalman_llt': 'Kalman local linear trend', 'hgb_residual': 'Boosted trees, residual',
       'lstm_residual': 'LSTM, residual', 'hgb_residual_tuned': 'Boosted trees, residual, nested tuning', 'inverse_velocity': 'Inverse velocity'}
PER = [('pre_failure', 'Pre-onset\n(1-22 Feb)'), ('failure_accel', 'Onset and\nacceleration\n(23 Feb-31 Mar)'), ('post_failure', 'Peak and\ndeceleration\n(1 Apr-6 Aug)')]
ONSET = pd.Timestamp('2014-02-23'); BLAST = pd.Timestamp('2014-02-11 10:40')
PR = pd.read_csv(W + '/figdata_prisms.csv', index_col=0); lost = PR.index[PR.lost]
# ---------- Fig 2: map with lost prisms and microseismic epicentres
loc = PR[['E', 'N']]; disp = PR.abs_disp_10Mar_mm
ev = pd.read_csv(W + '/figdata_events.csv', parse_dates=['t'])
fig, ax = plt.subplots(figsize=(6.6, 5.2))
ax.scatter(ev.E, ev.N, s=4, color='#f2a600', alpha=0.35, linewidths=0, label='Microseismic events, 25 Dec 2013-1 Apr 2014', zorder=1)
bl = ev[(ev.t >= BLAST) & (ev.t < BLAST + pd.Timedelta('1h'))].sort_values('ML').iloc[-1]   # documented blast: largest event within the hour
sc = ax.scatter(loc.E, loc.N, c=np.log10(disp.reindex(loc.index).clip(lower=1)), cmap='Blues', vmin=0, vmax=3.3, s=26, edgecolors='#555555', linewidths=0.4, zorder=2)
ax.scatter(loc.loc[loc.index.isin(lost), 'E'], loc.loc[loc.index.isin(lost), 'N'], s=70, facecolors='none', edgecolors='#d62728', linewidths=1.1, zorder=3, label=f'Prism lost 22-23 Feb (n = {len(lost)})')
ax.plot(bl.E, bl.N, marker='*', ms=13, color='#f47230', markeredgecolor='#191919', ls='', zorder=4, label='11 Feb blast')
cb = fig.colorbar(sc, ax=ax, shrink=0.85); cb.set_label('|LOS displacement| by 10 Mar 2014 (mm, log scale)'); cb.set_ticks([0, 1, 2, 3]); cb.set_ticklabels(['1', '10', '100', '1000'])
ax.set_xlabel('Mine grid Easting (m)'); ax.set_ylabel('Mine grid Northing (m)'); ax.set_aspect('equal')
xl = loc.E.min() - 150, loc.E.max() + 150; yl = loc.N.min() - 150, loc.N.max() + 150; ax.set_xlim(xl); ax.set_ylim(yl)
# 100 m scale bar (mine-grid coordinates are in metres)
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); bx, by = x1 - 0.05 * (x1 - x0) - 100, y1 - 0.06 * (y1 - y0)
ax.plot([bx, bx + 100], [by, by], color='#191919', lw=2); ax.text(bx + 50, by + 0.015 * (y1 - y0), '100 m', ha='center', va='bottom', fontsize=7)
ax.legend(frameon=False, fontsize=7, loc='lower left'); ax.set_title('South-west wall prisms, lost prisms and microseismic epicentres', fontsize=8.5)
ax.text(0.99, 0.01, 'Local mine-grid coordinates as exported; not georeferenced.\nNo geological or structural map is available in the public dataset.', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.3, color='#555555')
fig.tight_layout(); fig.savefig(O + '/fig2_prism_map.png'); plt.close(fig)
# ---------- Fig 3: availability with reporting count and lost prisms
obs = pd.read_csv(W + '/figdata_availability.csv', parse_dates=['day']).set_index(['Prism', 'day']).bins_observed.unstack(fill_value=0)
grp = PR.group   # surviving (reported before 1 Feb and after 15 Mar), other (neither surviving nor lost at the onset), lost
order = [p for gname in ('surviving', 'other', 'lost') for p in loc.loc[loc.index.isin(grp.index[grp == gname])].sort_values('N').index]
obs = obs.reindex(order).fillna(0)
fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 6), sharex=True, gridspec_kw={'height_ratios': [1, 3.2]})
a0.plot(range(obs.shape[1]), (obs > 0).sum(axis=0).values, color='#257de0', lw=1.3); a0.set_ylabel('Prisms reporting\nper day')
img = np.where(obs.values > 0, grp.reindex(obs.index).map({'surviving': 1, 'other': 3, 'lost': 2}).values[:, None], 0)
from matplotlib.colors import ListedColormap
a1.imshow(img, aspect='auto', cmap=ListedColormap(['white', '#9ecae1', '#d62728', '#8c8c8c']), interpolation='nearest', extent=[0, obs.shape[1], obs.shape[0], 0], vmin=0, vmax=3)
n_surv, n_oth = int((grp == 'surviving').sum()), int((grp == 'other').sum())
a1.text(obs.shape[1] * 0.42, n_surv + n_oth / 2, f'{n_oth} other prisms (grey): neither lost at the onset nor reporting\nbefore 1 Feb and after 15 Mar', fontsize=7.5, ha='left', va='center', color='#4d4d4d')
# June data gap: June days on which fewer than 75% of the median number of prisms reported
rep = (obs > 0).sum(axis=0); gap = [i for i, c in enumerate(obs.columns) if c.month == 6 and rep.iloc[i] < 0.75 * rep.median()]
if gap:
    for a in (a0, a1): a.axvspan(min(gap), max(gap) + 1, color='#bdbdbd', alpha=0.35, lw=0)
    a0.text((min(gap) + max(gap) + 1) / 2, a0.get_ylim()[1] * 0.3, 'June gap', fontsize=7, ha='center', va='center')
xt = [i for i, c in enumerate(obs.columns) if c.day == 1]; a1.set_xticks(xt); a1.set_xticklabels([obs.columns[i].strftime('%b') for i in xt])
fi = list(obs.columns).index(ONSET)
for a in (a0, a1): a.axvline(fi, color='#191919', lw=1)
a0.text(fi + 1, a0.get_ylim()[1] * 0.9, 'onset 23 Feb', fontsize=7.5, va='top')
a1.axhline(obs.shape[0] - len(lost), color='#d62728', lw=0.6, ls=':'); a1.text(obs.shape[1] - 2, obs.shape[0] - len(lost) / 2, f'{len(lost)} prisms lost\n22-23 Feb (red)', fontsize=7.5, ha='right', va='center', color='#d62728')
a1.set_ylabel('Prism (surviving, other, lost; each by Northing)'); a1.grid(False)
LV = pd.read_csv(W + '/rev_lost_vs_surviving.csv').set_index('variable').loc['v7d_at_21Feb']
a1.text(obs.shape[1] * 0.42, obs.shape[0] - len(lost) / 2, f"7-day velocity on 21 Feb, median:\nlost {LV.lost_median:.1f} mm/day (n = {int(LV.lost_n)}), surviving {LV.surv_median:.1f} mm/day (n = {int(LV.surv_n)});\nMann-Whitney p = {LV.mannwhitney_p:.4f}",
        fontsize=6.5, ha='left', va='center', color='#191919', bbox=dict(facecolor='white', edgecolor='#d62728', lw=0.6, alpha=0.9))
a0.set_title('Daily data availability; the 25 prisms lost at the onset (red) were moving faster beforehand')
fig.tight_layout(); fig.savefig(O + '/fig3_availability.png'); plt.close(fig)
# ---------- Fig 5: MAE ratio against 1-day CV (a-c) and against 3-day CV (d-f) with two-way block-bootstrap CIs, all horizons; weekly ratio at 24 h (g)
S = pd.read_csv(W + '/stats_comparisons_ci.csv'); S3 = pd.read_csv(W + '/rev2_strong_baselines.csv')
fig = plt.figure(figsize=(7.4, 9.6)); gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.1, 1])
def panel(ax, T, ref, models, letter, h, first):
    for i, m in enumerate(models):
        for dsg, mk, off in [('temporal', 'o', -0.06), ('heldout_cluster', 's', 0.06)]:
            s = T[(T.horizon == h) & (T.design == dsg) & (T.model == m) & (T.reference == ref)].set_index('period')
            if s.empty: continue
            s = s.reindex([p for p, _ in PER]); x = np.arange(3) + (i - (len(models) - 1) / 2) * 0.18 + off
            ax.errorbar(x, s.ratio, yerr=[s.ratio - s.ratio_lo, s.ratio_hi - s.ratio], fmt=mk, ms=4 if mk == 'o' else 3.5, color=C[m], mfc=C[m] if dsg == 'temporal' else 'white',
                        elinewidth=1, capsize=0, label=(LAB[m] if dsg == 'temporal' else None) if first else None)
    ax.axhline(1, color='#191919', lw=0.9); ax.set_yscale('log'); ax.set_ylim(0.45, 3.2); ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3]); ax.set_yticklabels(['0.5', '0.7', '1', '1.5', '2', '3'])
    ax.minorticks_off(); ax.set_xticks(range(3)); ax.set_xticklabels(['Pre-\nonset', 'Onset,\naccel.', 'Peak,\ndecel.'], fontsize=7.5); ax.set_title(f'({letter}) {h.replace("h", " h")}', fontsize=8.5)
for j, h in enumerate(['6h', '24h', '72h']):
    a = fig.add_subplot(gs[0, j]); panel(a, S, 'const_velocity', ['cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual'], 'abc'[j], h, j == 0)
    if j == 0: a.set_ylabel('MAE / MAE of 1-day CV\n(log scale; below 1 = better)')
    b = fig.add_subplot(gs[1, j]); panel(b, S3, 'cv_3d', ['kalman_llt', 'hgb_residual', 'lstm_residual'], 'def'[j], h, False)
    if j == 0: b.set_ylabel('MAE / MAE of 3-day CV\n(log scale; below 1 = better)')
hh, ll = fig.axes[0].get_legend_handles_labels()
fig.legend(hh, ll, frameon=False, fontsize=7, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.3)
fig.text(0.5, 0.975, 'filled markers: chronological design; open markers: held-out clusters; bars: 95% two-way block-bootstrap intervals', fontsize=6.8, ha='center', va='top', color='#444444')
fig.text(0.01, 0.955, 'Against the pre-specified 1-day CV reference', fontsize=8.5, weight='bold', va='top')
fig.text(0.01, 0.64, 'Against the smoothed 3-day CV reference: the pre-onset gain of the learned models disappears', fontsize=8.5, weight='bold', va='top')
ax = fig.add_subplot(gs[2, :])
WK = pd.read_csv(W + '/figdata_weekly_ratio.csv', parse_dates=['week'])
for m in ['cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual']:
    r = WK[WK.model == m]
    ax.fill_between(r.week, r.ratio_lo, r.ratio_hi, color=C[m], alpha=0.12, lw=0); ax.plot(r.week, r.ratio, color=C[m], lw=1.4, label=LAB[m])
ax.axhline(1, color='#191919', lw=0.9); ax.axvline(ONSET, color='#191919', lw=0.8, ls='--'); ax.axvline(pd.Timestamp('2014-04-01'), color='#666666', lw=0.8, ls=':')
ax.set_yscale('log'); ax.set_yticks([0.3, 0.5, 0.7, 1, 1.5, 2, 3]); ax.set_yticklabels(['0.3', '0.5', '0.7', '1', '1.5', '2', '3']); ax.minorticks_off()
ax.set_ylabel('Weekly MAE ratio to\n1-day CV (24 h)'); ax.set_title('(g) 24 h skill over time, chronological design (shading: 95% two-way block-bootstrap interval)')
ax.set_ylim(0.3, 6); lg = ax.legend(frameon=True, fontsize=7, ncol=4, loc='upper center'); lg.get_frame().set_facecolor('white'); lg.get_frame().set_edgecolor('none'); lg.get_frame().set_alpha(0.95)
ax.text(ONSET, 0.33, ' onset 23 Feb', fontsize=6.3, va='bottom', ha='left'); ax.text(pd.Timestamp('2014-04-01'), 0.33, ' 1 Apr', fontsize=6.3, va='bottom', ha='left', color='#666666')
import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
fig.tight_layout(rect=(0, 0, 1, 0.945)); fig.subplots_adjust(hspace=0.6)
fig.savefig(O + '/fig5_skill_vs_kinematic_baselines.png'); plt.close(fig)
# ---------- Fig 6: coverage and interval width by regime and calibration method
CVall = pd.read_csv(W + '/coverage_revision.csv'); CV_ = CVall[CVall.speed == 'all']
meth = [('split', 'Split conformal (CQR)', '#257de0'), ('rolling', 'Rolling 7-day calibration', '#00b894'), ('velocity', 'Speed-conditioned calibration', '#f47230'), ('aci', 'Adaptive conformal', '#6a4ce2')]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.4))
for j, h in enumerate(['6h', '24h', '72h']):
    for i, (m, lab, col) in enumerate(meth):
        s = CV_[(CV_.horizon == h) & (CV_.method == m)].set_index('period').reindex([p for p, _ in PER])
        axs[0, j].plot(np.arange(3) + (i - 1.5) * 0.12, s.coverage, 'o', color=col, ms=5, label=lab if j == 0 else None)
        axs[1, j].plot(np.arange(3) + (i - 1.5) * 0.12, s.width_median, 'o', color=col, ms=5)
    axs[0, j].axhline(0.9, color='#191919', lw=0.9, ls='--'); axs[0, j].set_ylim(0.5, 1.0); axs[0, j].set_title(f'({"abc"[j]}) {h.replace("h", " h")}: coverage')
    axs[1, j].set_yscale('log'); axs[1, j].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')); axs[1, j].yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0))); axs[1, j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[1, j].set_title(f'({"def"[j]}) {h.replace("h", " h")}: median width (mm)')
    nn = CV_[(CV_.horizon == h) & (CV_.method == 'split')].set_index('period').n.reindex([p for p, _ in PER]).astype(int)
    axs[0, j].set_xticks(range(3)); axs[0, j].set_xticklabels([]); axs[0, j].set_xlim(-0.5, 2.5); axs[1, j].set_xlim(-0.5, 2.5)
    axs[1, j].set_xticks(range(3)); axs[1, j].set_xticklabels([f'Pre-\nonset\nn={nn.iloc[0]:,}', f'Onset,\naccel.\nn={nn.iloc[1]:,}', f'Peak,\ndecel.\nn={nn.iloc[2]:,}'], fontsize=6.8)
    f = CVall[(CVall.horizon == h) & (CVall.period == 'pre_failure') & (CVall.speed == '>=10')]
    if len(f):
        axs[0, j].text(0.02, 0.03, f"fast pre-onset prisms (>=10 mm/day,\nn={int(f.n.iloc[0])}): coverage {f.coverage.min():.2f}-{f.coverage.max():.2f}", transform=axs[0, j].transAxes, fontsize=6, color='#d62728', va='bottom')
axs[0, 0].set_ylabel('Share of outcomes inside\nthe 90% interval'); axs[1, 0].set_ylabel('Median interval width\n(mm, log scale)')
axs[0, 0].legend(frameon=False, fontsize=6.3, loc='lower left', bbox_to_anchor=(0, 0.16))
fig.tight_layout(); fig.savefig(O + '/fig6_interval_coverage.png'); plt.close(fig)
# ---------- Fig 7: distribution shift
SH = pd.read_csv(W + '/figdata_speed_hist.csv')
fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.0))
for lab, col in [('Training data, 8 Jan-22 Feb', '#8c8c8c'), ('Test, 23 Feb-31 Mar', '#257de0'), ('Test, April (peak)', '#d62728')]:
    h_ = SH[SH['sample'] == lab]; axs[0].stairs(h_.density.values, np.r_[h_.bin_lo.values, h_.bin_hi.values[-1]], lw=1.4, color=col, label=lab)
axs[0].set_xticks(np.log10(np.array([0, 1, 10, 100, 1000]) + 1)); axs[0].set_xticklabels(['0', '1', '10', '100', '1000'], fontsize=6.5); axs[0].set_xlabel('Speed at forecast time (mm/day)'); axs[0].set_ylabel('Density')
axs[0].legend(frameon=False, fontsize=6.5); axs[0].set_title('(a) Speed: training vs test', fontsize=8.5)
z = pd.read_csv(W + '/figdata_corrections_by_speed.csv', index_col=0)
xx = np.arange(len(z))
axs[1].bar(xx - 0.25, z.actual, 0.25, color='#191919', label='Actual (outcome - CV)'); axs[1].bar(xx, z.hgb, 0.25, color=C['hgb_residual'], label='Boosted trees correction'); axs[1].bar(xx + 0.25, z.lstm, 0.25, color=C['lstm_residual'], label='LSTM correction')
axs[1].axhline(0, color='#191919', lw=0.7); axs[1].set_xticks(xx); axs[1].set_xticklabels(z.index, fontsize=6.5, rotation=30); axs[1].set_xlabel('Speed at forecast time (mm/day)')
axs[1].set_ylabel('Mean correction to CV (mm)'); axs[1].annotate('Outcomes stay close to CV,\nbut learned corrections are\nlarge and negative: they\nshrink fast movement toward\nthe slow training prisms', xy=(len(z) - 1, z.hgb.iloc[-1] * 0.6), xytext=(-0.3, z.hgb.min() * 0.75), fontsize=5.8, color='#333333', arrowprops=dict(arrowstyle='->', color='#666666', lw=0.7)); axs[1].legend(frameon=False, fontsize=6.3); axs[1].set_title('(b) 24 h corrections, onset/accel.', fontsize=8.5); axs[1].set_axisbelow(True); axs[1].grid(axis='x', visible=False)
r = pd.read_csv(W + '/figdata_ratio_by_speed.csv', index_col=0).drop(columns='n')
for m in r.columns: axs[2].plot(np.arange(len(r)), r[m], 'o-', color=C[m], ms=3.5, lw=1.2, label=LAB[m])
axs[2].axhline(1, color='#191919', lw=0.9); axs[2].set_yscale('log'); axs[2].set_yticks([0.5, 0.7, 1, 1.5, 2]); axs[2].set_yticklabels(['0.5', '0.7', '1', '1.5', '2']); axs[2].minorticks_off()
axs[2].set_xticks(np.arange(len(r))); axs[2].set_xticklabels(r.index, fontsize=6.5, rotation=30); axs[2].set_xlabel('Speed at forecast time (mm/day)'); axs[2].set_ylabel('MAE / MAE of CV (24 h)')
axs[2].legend(frameon=False, fontsize=6.3); axs[2].set_title('(c) 24 h skill by speed, all regimes', fontsize=8.5)
fig.tight_layout(); fig.savefig(O + '/fig7_distribution_shift.png'); plt.close(fig)
print('figures written')
