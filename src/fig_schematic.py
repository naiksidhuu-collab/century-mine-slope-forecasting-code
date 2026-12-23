"""Supplementary Fig. S1 and Figure 4: validation schematics. Test windows are read from results/window_sensitivity_windows.csv
(main scheme). Usage: python -I fig_schematic.py <results dir> <figure dir>"""
import sys, os, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R, O = sys.argv[1], sys.argv[2]
WN = pd.read_csv(R + '/window_sensitivity_windows.csv'); WN = WN[WN.design.str.startswith('main')]
WINDOWS = list(zip(WN.window_start, WN.window_end))
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False})
fig, ax = plt.subplots(figsize=(7.4, 3.9)); h = pd.Timedelta('24h'); s0 = pd.Timestamp('2014-01-08')
for i, (a, b) in enumerate(WINDOWS):
    a, b = pd.Timestamp(a), pd.Timestamp(b); y = len(WINDOWS) - i
    cut = a - h
    fitend = s0 + (cut - s0) * 0.75
    ax.barh(y, (fitend - s0).days + (fitend - s0).seconds / 86400, left=s0, height=0.6, color='#9ecae1', label='Training: model fit (quantile models: first 75%)' if i == 0 else None)
    ax.barh(y, (cut - fitend).days + (cut - fitend).seconds / 86400, left=fitend, height=0.6, color='#4292c6', label='Training: conformal calibration (last 25%)' if i == 0 else None)
    ax.barh(y, 1, left=cut, height=0.6, color='#d9d9d9', hatch='////', edgecolor='#999999', lw=0, label='Embargo (= horizon; 24 h shown)' if i == 0 else None)
    ax.barh(y, (b - a).days, left=a, height=0.6, color='#f47230', label='Test window' if i == 0 else None)
    ax.text(b + pd.Timedelta('1D'), y, f'{a:%d %b}–{b:%d %b}', va='center', fontsize=7)
ax.axvline(pd.Timestamp('2014-02-23'), color='#191919', lw=0.8, ls='--'); ax.axvline(pd.Timestamp('2014-04-01'), color='#191919', lw=0.8, ls=':')
ax.set_ylim(0.4, len(WINDOWS) + 1.1); ax.text(pd.Timestamp('2014-02-23'), len(WINDOWS) + 0.75, ' onset 23 Feb', fontsize=7); ax.text(pd.Timestamp('2014-04-01'), len(WINDOWS) + 0.75, ' peak and deceleration from 1 Apr', fontsize=7)
ax.set_yticks([]); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')); ax.set_xlim(s0 - pd.Timedelta('3D'), pd.Timestamp('2014-09-05'))
ax.legend(frameon=False, fontsize=7, loc='lower left', bbox_to_anchor=(0, -0.42), ncol=2)
ax.set_title('Walk-forward design: expanding training, horizon-length embargo, conformal calibration inside training.\nHeld-out design: in each window, each of five spatial clusters is the test set once and its prisms are removed from training.', fontsize=8, loc='left')
fig.tight_layout(); fig.savefig(O + '/figS1_validation_schematic.png', dpi=300)

# ---------- Main-text Figure 4: simplified validation design and information available at a forecast origin
import numpy as np
from matplotlib.patches import FancyBboxPatch
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={'width_ratios': [1.55, 1]})
for ax_ in (a, b): ax_.set_xlim(0, 10); ax_.set_ylim(0, 8.6); ax_.axis('off')
def box(ax_, x, y, w, h, col, txt, tc='#191919', hatch=None):
    ax_.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.15', fc=col, ec='#666666' if hatch else 'none', lw=0.6, hatch=hatch))
    ax_.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=7, color=tc)
a.set_title('(a) One walk-forward step (repeated for 7 test windows)', fontsize=8.5, loc='left')
box(a, 0.0, 6.0, 3.3, 1.5, '#9ecae1', 'Training: model fit\n(past only)')
box(a, 3.35, 6.0, 1.9, 1.5, '#4292c6', 'Conformal\ncalibration', tc='white')
box(a, 5.3, 6.0, 1.3, 1.5, '#f2f2f2', '', hatch='////'); a.text(5.95, 6.75, 'Embargo\n= h', ha='center', va='center', fontsize=6.8, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
box(a, 6.65, 6.0, 3.35, 1.5, '#f47230', '      Test window\n      (not used in fitting)', tc='white')
a.annotate('', xy=(10, 5.5), xytext=(0, 5.5), arrowprops=dict(arrowstyle='->', color='#666666', lw=0.8)); a.text(10, 5.0, 'time', ha='right', fontsize=7, color='#666666')
a.plot([6.95, 6.95], [4.0, 7.7], color='#191919', lw=1); a.text(6.95, 7.9, 'origin t', ha='center', fontsize=7)
a.plot([8.3, 8.3], [4.0, 6.0], color='#191919', lw=0.8, ls=':'); a.text(8.3, 3.55, 't + h', ha='center', fontsize=7)
a.text(0.0, 3.2, 'Used at origin t:', fontsize=7.2, weight='bold')
a.text(0.0, 2.3, '- the prism\'s own readings up to t (gaps carried forward ≤ 24 h, features only)\n- neighbours\' readings up to t (mean 1-day velocity of 5 nearest prisms)\n- rainfall, microseismic and dv/v data up to t', fontsize=6.6, va='top')
a.text(0.0, 0.2, 'Never used: any reading after t; targets inside the embargo; test-window data for fitting.', fontsize=6.6, color='#d62728')
b.set_title('(b) Held-out spatial clusters', fontsize=8.5, loc='left')
rng = np.random.default_rng(3); cols = ['#9ecae1'] * 4 + ['#f47230']; cents = [(2, 6.6), (5, 7.0), (8, 6.2), (3, 3.9), (7, 3.7)]
for k, (cx, cy) in enumerate(cents):
    pts = rng.normal([cx, cy], 0.55, (14, 2)); b.scatter(pts[:, 0], pts[:, 1], s=10, color=cols[k], edgecolors='#555555', linewidths=0.3)
b.text(7, 2.3, 'held-out cluster', ha='center', fontsize=7, color='#f47230')
b.text(0.2, 1.4, 'Models are fitted without the held-out prisms (k = 5 clusters, each held out once).\nTheir contemporaneous neighbour feature is still available, so this tests transfer\nto unseen points on the same wall, not to a new slope or mine.', fontsize=6.1, va='top')
fig.tight_layout(); fig.savefig(O + '/fig4_validation_design.png', dpi=300); print('fig4 written')
