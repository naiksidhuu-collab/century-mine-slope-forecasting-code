"""Revised Figure 1: drivers, example prisms (stable, accelerating, lost) and wall-wide velocity through the regimes.
Reads only results CSVs written by figure_data.py. Usage: python -I fig1_revision.py <results dir> <figure dir>"""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 300})
STEP = pd.Timestamp('2014-05-21 09:00')
ONSET, BLAST, PEAK = pd.Timestamp('2014-02-23'), pd.Timestamp('2014-02-11 10:40'), pd.Timestamp('2014-04-01')
T0, T1 = pd.Timestamp('2013-12-25'), pd.Timestamp('2014-08-08')
rn = pd.read_csv(W + '/figdata_rain.csv', parse_dates=['t'])
ev = pd.read_csv(W + '/figdata_events.csv', parse_dates=['t']); ev = ev[ev.t >= T0]
EXP = pd.read_csv(W + '/figdata_example_prisms.csv', parse_dates=['g'])
VQ = pd.read_csv(W + '/figdata_velocity_quantiles.csv', index_col=0, parse_dates=True)
EX = [('31-1440', 'Stable (31-1440)', '#8c8c8c'), ('31-1867', 'Moderate (31-1867)', '#f2a600'), ('31-1530', 'Accelerating (31-1530)', '#257de0'), ('31-1628', 'Lost 22 Feb (31-1628)', '#d62728')]
fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True, gridspec_kw={'height_ratios': [0.8, 0.8, 1.6, 1.4]})
ax[0].bar(rn.t, rn.rain_mm, width=0.8, color='#257de0'); ax[0].set_ylabel('Daily rain\n(mm)')
ax[0].set_title('(a) Rainfall, Century Mine station (BoM 029167)')
ax[1].plot(ev.t, ev.cumulative - ev.cumulative.iloc[0] + 1, color='#191919', lw=1.3); ax[1].set_ylabel('Cumulative\nevents')
ax[1].axvline(ev.t.max(), color='#999999', lw=0.8, ls=':'); ax[1].text(ev.t.max(), 50, ' catalogue ends', fontsize=7, color='#666666', va='bottom')
ax[1].set_title('(b) Microseismic events (including blasts)')
for p, lab, col in EX:
    s = EXP[EXP.Prism == p]; ax[2].plot(s.g, s.abs_disp_mm.clip(lower=0.1), color=col, lw=1.2, label=lab)
ax[2].set_yscale('log'); ax[2].set_ylim(0.5, 2e5); ax[2].set_yticks([1, 10, 100, 1000, 10000]); ax[2].set_yticklabels(['1', '10', '100', '1,000', '10,000'])
ax[2].set_ylabel('|LOS displacement|\nsince first reading (mm)'); ax[2].legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=7, loc='upper left', ncol=2)
ax[2].set_title('(c) Example prisms: stable, moderate, accelerating and lost at the onset')
v, v90 = VQ.v1d_abs_median, VQ.v1d_abs_p90
ax[3].plot(v.index, v.clip(lower=0.05), color='#191919', lw=1.2, label='Median prism'); ax[3].plot(v90.index, v90.clip(lower=0.05), color='#257de0', lw=1.2, label='90th percentile prism')
ax[3].axhline(1, color='#999999', lw=0.8, ls='--'); ax[3].text(PEAK + pd.Timedelta('4D'), 1.15, 'noise floor ~1 mm/day', fontsize=6.5, color='#666666', ha='left', va='bottom')
ax[3].set_yscale('log'); ax[3].set_yticks([0.1, 1, 10, 100]); ax[3].set_yticklabels(['0.1', '1', '10', '100']); ax[3].set_ylabel('|1-day velocity|\n(mm/day)')
ax[3].legend(frameon=False, fontsize=7, loc='upper right'); ax[3].set_title('(d) Velocity across all reporting prisms (daily running median)')
for a in ax:
    a.axvline(BLAST, color='#666666', ls='--', lw=0.9); a.axvline(ONSET, color='#191919', lw=0.9); a.axvline(PEAK, color='#191919', lw=0.6, ls=':')
for x0, x1, lab in [(pd.Timestamp('2014-01-08'), ONSET, 'Pre-onset'), (ONSET, PEAK, 'Onset and\nacceleration'), (PEAK, pd.Timestamp('2014-08-06'), 'Peak and deceleration')]:
    ax[3].axvspan(x0, x1, color={'Pre-onset': '#f2f2f2'}.get(lab, '#e3eefb'), zorder=0, lw=0)
    ax[3].text((x0 + (x1 - x0) / 2) if lab != 'Peak and deceleration' else (PEAK + (STEP - PEAK) / 2), 0.12, lab, ha='center', va='bottom', fontsize=7, color='#444444')
for a in ax[2:]: a.axvline(STEP, color='#d62728', lw=1.3, ls='-')
_ts = pd.read_csv(os.path.join(W, 'text_support.csv')).set_index('key')['value'].apply(lambda v: float(v) if str(v).replace('.', '', 1).isdigit() else v)
ax[2].text(STEP + pd.Timedelta('2D'), 0.75, f"21 May 09:00: instrument artefact\n(simultaneous {_ts['step_min_mm']:.0f}-{_ts['step_max_mm']:.0f} mm step\non {_ts['step_prisms_stepped']:.0f} of the {_ts['step_prisms_in_cycle']:.0f} prisms read;\nnot slope movement)", fontsize=6.5, color='#d62728', va='bottom',
           bbox=dict(facecolor='white', edgecolor='#d62728', lw=0.6, alpha=0.95))
bb = dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1)
ax[0].text(BLAST, ax[0].get_ylim()[1] * 0.95, 'blast 11 Feb ', fontsize=7.5, color='#444444', va='top', ha='right', bbox=bb); ax[0].text(ONSET, ax[0].get_ylim()[1] * 0.95, ' onset 23 Feb', fontsize=7.5, va='top', bbox=bb)
ax[0].text(PEAK, ax[0].get_ylim()[1] * 0.95, ' 1 Apr boundary', fontsize=7.5, va='top', color='#444444', bbox=bb)
ax[3].set_xlim(T0, T1); ax[3].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
fig.tight_layout(); fig.savefig(O + '/fig1_timeline.png'); print('fig1 written')
