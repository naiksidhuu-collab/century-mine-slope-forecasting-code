"""Numbers quoted in the manuscript text that no other script wrote to a CSV. Each is computed here from the raw data,
the panel or the forecasts, with its definition, so that text_numbers.json can point to a file instead of a typed value.
Writes text_support.csv (key, value, definition).
Usage: python -I text_support.py <data dir> <work dir with panel.pkl and forecasts_all.pkl> <out dir, which must hold rev_lost_vs_surviving_prisms.csv>"""
import sys, os, numpy as np, pandas as pd
D, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
def put(k, v, d): rows.append(dict(key=k, value=v, definition=d))

# ---- raw south-west wall export (same reading and de-duplication as prepare.py)
sw = pd.read_csv(D + '/radar-deformation-data/South_West_Corner_06082014.csv', skiprows=3)
sw['t'] = pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S')
sw = sw.drop_duplicates(['Prism', 't']).sort_values(['Prism', 't'])
sw['disp'] = -sw['Adjusted Distance Diff']        # positive = towards the instrument, as in prepare.py
g = sw.groupby('Prism')
sw['d_disp'] = g.disp.diff()
sw['d3_mm'] = np.sqrt(g.Easting.diff() ** 2 + g.Northing.diff() ** 2 + g.Height.diff() ** 2) * 1000

# 21 May 2014 instrument step: the first reading of each prism in the 08:00-10:00 measurement cycle against its previous reading
STEP_LO, STEP_HI, STEP_MIN = '2014-05-21 08:00', '2014-05-21 10:00', 10.0
c = sw[(sw.t >= STEP_LO) & (sw.t < STEP_HI)].groupby('Prism').first()
s = c.d_disp[c.d_disp.abs() > STEP_MIN]
put('step_prisms_reporting_21May', int(sw[(sw.t >= '2014-05-21') & (sw.t < '2014-05-22')].Prism.nunique()), 'prisms with at least one reading on 21 May 2014')
put('step_prisms_in_cycle', len(c), f'prisms read between {STEP_LO[11:]} and {STEP_HI[11:]} on 21 May 2014')
put('step_prisms_stepped', len(s), f'of those, prisms whose change from the previous reading exceeded {STEP_MIN:g} mm')
put('step_prisms_towards_instrument', int((s > 0).sum()), 'of the stepped prisms, those that moved towards the instrument')
put('step_min_mm', float(s.abs().min()), 'smallest step among stepped prisms (mm)'); put('step_max_mm', float(s.abs().max()), 'largest step (mm)')
put('step_median_mm', float(s.abs().median()), 'median step among stepped prisms (mm)')
w = sw[(sw.t >= '2014-05-21') & (sw.t < '2014-05-24')]
put('coord_shift_max_m_21_23May', float(w.d3_mm.max() / 1000), 'largest change in coordinates between consecutive readings, 21-23 May 2014 (m)')
pm = sw.d3_mm.groupby(sw.Prism).median()
put('d3_change_per_prism_median_q25_mm', float(pm.quantile(.25)), "25th percentile over prisms of each prism's median 3D coordinate change between readings (mm)")
put('d3_change_per_prism_median_median_mm', float(pm.median()), 'median of the same (mm)')
put('d3_change_per_prism_median_q75_mm', float(pm.quantile(.75)), '75th percentile of the same (mm)')
put('los_change_per_prism_median_median_mm', float(sw.d_disp.abs().groupby(sw.Prism).median().median()), "median over prisms of each prism's median absolute LOS change between readings (mm)")

# prisms lost at the onset (group 'lost' in rev_lost_vs_surviving_prisms.csv), counted by the date of their last reading
LP = pd.read_csv(os.path.join(OUT, 'rev_lost_vs_surviving_prisms.csv'))
last = g.t.max()[LP[LP.group == 'lost'].Prism].dt.date.astype(str).value_counts()
for d_, n in sorted(last.items()): put(f'lost_prisms_last_reading_{d_}', int(n), f'lost prisms whose last reading was on {d_}')

# ---- panel
P = pd.read_pickle(W + '/panel.pkl')
put('max_abs_disp_m', float(P.disp.abs().max() / 1000), 'largest absolute LOS displacement of any prism in the panel (m)')
for h in ['6h', '24h', '72h']:
    for per, n in P[P['y_' + h].notna()].groupby('period').size().items():
        put(f'valid_targets_incl_january_{h}_{per}', int(n), f'panel rows with a valid {h} target from 1 Jan 2014, by regime')

# ---- forecasts: per-window MAE in the window starting 10 March (24 h, chronological)
F = pd.read_pickle(W + '/forecasts_all.pkl')
x = F[(F.horizon == '24h') & (F.design == 'temporal') & (F.window.astype(str).str[:10] == '2014-03-10') & F.y.notna()]
for m in ['kalman_llt', 'const_velocity', 'cv_3d']:
    put(f'window_10Mar_24h_MAE_{m}', float((x[m] - x.y).abs().mean()), f'24 h MAE of {m}, chronological design, test window starting 10 Mar 2014 (mm)')
put('window_10Mar_24h_n', len(x), 'forecasts in that window')

# peak-velocity statement of Section 4.1 (review 3, decision 3): the plotted 90th-percentile series of Figure 1d
q = pd.read_csv(os.path.join(OUT, 'figdata_velocity_quantiles.csv'), parse_dates=['g'])
pk = q[(q.g >= '2014-03-15') & (q.g < '2014-04-16')]
put('v90_peak_window_median', float(pk.v1d_abs_p90.median()), 'median of the plotted 90th-percentile absolute 1-day velocity (Figure 1d), 15 Mar to 15 Apr 2014 (mm/day)')
put('v90_peak_max', float(q.v1d_abs_p90.max()), 'maximum of the plotted 90th-percentile absolute 1-day velocity (Figure 1d), whole record (mm/day)')
put('v90_peak_max_time', str(q.loc[q.v1d_abs_p90.idxmax(), 'g']), 'bin end time of that maximum')

dv = pd.read_csv(os.path.join(D, 'velocity-change-measurements', 'mean-velocity-changes.txt'), sep='\t')
put('dvv_last_date', str(pd.to_datetime(dv.iloc[:, 0]).max().date()), 'last epoch of the dv/v series in the archive')

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'text_support.csv'), index=False)
print(pd.DataFrame(rows)[['key', 'value']].to_string())
