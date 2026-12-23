"""Facts about the archived data quoted in the paper (Tables 2 and 3, Sections 2.3 and 2.4, S0, S1), computed from the raw
files so that none is typed by hand. Writes data_inventory.csv with columns key, value, definition.
Usage: python -I data_inventory.py <data dir> <out dir>"""
import sys, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
rows = []
def put(k, v, d): rows.append(dict(key=k, value=v, definition=d))

# south-west wall prism export
R = D + '/radar-deformation-data/'
sw = pd.read_csv(R + 'South_West_Corner_06082014.csv', skiprows=3)
sw['t'] = pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S')
put('sw_rows', len(sw), 'rows in South_West_Corner_06082014.csv')
dup = sw[sw.duplicated(['Prism', 't'])]
put('sw_duplicate_rows', len(dup), 'rows duplicating an earlier (prism, time)')
put('sw_duplicate_prism', dup.Prism.iloc[0] if len(dup) else '', 'prism of the duplicate row')
put('sw_duplicate_time', str(dup.t.iloc[0]) if len(dup) else '', 'time of the duplicate row')
sw = sw.drop_duplicates(['Prism', 't']).sort_values(['Prism', 't'])
put('sw_unique_readings', len(sw), 'unique (prism, time) readings')
put('sw_prisms', sw.Prism.nunique(), 'prisms')
put('sw_first_date', str(sw.t.min().date()), 'first reading'); put('sw_last_date', str(sw.t.max().date()), 'last reading')
dt = sw.groupby('Prism').t.diff().dt.total_seconds() / 3600
put('sw_median_interval_h_all', float(dt.median()), 'median of all reading-to-reading intervals within prisms (h)')
put('sw_median_interval_h_per_prism', float(dt.groupby(sw.Prism).median().median()), 'median over prisms of each prism\'s median reading interval (h)')
dat = pd.read_csv(R + 'slopeMovement.dat'); dat.columns = [c.lstrip('%') for c in dat.columns]
raw = pd.read_csv(R + 'South_West_Corner_06082014.csv', skiprows=3)
cols = ['Easting', 'Northing', 'Height', 'Adjusted Distance Diff']
put('dat_identical_to_sw', bool(len(dat) == len(raw) and all(np.allclose(dat[c].values, raw[c].values, equal_nan=True) for c in cols)), 'slopeMovement.dat equals the main export (coordinates and slope-distance change)')
# robust noise of stable prisms (method of audit/inspect3.py)
rng_ = sw.groupby('Prism')['Adjusted Distance Diff'].agg(lambda x: x.quantile(.95) - x.quantile(.05)); cnt = sw.groupby('Prism').size()
stable = rng_[cnt > 300].nsmallest(10).index
h = sw[sw.Prism.isin(stable)].copy()
h['res'] = h['Adjusted Distance Diff'] - h.groupby('Prism')['Adjusted Distance Diff'].transform(lambda x: x.rolling(15, center=True, min_periods=5).median())
sig = 1.4826 * h.res.abs().median()
put('noise_sigma_mm', float(sig), 'robust SD (1.4826 x MAD) of residuals from a 15-reading running median, 10 most stable prisms with > 300 readings')
put('increment_noise_sd_mm', float(sig * np.sqrt(2)), 'noise SD of the difference of two readings (sigma x sqrt 2)')
# west wall (context only)
ww = pd.read_csv(R + 'West Wall Prism Movements - 3 months to 20-Feb-14.csv')
ww['t'] = pd.to_datetime(ww.Date + ' ' + ww.Time, format='%d-%b-%y %H:%M:%S')
put('ww_readings', len(ww), 'rows in the west-wall export'); put('ww_prisms', ww.Prism.nunique(), 'west-wall prisms')
put('ww_first_date', str(ww.t.min().date()), 'first west-wall reading'); put('ww_last_date', str(ww.t.max().date()), 'last west-wall reading')
wdt = ww.sort_values(['Prism', 't']).groupby('Prism').t.diff().dt.total_seconds() / 3600
put('ww_median_interval_h', float(wdt.median()), 'median west-wall reading interval over all intervals (h)')
# rainfall
rn = pd.concat([pd.read_csv(D + f'/weather-data/IDCJAC0009_029167_{y}_Data.csv') for y in (2013, 2014)])
c = 'Rainfall amount (millimetres)'
put('rain_days', len(rn), 'daily rows 2013-2014'); put('rain_missing_days', int(rn[c].isna().sum()), 'days with no rainfall value')
put('rain_share_not_quality_controlled', float((rn.loc[rn[c].notna(), 'Quality'] == 'N').mean()), "share of values with BoM quality flag 'N'")
put('rain_accumulation_periods', ','.join(str(int(x)) for x in sorted(rn['Period over which rainfall was measured (days)'].dropna().unique())), 'accumulation periods present (days)')
# microseismic catalogue
ev = pd.read_csv(D + '/seismic-event-data/events-and-blasts.csv')
ev['t'] = pd.to_datetime(ev.EventTimeEpochSeconds, unit='s', utc=True).dt.tz_convert('Australia/Brisbane').dt.tz_localize(None)
put('events_n', len(ev), 'located events, including blasts'); put('events_first_date', str(ev.t.min().date()), 'first event (AEST)'); put('events_last_date', str(ev.t.max().date()), 'last event (AEST)')
b = ev[(ev.t >= '2014-02-11 10:30') & (ev.t <= '2014-02-11 11:00')].sort_values('Local Magnitude', ascending=False)
put('blast_event_time', str(b.t.iloc[0]) if len(b) else '', 'largest event 10:30-11:00 AEST on 11 Feb 2014 (documented blast)')
put('blast_event_ML', float(b['Local Magnitude'].iloc[0]) if len(b) else np.nan, 'its local magnitude')
# dv/v
v = pd.read_csv(D + '/velocity-change-measurements/mean-velocity-changes.txt', sep='\t'); v['t'] = pd.to_datetime(v.Date)
put('dvv_n', len(v), 'dv/v values'); put('dvv_first_date', str(v.t.min().date()), 'first dv/v epoch'); put('dvv_last_date', str(v.t.max().date()), 'last dv/v epoch')
put('dvv_median_spacing_days', float(v.t.diff().dt.total_seconds().median() / 86400), 'median spacing of dv/v epochs (days)')
put('dvv_first_value', float(v.iloc[0, 1]), 'first dv/v value (%)')
I = pd.DataFrame(rows); I.to_csv(OUT + '/data_inventory.csv', index=False); print(I.to_string())
