"""Phase 3 step 1: build a regular 6-hour panel of prism displacement with causal features.
Usage: python -I prepare.py <extracted Data.zip dir> <output dir>
All features at grid time t use only information available at t. No field values are imputed;
gaps stay NaN and a mask records them."""
import sys, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
STEP = pd.Timedelta('6h'); STEPS_PER_DAY = 4
R = D + '/radar-deformation-data/'

# ---- prisms: union of the two prism files (identical coordinates at shared times, verified in Phase 2)
sw = pd.read_csv(R + 'South_West_Corner_06082014.csv', skiprows=3)
sw['t'] = pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S')
sw = sw.rename(columns={'Height': 'H', 'Easting': 'E', 'Northing': 'N'})[['Prism', 't', 'E', 'N', 'H', 'Adjusted Distance Diff']]
ww = pd.read_csv(R + 'West Wall Prism Movements - 3 months to 20-Feb-14.csv')
ww['t'] = pd.to_datetime(ww.Date + ' ' + ww.Time, format='%d-%b-%y %H:%M:%S')
ww = ww.rename(columns={'Easting': 'E', 'Northing': 'N', 'RL': 'H'})[['Prism', 't', 'E', 'N', 'H']]
# Primary series = line-of-sight (LOS) slope distance change. Phase 3 checks showed the coordinate-derived
# 3D displacement is noisier (3-8 mm median change between readings vs ~1 mm for LOS) and has a coordinate
# re-setup on ~22 May 2014 that shifts coordinates by up to ~0.3 m while LOS stays continuous. The West Wall file
# has no LOS column, so it is used for context only.
pr = sw.drop_duplicates(['Prism', 't'], keep='first').sort_values(['Prism', 't'])
print('prism readings', len(pr), 'prisms', pr.Prism.nunique())

# 3D displacement (mm) relative to each prism's first reading
first = pr.groupby('Prism')[['E', 'N', 'H']].transform('first')
pr['dE'] = (pr.E - first.E) * 1000; pr['dN'] = (pr.N - first.N) * 1000; pr['dH'] = (pr.H - first.H) * 1000
# 6-hour bins labelled by their END: a reading at 03:10 belongs to the bin ending 06:00 and is known at 06:00
pr['g'] = pr.t.dt.ceil('6h')
b = pr.groupby(['Prism', 'g']).agg(dE=('dE', 'median'), dN=('dN', 'median'), dH=('dH', 'median'),
                                   los=('Adjusted Distance Diff', 'median'), nread=('t', 'size'),
                                   E=('E', 'median'), N=('N', 'median'), H=('H', 'median')).reset_index()
b['d3c'] = np.sqrt(b.dE**2 + b.dN**2 + b.dH**2)   # 3D from coordinates (secondary)
b['disp'] = -b.los   # mm, positive = prism moved toward the instrument (distance shortened)
grid = pd.date_range(b.g.min(), b.g.max(), freq='6h')
prisms = sorted(b.Prism.unique())
idx = pd.MultiIndex.from_product([prisms, grid], names=['Prism', 'g'])
P = b.set_index(['Prism', 'g']).reindex(idx).reset_index()
P['observed'] = P.disp.notna()
# static prism location = first observed coordinates (known from installation)
loc = b.sort_values('g').groupby('Prism')[['E', 'N', 'H']].first()
P = P.drop(columns=['E', 'N', 'H']).join(loc, on='Prism')
# active window: between a prism's first and last reading (outside it the prism did not exist / was lost)
span = b.groupby('Prism').g.agg(['min', 'max'])
P = P.join(span, on='Prism'); P = P[(P.g >= P['min']) & (P.g <= P['max'])].drop(columns=['min', 'max'])
P = P.sort_values(['Prism', 'g']).reset_index(drop=True)

# ---- causal kinematic features: carry the last observation forward at most 4 steps (24 h) for feature use only
g = P.groupby('Prism')
P['d_ff'] = g.disp.ffill(limit=4)
P['age_h'] = (P.g - P.g.where(P.observed).groupby(P.Prism).ffill()).dt.total_seconds() / 3600
for k, name in [(1, '6h'), (4, '1d'), (12, '3d'), (28, '7d')]:
    P[f'v_{name}'] = (P.d_ff - g.d_ff.shift(k)) / (k / STEPS_PER_DAY)   # mm/day
P['a_1d'] = P.v_1d - g.v_1d.shift(4)                                     # mm/day per day
P['a_3d'] = (P.v_3d - g.v_3d.shift(12)) / 3
NOISE_V = 1.0   # LOS noise ~0.6 mm per reading plus whole-mm rounding -> ~1 mm/day on a 1-day difference
P['inv_v'] = 1 / np.maximum(P.v_1d.abs(), NOISE_V)
# slope of inverse velocity over the last 3 days (Fukuzono); negative = accelerating
def roll_slope(s, w=12):
    x = np.arange(w, dtype=float); x -= x.mean()
    return s.rolling(w, min_periods=8).apply(lambda y: np.nan if np.isnan(y).sum() > 4 else np.polyfit(np.arange(w)[~np.isnan(y)], y[~np.isnan(y)], 1)[0] * STEPS_PER_DAY, raw=True)
P['inv_v_slope'] = g.inv_v.transform(roll_slope)
# hours since 1-day velocity first exceeded 3x noise (onset of movement), known causally
fast = P.v_1d > 3 * NOISE_V
first_fast = P.g.where(fast).groupby(P.Prism).cummin()
P['h_since_onset'] = (P.g - first_fast).dt.total_seconds() / 3600
P['d_total'] = P.d_ff

# ---- spatial: mean 1-day velocity of the 5 nearest other prisms at the same time
xy = loc[['E', 'N']]
nn = {}
for p in prisms:
    d = np.hypot(xy.E - xy.loc[p, 'E'], xy.N - xy.loc[p, 'N']).drop(p).nsmallest(5); nn[p] = list(d.index)
V = P.pivot(index='g', columns='Prism', values='v_1d')
P['v_nbr'] = [np.nanmean(V.loc[t, nn[p]].values) if V.loc[t, nn[p]].notna().any() else np.nan for p, t in zip(P.Prism, P.g)]

# ---- rain: BoM day D = 24 h to 09:00 on D, known at 09:00 D
rn = pd.concat([pd.read_csv(D + f'/weather-data/IDCJAC0009_029167_{y}_Data.csv') for y in (2013, 2014)])
rn['t'] = pd.to_datetime(rn[['Year', 'Month', 'Day']]) + pd.Timedelta('9h')
rs = rn.set_index('t')['Rainfall amount (millimetres)'].sort_index()
for days in (1, 3, 7, 14):
    roll = rs.rolling(f'{days}D', min_periods=1).sum()    # calendar window (t - days, t]: the last `days` daily values; NaN days skipped
    P[f'rain_{days}d'] = roll.reindex(P.g, method='ffill').values
P['rain_missing'] = rs.isna().astype(float).reindex(P.g, method='ffill').values

# ---- microseismic events (epoch UTC -> AEST naive), counts and potency within 300 m of the prism
ev = pd.read_csv(D + '/seismic-event-data/events-and-blasts.csv')
ev['t'] = pd.to_datetime(ev.EventTimeEpochSeconds, unit='s') + pd.Timedelta('10h')
ev_t = ev.t.values; evE = ev['LocE [m]'].values; evN = ev['LocN [m]'].values; pot = ev['Potency [m^3]'].values
EV_END = ev.t.max()
for p in prisms:
    m = P.Prism == p
    near = np.hypot(evE - xy.loc[p, 'E'], evN - xy.loc[p, 'N']) < 300
    tn = np.sort(ev_t[near]); cp = np.concatenate([[0], np.cumsum(pot[near][np.argsort(ev_t[near])])])
    gt = P.loc[m, 'g'].values
    for days in (1, 7):
        lo = np.searchsorted(tn, gt - np.timedelta64(days, 'D'), 'right'); hi = np.searchsorted(tn, gt, 'right')
        P.loc[m, f'ev_n_{days}d'] = hi - lo
        P.loc[m, f'ev_pot_{days}d'] = cp[hi] - cp[lo]
evcols = [c for c in P.columns if c.startswith('ev_')]
P.loc[P.g > EV_END, evcols] = np.nan        # catalogue ends 1 Apr 2014: unknown, not zero
P.loc[P.g < ev.t.min().floor('D'), evcols] = np.nan
# documented blast (11 Feb 2014 10:40): hours since blast, NaN before it
P['h_since_blast'] = (P.g - pd.Timestamp('2014-02-11 10:40')).dt.total_seconds() / 3600
P.loc[P.h_since_blast < 0, 'h_since_blast'] = np.nan

# ---- dv/v: value for a 2-day window centred at T is known only at T + 1 day
dv = pd.read_csv(D + '/velocity-change-measurements/mean-velocity-changes.txt', sep='\t')
dv['t'] = pd.to_datetime(dv.Date) + pd.Timedelta('1D')
dvs = dv.set_index('t')['Velocity Change (%)']
P['dvv'] = dvs.reindex(P.g, method='ffill', tolerance=pd.Timedelta('3D')).values
P['dvv_rate'] = (dvs.diff() / 2).reindex(P.g, method='ffill', tolerance=pd.Timedelta('3D')).values

# ---- targets: displacement increment over h steps, only when both ends are real observations
for k, name in [(1, '6h'), (4, '24h'), (12, '72h')]:
    fut = g.disp.shift(-k)
    P[f'y_{name}'] = np.where(P.observed & fut.notna(), fut - P.disp, np.nan)
    P[f'vfut_{name}'] = P[f'y_{name}'] / (k / STEPS_PER_DAY)
P['period'] = pd.cut(P.g, [pd.Timestamp('2013-01-01'), pd.Timestamp('2014-02-23'), pd.Timestamp('2014-04-01'), pd.Timestamp('2015-01-01')],
                     labels=['pre_failure', 'failure_accel', 'post_failure'], right=False)
P.to_pickle(OUT + '/panel.pkl')
print(P.shape, 'observed share', P.observed.mean().round(3))
print(P.groupby('period', observed=True)[['y_6h', 'y_24h', 'y_72h']].count())
print(P[['v_1d', 'inv_v_slope', 'v_nbr', 'rain_7d', 'ev_n_7d', 'dvv']].describe().T.round(2))
