"""Every number drawn in Figures 1, 2, 3, 5g and 7, written as CSV files (figdata_*.csv), so that the figure scripts read
results CSVs only. Usage: DATA=<raw data dir> python -I figure_data.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
W, OUT = sys.argv[1], sys.argv[2]; D = os.environ.get('DATA', 'data')
P = pd.read_pickle(W + '/panel.pkl'); F = pd.read_pickle(W + '/forecasts_all.pkl')
LS = pd.read_csv(W + '/rev_lost_vs_surviving_prisms.csv', index_col=0); lost = LS.index[LS.group == 'lost']
ONSET = pd.Timestamp('2014-02-23'); T0, T1 = pd.Timestamp('2013-12-25'), pd.Timestamp('2014-08-08')

# Figure 1a: daily rainfall (value of BoM day D, plotted at 09:00 on D)
rn = pd.concat([pd.read_csv(D + f'/weather-data/IDCJAC0009_029167_{y}_Data.csv') for y in (2013, 2014)])
rn['t'] = pd.to_datetime(rn[['Year', 'Month', 'Day']]); rn = rn[(rn.t >= T0) & (rn.t <= T1)]
pd.DataFrame({'t': rn.t + pd.Timedelta('9h'), 'rain_mm': rn['Rainfall amount (millimetres)']}).to_csv(OUT + '/figdata_rain.csv', index=False)
# Figures 1b and 2: microseismic catalogue (AEST), cumulative count and epicentres
ev = pd.read_csv(D + '/seismic-event-data/events-and-blasts.csv')
ev['t'] = pd.to_datetime(ev.EventTimeEpochSeconds, unit='s', utc=True).dt.tz_convert('Australia/Brisbane').dt.tz_localize(None)
ev = ev.sort_values('t'); ev['cumulative'] = np.arange(1, len(ev) + 1)
ev[['t', 'cumulative', 'Local Magnitude', 'LocE [m]', 'LocN [m]']].rename(columns={'Local Magnitude': 'ML', 'LocE [m]': 'E', 'LocN [m]': 'N'}).to_csv(OUT + '/figdata_events.csv', index=False)
# Figure 1c: example prisms
o = P[P.observed == 1]
EX = ['31-1440', '31-1867', '31-1530', '31-1628']
o[o.Prism.isin(EX)][['Prism', 'g', 'd_ff']].assign(abs_disp_mm=lambda d: d.d_ff.abs()).drop(columns='d_ff').to_csv(OUT + '/figdata_example_prisms.csv', index=False)
# Figure 1d: median and 90th percentile of |v_1d| across reporting prisms, daily running median of the 6 h values
q = o[o.g >= '2014-01-08'].groupby('g').v_1d
v50 = q.agg(lambda s: s.abs().quantile(0.5)).rolling(4, min_periods=1).median(); v90 = q.agg(lambda s: s.abs().quantile(0.9)).rolling(4, min_periods=1).median()
pd.DataFrame({'v1d_abs_median': v50, 'v1d_abs_p90': v90}).to_csv(OUT + '/figdata_velocity_quantiles.csv')
# Figure 2: prism locations, |displacement| by 10 Mar (or last earlier reading), lost flag
loc = P.groupby('Prism')[['E', 'N']].first(); disp = P[P.g <= '2014-03-10'].groupby('Prism').d_ff.last().abs()
loc.assign(abs_disp_10Mar_mm=disp.reindex(loc.index), lost=loc.index.isin(lost), group=LS.group.reindex(loc.index).fillna('other')).to_csv(OUT + '/figdata_prisms.csv')
# Figure 3: readings per prism and day
P[P.observed].assign(day=lambda d: d.g.dt.floor('D')).groupby(['Prism', 'day']).size().rename('bins_observed').to_csv(OUT + '/figdata_availability.csv')
# Figure 5g: weekly 24 h MAE ratio to 1-day CV, chronological design, shared bootstrap (24 h 'all' weights restricted to the week)
BS = bootstrap.load(W)
x = F[(F.horizon == '24h') & (F.design == 'temporal')].copy(); x['week'] = x.g.dt.to_period('W').dt.start_time
rows = []
for m in ['cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual']:
    for wk, s in x.groupby('week'):
        if len(s) < 50: continue
        la, lb = (s[m] - s.y).abs().values, (s.const_velocity - s.y).abs().values; r = BS.compare(s, la, lb, '24h', 'all')
        rows.append(dict(model=m, week=wk, n=len(s), ratio=r['ratio'], ratio_lo=r['ratio_lo'], ratio_hi=r['ratio_hi']))
pd.DataFrame(rows).to_csv(OUT + '/figdata_weekly_ratio.csv', index=False)
# Figure 7a: speed distributions (density of log10(1 + |v_1d|), 15 bins from 0 to 3)
tr = P[(P.g >= '2014-01-08') & (P.g <= ONSET - pd.Timedelta('1D')) & P.y_24h.notna()]
te1 = P[(P.g >= ONSET) & (P.g < '2014-04-01') & P.y_24h.notna()]; te2 = P[(P.g >= '2014-04-01') & (P.g < '2014-05-01') & P.y_24h.notna()]
bins = np.linspace(0, 3, 16); hrows = []
for lab, d in [('Training data, 8 Jan-22 Feb', tr), ('Test, 23 Feb-31 Mar', te1), ('Test, April (peak)', te2)]:
    dens, _ = np.histogram(np.log10(d.v_1d.abs().fillna(0) + 1), bins=bins, density=True)
    hrows += [dict(sample=lab, bin_lo=bins[i], bin_hi=bins[i + 1], density=dens[i], n=len(d)) for i in range(len(dens))]
pd.DataFrame(hrows).to_csv(OUT + '/figdata_speed_hist.csv', index=False)
# Figure 7b, c: corrections and skill by speed class (24 h, chronological)
x['spd'] = pd.cut(x.v_1d.abs().fillna(0), [-0.01, 1, 3, 10, 30, 100, 1e6], labels=['<1', '1-3', '3-10', '10-30', '30-100', '>100'])
z = x[x.period == 'failure_accel'].groupby('spd', observed=True).apply(lambda s: pd.Series({'actual': (s.y - s.const_velocity).mean(), 'hgb': (s.hgb_residual - s.const_velocity).mean(),
                                                                                          'lstm': (s.lstm_residual - s.const_velocity).mean(), 'n': len(s)}))
r = x.groupby('spd', observed=True).apply(lambda s: pd.Series({**{m: (s[m] - s.y).abs().mean() / (s.const_velocity - s.y).abs().mean() for m in ['cv_3d', 'kalman_llt', 'hgb_residual', 'lstm_residual']}, 'n': len(s)}))
z.to_csv(OUT + '/figdata_corrections_by_speed.csv'); r.to_csv(OUT + '/figdata_ratio_by_speed.csv')
print('figure data written')
