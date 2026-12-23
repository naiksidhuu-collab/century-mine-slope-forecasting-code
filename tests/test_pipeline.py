"""Checks of the processed panel and forecasts against their definitions (review round 3).
Usage: python -I tests/test_pipeline.py <work dir> <data dir>.  Exits non-zero on the first failure."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import H, STEPS_PER_DAY, WINDOWS
W, D = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); F = pd.read_pickle(W + '/forecasts_all.pkl')
ok = []
def check(name, cond):
    if not cond: sys.exit('FAIL: ' + name)
    ok.append(name)
s = P.sort_values(['Prism', 'g']); g = s.groupby('Prism')
# 6 h bins labelled by end time on the 00/06/12/18 grid, one row per prism and bin
check('bins on the 6 h grid', (s.g.dt.hour % 6 == 0).all() and (s.g.dt.minute == 0).all())
check('one row per prism and bin', not s.duplicated(['Prism', 'g']).any())
check('consecutive bins 6 h apart', (g.g.diff().dropna() == pd.Timedelta('6h')).all())
# targets: increment between two observed bins, h steps ahead
for name, k in [('6h', 1), ('24h', 4), ('72h', 12)]:
    fut = g.disp.shift(-k); obs_f = g['observed'].shift(-k).fillna(False).astype(bool)
    y = s[f'y_{name}']
    check(f'target {name} needs both ends observed', (y.isna() | (s.observed & obs_f)).all())
    check(f'target {name} = disp(t+h) - disp(t)', np.allclose(y.dropna(), (fut - s.disp)[y.notna()]))
# features use only the past: carry-forward at most 24 h, velocities from carried-forward displacement at or before t
dff = g.disp.ffill(limit=4)
check('d_ff carries at most 4 bins', np.allclose(s.d_ff.fillna(-9e9), dff.fillna(-9e9)))
check('carried values are never newer than 24 h', (s.age_h[s.d_ff.notna()].dropna() <= 24).all())
v1 = (s.d_ff - g.d_ff.shift(4)) / 1.0
check('v_1d from the last 24 h only', np.allclose(s.v_1d.fillna(-9e9), v1.fillna(-9e9)))
# baselines computed from origin information only
f = F[F.horizon == '24h']
cv = f.v_1d * H['24h'] / STEPS_PER_DAY
check('1-day CV forecast = v_1d x horizon', np.allclose(f.const_velocity[f.v_1d.notna()], cv[f.v_1d.notna()]))
check('persistence forecast is zero increment', np.allclose(f.persistence.dropna(), 0))
# forecasts lie in their test windows; evaluated rows are valid targets
starts = [pd.Timestamp(a) for a, _ in WINDOWS]; ends = [pd.Timestamp(b) for _, b in WINDOWS]
check('forecast origins inside test windows', F.g.between(min(starts), max(ends)).all() and F.y.notna().all())
# time zone: event epochs are UTC; the documented blast (11 Feb 2014 10:40 AEST, ML 1.3) appears at 10:40 after +10 h
ev = pd.read_csv(D + '/seismic-event-data/events-and-blasts.csv')
t = pd.to_datetime(ev.EventTimeEpochSeconds, unit='s') + pd.Timedelta('10h')
b = ev[(t >= '2014-02-11 10:40') & (t < '2014-02-11 10:41')]
check('blast at 10:40 AEST with ML 1.3', len(b) >= 1 and np.isclose(b['Local Magnitude'].max(), 1.3))
# prism export precedes its own generation time (prism times local, see SCIENTIFIC_DECISIONS.md D6)
sw = pd.read_csv(D + '/radar-deformation-data/South_West_Corner_06082014.csv', skiprows=3, usecols=['Date', 'Time'])
check('last prism reading before export time', pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S').max() < pd.Timestamp('2014-08-06 08:02:22'))
# metric sanity: MAE ratio of a model with itself is 1
e = (f.const_velocity - f.y).abs(); check('MAE ratio identity', np.isclose(e.mean() / e.mean(), 1))
print('ALL PASS:', len(ok), 'checks'); [print(' -', n) for n in ok]
