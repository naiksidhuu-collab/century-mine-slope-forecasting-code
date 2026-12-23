"""Sensitivity of inverse-velocity (Fukuzono) extrapolation to its settings: fitting window (days), minimum velocity
for applying IV (mm/day), velocity cap (multiple of current velocity) and the velocity estimate (1-day or 3-day
difference). One setting changed at a time from the default (3 days, 3 mm/day, 10x, 1-day), plus the full
window x threshold grid. Where IV does not apply (velocity below the minimum, non-positive velocity, or a non-negative
inverse-velocity slope) the forecast falls back to constant velocity.
Usage: python -I iv_sensitivity.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl').sort_values(['Prism', 'g']).reset_index(drop=True)
step = ((P.g - P.g.min()).dt.total_seconds() / 21600).values
def inv_slope(vcol, days):
    """Least-squares slope (per day) of 1/max(|v|, noise) over the last `days`, needing >= 2/3 of the bins."""
    w = int(4 * days); u = 1 / np.maximum(P[vcol].abs(), NOISE_V); m = u.notna().astype(float)
    df = pd.DataFrame({'Prism': P.Prism, 'm': m, 'x': step * m, 'y': u.fillna(0), 'xy': (step * u).fillna(0), 'xx': step ** 2 * m})
    R = df.groupby('Prism')[['m', 'x', 'y', 'xy', 'xx']].rolling(w, min_periods=1).sum().reset_index(level=0, drop=True).sort_index()
    den = R.m * R.xx - R.x ** 2
    s = (R.m * R.xy - R.x * R.y) / den.replace(0, np.nan) * 4
    return s.where(R.m >= np.ceil(2 * w / 3)).values
def iv(v0, b, k, vmin, cap): return iv_core(v0, b, k, vmin=vmin, cap=cap)   # common.py; IV_LEGACY=1 gives the pre-review cap
t0, t1 = pd.Timestamp(WINDOWS[0][0]), pd.Timestamp(WINDOWS[-1][1])
# check: default slope reproduces the panel's feature
chk = inv_slope('v_1d', 3); ok = np.isfinite(chk) & P.inv_v_slope.notna().values
print('max abs diff vs panel inv_v_slope', np.nanmax(np.abs(chk[ok] - P.inv_v_slope.values[ok])))
DEF = dict(days=3, vmin=3.0, cap=10, vel='v_1d')
settings = [('default', DEF)]
settings += [(f'window {d} d', {**DEF, 'days': d}) for d in (1, 2, 5, 7)]
settings += [(f'min velocity {v} mm/day', {**DEF, 'vmin': v}) for v in (1.0, 2.0, 5.0)]
settings += [(f'cap {c}x', {**DEF, 'cap': c}) for c in (5, 20)]
settings += [('3-day velocity', {**DEF, 'vel': 'v_3d'})]
settings += [(f'grid {d} d, {v} mm/day', {**DEF, 'days': d, 'vmin': v}) for d in (1, 2, 3, 5, 7) for v in (1.0, 2.0, 3.0, 5.0)]
cache = {}; rows = []
for name, s in settings:
    key = (s['vel'], s['days'])
    if key not in cache: cache[key] = inv_slope(*key)
    b = cache[key]
    v0 = (P[s['vel']].fillna(P.v_3d) if s['vel'] == 'v_1d' else P[s['vel']].fillna(P.v_1d)).fillna(0).values
    for hname, k in H.items():
        y = P[f'y_{hname}'].values; te = ~np.isnan(y) & (P.g >= t0).values & (P.g < t1).values
        pred, applied = iv(v0, b, k, s['vmin'], s['cap']); cvp = v0 * k / STEPS_PER_DAY
        for per in ['pre_failure', 'failure_accel', 'post_failure', 'all']:
            m = te & ((P.period.astype(str).values == per) if per != 'all' else True)
            rows.append(dict(setting=name, horizon=hname, period=per, n=int(m.sum()), share_iv_applied=applied[m].mean(),
                             MAE_iv=np.abs(pred[m] - y[m]).mean(), MAE_cv_same_velocity=np.abs(cvp[m] - y[m]).mean()))
R = pd.DataFrame(rows); R['ratio_iv_vs_cv'] = R.MAE_iv / R.MAE_cv_same_velocity
R.to_csv(OUT + '/iv_sensitivity.csv', index=False)
pd.set_option('display.width', 200)
print(R[(R.horizon == '24h') & ~R.setting.str.startswith('grid')].pivot_table(index='setting', columns='period', values='MAE_iv', sort=False).round(2))
print(R[(R.horizon == '24h') & R.setting.str.startswith('grid')].pivot_table(index='setting', columns='period', values='MAE_iv', sort=False).round(2))
