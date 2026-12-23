"""Calibration variants for 90% intervals around the residual model (temporal design). Quantile boosted trees are
fitted on the first 75% of training time (as in forecast.py). Calibration variants:
  split    : one conformal quantile from the last 25% of training time (CQR, as in the main analysis)
  rolling  : conformal quantile from only the most recent 7 days of training data
  velocity : separate conformal quantiles by speed at forecast time (|v_1d| in [0, 3), [3, 10), [10, inf) mm/day), from the
             last 25%; origins with no 1-day velocity form an 'unknown' class and get the pooled (split) quantile
  aci      : adaptive conformal inference (from forecast.py)
Reports coverage, median and mean width and the interval (Winkler) score by regime and speed class, and weekly coverage.
Usage: python -I conformal_revision.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings('ignore')
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl'); P = P[P.g >= '2014-01-08'].copy()
ALPHA = 0.1; LAB = SPEED_LABELS[:3]
def hgbq(q): return HGB(loss='quantile', quantile=q, max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)
def cq(sc): sc = np.asarray(sc); n = len(sc); return np.quantile(sc, min(1, np.ceil((n + 1) * (1 - ALPHA)) / n)) if n else np.nan
rows = []
for hname, k in H.items():
    y = f'y_{hname}'
    for a, b in WINDOWS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        tr = P[(P.g <= a - pd.Timedelta(hours=6 * k)) & P[y].notna()]; te = P[(P.g >= a) & (P.g < b) & P[y].notna()]
        cut = tr.g.quantile(0.75); fit, cal = tr[tr.g <= cut - pd.Timedelta(hours=6 * k)], tr[tr.g > cut]
        if len(cal) <= 200 or len(fit) <= 500: continue
        r = fit[y] - cv_pred(fit, k); lo_m, hi_m = hgbq(ALPHA / 2).fit(fit[ALL], r), hgbq(1 - ALPHA / 2).fit(fit[ALL], r)
        def band(df): c = cv_pred(df, k).values; return c + lo_m.predict(df[ALL]), c + hi_m.predict(df[ALL])
        lc, hc = band(cal); sc = np.maximum(lc - cal[y].values, cal[y].values - hc)
        lt, ht = band(te)
        o = pd.DataFrame({'Prism': te.Prism.values, 'g': te.g.values, 'y': te[y].values, 'period': te.period.astype(str).values, 'horizon': hname,
                          'speed': speed_class(te.v_1d)})
        q = cq(sc); o['split_lo'], o['split_hi'] = lt - q, ht + q
        rec = (cal.g > cal.g.max() - pd.Timedelta('7D')).values; qr = cq(sc[rec]) if rec.sum() >= 30 else q
        o['rolling_lo'], o['rolling_hi'] = lt - qr, ht + qr
        cb = speed_class(cal.v_1d)
        qb = {l: (cq(sc[cb == l]) if (cb == l).sum() >= 30 else q) for l in LAB}; qb['unknown'] = q   # unknown speed: pooled quantile
        qv = o.speed.map(qb).values; o['velocity_lo'], o['velocity_hi'] = lt - qv, ht + qv
        rows.append(o); print(hname, a.date(), round(q, 2), round(qr, 2), {l: round(v, 2) for l, v in qb.items()}, flush=True)
C = pd.concat(rows)
F = pd.read_pickle(W + '/forecasts.pkl'); F = F[(F.design == 'temporal') & F.aci_lo.notna()][['Prism', 'g', 'horizon', 'aci_lo', 'aci_hi', 'cqr_lo', 'cqr_hi']]
C = C.merge(F, on=['Prism', 'g', 'horizon'], how='left')
print('split reproduces main CQR (max abs diff):', np.nanmax(np.abs(C.split_lo - C.cqr_lo)))
C.to_pickle(OUT + '/intervals_revision.pkl')
def summ(s, m):
    lo, hi = s[f'{m}_lo'], s[f'{m}_hi']; w = hi - lo
    score = w + (2 / ALPHA) * ((lo - s.y).clip(lower=0) + (s.y - hi).clip(lower=0))
    return dict(coverage=((s.y >= lo) & (s.y <= hi)).mean(), width_median=w.median(), width_mean=w.mean(), interval_score_mean=score.mean())
out = []
for (h, per, sp), s in list(C.groupby(['horizon', 'period', 'speed'])) + [((h, per, 'all'), s) for (h, per), s in C.groupby(['horizon', 'period'])] + [((h, 'all', 'all'), s) for h, s in C.groupby('horizon')]:
    for m in ['split', 'rolling', 'velocity', 'aci']:
        out.append(dict(horizon=h, period=per, speed=sp, method=m, n=len(s), **summ(s, m)))
pd.DataFrame(out).to_csv(OUT + '/coverage_revision.csv', index=False)
C['week'] = C.g.dt.to_period('W').dt.start_time
wk = []
for (h, wkk), s in C.groupby(['horizon', 'week']):
    for m in ['split', 'rolling', 'velocity', 'aci']:
        wk.append(dict(horizon=h, week=wkk, method=m, n=len(s), **summ(s, m)))
pd.DataFrame(wk).to_csv(OUT + '/coverage_weekly.csv', index=False)
