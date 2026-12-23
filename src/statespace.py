"""Local linear trend (Kalman filter) benchmark. State = [level, slope]; observations = 6-hour LOS displacement
with gaps handled by prediction-only steps. Noise variances are chosen per test window and horizon from a fixed grid,
by h-step MAE on training-period forecast origins only (and, in the held-out design, on training clusters only).
Usage: python -I statespace.py <work dir> <out dir>"""
import sys, os, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl')
cl = pd.read_csv(W + '/prism_clusters.csv', index_col=0).cluster
grid = pd.date_range(P.g.min(), P.g.max(), freq='6h'); prisms = sorted(P.Prism.unique())
Y = P.pivot(index='Prism', columns='g', values='disp').reindex(index=prisms, columns=grid).values   # NaN = no reading
nP, nT = Y.shape
QS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]; QL = [0.0, 0.1, 1.0]; RR = [0.5, 2.0]
COMBOS = list(itertools.product(QL, QS, RR))
def run_filter(ql, qs, r):
    """Returns filtered level and slope (mm, mm per step) at every grid time, NaN before a prism's first reading."""
    lev = np.full(nP, np.nan); slo = np.zeros(nP); P11 = np.full(nP, np.nan); P12 = np.zeros(nP); P22 = np.zeros(nP)
    L = np.full((nP, nT), np.nan); S = np.full((nP, nT), np.nan)
    for t in range(nT):
        y = Y[:, t]; started = ~np.isnan(lev)
        # predict
        lev_p = lev + slo; slo_p = slo.copy()
        a11 = P11 + 2 * P12 + P22 + ql; a12 = P12 + P22; a22 = P22 + qs
        # initialise new prisms at their first reading
        new = ~started & ~np.isnan(y)
        lev_p[new] = y[new]; slo_p[new] = 0.0; a11[new] = r; a12[new] = 0.0; a22[new] = 1.0
        # update where observed
        obs = ~np.isnan(y) & ~new
        Sv = a11[obs] + r; K1 = a11[obs] / Sv; K2 = a12[obs] / Sv; innov = y[obs] - lev_p[obs]
        lev_p[obs] += K1 * innov; slo_p[obs] += K2 * innov
        n11 = (1 - K1) * a11[obs]; n12 = (1 - K1) * a12[obs]; n22 = a22[obs] - K2 * a12[obs]
        a11[obs] = n11; a12[obs] = n12; a22[obs] = n22
        lev, slo, P11, P12, P22 = lev_p, slo_p, a11, a12, a22
        L[:, t] = lev; S[:, t] = slo
    return L, S
pi = {p: i for i, p in enumerate(prisms)}; ti = {t: j for j, t in enumerate(grid)}
Q = P[(P.g >= '2014-01-08')].copy(); Q['pi'] = Q.Prism.map(pi); Q['ti'] = Q.g.map(ti); Q['cluster'] = Q.Prism.map(cl)
fc = {}
for c in COMBOS:
    L, S = run_filter(*c)
    fc[c] = (L[Q.pi.values, Q.ti.values], S[Q.pi.values, Q.ti.values])
    print('filter', c, flush=True)
rows, chosen = [], []
for hname, k in H.items():
    y = Q[f'y_{hname}'].values; ok = ~np.isnan(y)
    pred = {c: fc[c][0] + fc[c][1] * k - Q.disp.values for c in COMBOS}       # forecast of d(t+h) - d(t)
    for design in ['temporal', 'heldout_cluster']:
        for a, b in WINDOWS:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            tr = ok & (Q.g.values <= a - pd.Timedelta(hours=6 * k)); te = ok & (Q.g.values >= a) & (Q.g.values < b)
            for cc in ([None] if design == 'temporal' else sorted(cl.unique())):
                trm = tr if cc is None else tr & (Q.cluster.values != cc); tem = te if cc is None else te & (Q.cluster.values == cc)
                if tem.sum() == 0: continue
                score = {c: np.nanmean(np.abs(pred[c][trm] - y[trm])) for c in COMBOS}
                best = min(score, key=score.get)
                chosen.append(dict(horizon=hname, design=design, window=str(a.date()), cluster=-1 if cc is None else cc, q_level=best[0], q_slope=best[1], r=best[2], train_MAE=score[best]))
                rows.append(pd.DataFrame({'Prism': Q.Prism.values[tem], 'g': Q.g.values[tem], 'horizon': hname, 'design': design,
                                          'cluster': -1 if cc is None else cc, 'kalman_llt': pred[best][tem]}))
pd.concat(rows).to_pickle(OUT + '/forecasts_kalman.pkl'); pd.DataFrame(chosen).to_csv(OUT + '/kalman_chosen_params.csv', index=False)
print(pd.DataFrame(chosen).groupby(['horizon', 'design'])[['q_level', 'q_slope', 'r']].agg(lambda x: x.mode()[0]))
# exploratory: every fixed noise setting, MAE by regime over the test windows (shows the responsiveness trade-off)
g_rows = []
t0, t1 = pd.Timestamp(WINDOWS[0][0]), pd.Timestamp(WINDOWS[-1][1])
for hname, k in H.items():
    y = Q[f'y_{hname}'].values; te = ~np.isnan(y) & (Q.g.values >= t0) & (Q.g.values < t1)
    cvp = cv_pred(Q, k).values
    for c in COMBOS:
        e = np.abs(fc[c][0] + fc[c][1] * k - Q.disp.values - y)
        for per in ['pre_failure', 'failure_accel', 'post_failure']:
            m = te & (Q.period.astype(str).values == per)
            g_rows.append(dict(horizon=hname, q_level=c[0], q_slope=c[1], r=c[2], period=per, MAE=e[m].mean(), MAE_cv=np.abs(cvp[m] - y[m]).mean()))
G = pd.DataFrame(g_rows); G['ratio_vs_cv'] = G.MAE / G.MAE_cv; G.to_csv(OUT + '/kalman_fixed_grid_by_regime.csv', index=False)
