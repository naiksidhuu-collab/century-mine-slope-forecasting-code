"""Review round 3, Phase 4: metrics and tests asked for by the reviewers, on the existing forecasts (no refitting).
1. Bias (mean error), under-prediction rate and MAE relative to persistence on the same rows, every horizon, design, regime and model.
2. Diebold-Mariano tests with the Harvey-Leybourne-Newbold (1997) small-sample correction and Student-t reference,
   lag = horizon in 6 h steps minus 1, on the time series of cross-prism mean loss differentials (as common.dm_test).
3. H2 as a ratio of ratios: (MAE model / MAE ref, onset and acceleration) / (same, pre-onset), with the shared two-way block
   bootstrap; one set of 'all'-regime weights, so the prism draw is the same in both regimes.
4. Pinball (quantile) loss of the interval end points (levels 0.05 and 0.95) for raw quantile, split CQR and ACI intervals.
All analyses here were added after the results were known and are exploratory.
Usage: python -I metrics_review3.py <work dir> <out dir> [n_boot]"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
W, OUT = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
F = pd.read_pickle(W + '/forecasts_all.pkl'); BS = bootstrap.load(W, NB)
STEPS = {'6h': 1, '24h': 4, '72h': 12}
MODELS = ['persistence', 'const_velocity', 'cv_3d', 'cv_tuned', 'kalman_llt', 'inverse_velocity', 'ridge_residual', 'hgb_direct',
          'hgb_residual', 'hgb_residual_tuned', 'lstm_direct', 'lstm_residual']
PAIRS = [('hgb_residual', 'const_velocity'), ('hgb_residual', 'cv_3d'), ('hgb_residual', 'cv_tuned'), ('hgb_residual', 'kalman_llt'),
         ('hgb_residual', 'hgb_direct'), ('lstm_residual', 'lstm_direct'), ('lstm_residual', 'cv_tuned'), ('kalman_llt', 'cv_tuned')]

def dm_hln(la, lb, times, k):
    d = pd.Series(la - lb).groupby(np.asarray(times)).mean().values; n = len(d); lag = max(k - 1, 0)
    dc = d - d.mean(); gam = [np.sum(dc[l:] * dc[:n - l]) / n for l in range(lag + 1)]
    var = gam[0] + 2 * sum(gam[l] for l in range(1, lag + 1))         # rectangular kernel, as in HLN (1997)
    if var <= 0: var = gam[0] + 2 * sum((1 - l / (lag + 1)) * gam[l] for l in range(1, lag + 1))   # Bartlett fallback if negative
    s = d.mean() / np.sqrt(var / n); hh = lag + 1
    s *= np.sqrt((n + 1 - 2 * hh + hh * (hh - 1) / n) / n)
    return float(s), float(2 * tdist.sf(abs(s), n - 1)), n

groups = list(F.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in F.groupby(['horizon', 'design'])]
m_rows, d_rows = [], []
for (h, d, per), s in groups:
    for m in MODELS:
        x = s[s[m].notna() & s.persistence.notna()]
        if len(x) == 0: continue
        e = (x[m] - x.y).values; mov = x.y.values != 0
        m_rows.append(dict(horizon=h, design=d, period=per, model=m, n=len(x), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                           bias_mm=e.mean(), underprediction_rate=float(np.mean((np.sign(x.y.values) * e)[mov] < 0)),
                           MAE_rel_persistence=np.abs(e).mean() / np.abs(x.persistence - x.y).mean()))
    for a, b in PAIRS:
        x = s[s[a].notna() & s[b].notna()]
        if len(x) < 30: continue
        la, lb = (x[a] - x.y).abs().values, (x[b] - x.y).abs().values
        st, p, nt = dm_hln(la, lb, x.g.values, STEPS[h])
        d_rows.append(dict(horizon=h, design=d, period=per, model=a, reference=b, n=len(x), n_times=nt, MAE_ratio=la.mean() / lb.mean(), DM_HLN_stat=st, DM_HLN_p=p))
pd.DataFrame(m_rows).to_csv(OUT + '/r3_extra_metrics.csv', index=False)
pd.DataFrame(d_rows).to_csv(OUT + '/r3_dm_hln.csv', index=False)

# H2 ratio of ratios
r_rows = []
for (h, d), s in F.groupby(['horizon', 'design']):
    for a, b in [('hgb_residual', 'const_velocity'), ('hgb_residual', 'cv_3d'), ('hgb_residual', 'cv_tuned')]:
        x = s[s[a].notna() & s[b].notna() & s.period.isin(['pre_failure', 'failure_accel'])]
        R = {}
        for per in ['pre_failure', 'failure_accel']:
            z = x[x.period == per]; A, B = BS.means(z, [(z[a] - z.y).abs().values, (z[b] - z.y).abs().values], h, 'all')
            R[per] = ((z[a] - z.y).abs().mean() / (z[b] - z.y).abs().mean(), A / B)
        rr = R['failure_accel'][1] / R['pre_failure'][1]; lo, hi = bootstrap.ci(rr)
        r_rows.append(dict(horizon=h, design=d, model=a, reference=b, ratio_pre=R['pre_failure'][0], ratio_onset=R['failure_accel'][0],
                           ratio_of_ratios=R['failure_accel'][0] / R['pre_failure'][0], rr_lo=lo, rr_hi=hi, share_rr_le_1=float(np.nanmean(rr <= 1))))
pd.DataFrame(r_rows).to_csv(OUT + '/r3_h2_ratio_of_ratios.csv', index=False)

# pinball loss of interval end points
def pin(y, q, tau): u = y - q; return np.mean(np.maximum(tau * u, (tau - 1) * u))
p_rows = []
for (h, d, per), s in groups:
    for nm, lo, hi in [('raw quantile', 'qr_lo', 'qr_hi'), ('split CQR', 'cqr_lo', 'cqr_hi'), ('ACI', 'aci_lo', 'aci_hi')]:
        x = s[s[lo].notna() & s[hi].notna()]
        if len(x) == 0: continue
        p_rows.append(dict(horizon=h, design=d, period=per, interval=nm, n=len(x), pinball_05=pin(x.y.values, x[lo].values, 0.05),
                           pinball_95=pin(x.y.values, x[hi].values, 0.95), coverage=float(((x.y >= x[lo]) & (x.y <= x[hi])).mean())))
pd.DataFrame(p_rows).to_csv(OUT + '/r3_pinball.csv', index=False)
print('done')
