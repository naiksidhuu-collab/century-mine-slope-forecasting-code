"""Sensitivity to the 21 May 2014 step in slope distance (instrument/processing change visible in the raw data).
Drops forecasts whose features or targets span the step (origins 18 May 12:00 to 28 May 12:00) and recomputes MAE ratios.
Usage: python -I step_sensitivity.py <work dir>"""
import sys, pandas as pd, numpy as np
W = sys.argv[1]
sw = None
F = pd.read_pickle(W + '/forecasts_all.pkl')
ex = (F.g >= '2014-05-18 12:00') & (F.g <= '2014-05-28 12:00')
M = ['persistence', 'cv_3d', 'cv_tuned', 'kalman_llt', 'inverse_velocity', 'hgb_direct', 'hgb_residual', 'hgb_residual_tuned', 'lstm_direct', 'lstm_residual']
rows = []
for (h, d), x in F.groupby(['horizon', 'design']):
    for lab, y in [('all forecasts', x), ('excluding 18-28 May origins', x[~ex.loc[x.index]])]:
        for per in ['post_failure', 'all']:
            z = y if per == 'all' else y[y.period == per]
            cv = (z.const_velocity - z.y).abs().mean()
            r = {'horizon': h, 'design': d, 'sample': lab, 'period': per, 'n': len(z), 'MAE_cv': cv}
            for m in M:
                if m in z and z[m].notna().all(): r[m] = (z[m] - z.y).abs().mean() / cv
            if z.hgb_direct.notna().all(): r['H3_resid_vs_direct'] = (z.hgb_residual - z.y).abs().mean() / (z.hgb_direct - z.y).abs().mean()
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(W + '/step_sensitivity.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string())
print('forecasts excluded:', ex.groupby([F.horizon, F.design]).sum().to_dict())
