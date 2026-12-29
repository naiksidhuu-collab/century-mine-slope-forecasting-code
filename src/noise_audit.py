"""Noise audit (major revision, comment 2): variation of the stable-prism noise estimate between prisms and periods, and the
noise of a 24 h increment of 6 h bin medians (the quantity actually forecast). Same stable prisms and method as data_inventory.py.
Usage: python -I noise_audit.py <data dir> <out dir>"""
import sys, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
sw = pd.read_csv(D + '/radar-deformation-data/South_West_Corner_06082014.csv', skiprows=3)
sw['t'] = pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S'); sw = sw.drop_duplicates(['Prism', 't']).sort_values(['Prism', 't'])
x = 'Adjusted Distance Diff'
rng_ = sw.groupby('Prism')[x].agg(lambda s: s.quantile(.95) - s.quantile(.05)); cnt = sw.groupby('Prism').size()
stable = rng_[cnt > 300].nsmallest(10).index
h = sw[sw.Prism.isin(stable)].copy()
h['res'] = h[x] - h.groupby('Prism')[x].transform(lambda s: s.rolling(15, center=True, min_periods=5).median())
rs = lambda r: 1.4826 * r.abs().median()
rows = [dict(key='sigma_all', value=rs(h.res), definition='robust SD of reading residuals, 10 stable prisms (as data_inventory.py)')]
per = h.groupby('Prism').res.apply(rs)
rows += [dict(key='sigma_prism_min', value=per.min(), definition='smallest per-prism robust SD'), dict(key='sigma_prism_max', value=per.max(), definition='largest per-prism robust SD')]
step = pd.Timestamp('2014-05-21 09:00')
rows += [dict(key='sigma_before_21May', value=rs(h.res[h.t < step]), definition='robust SD before the 21 May step (readings rounded to 1 mm)'),
         dict(key='sigma_after_21May', value=rs(h.res[h.t >= step]), definition='robust SD after the 21 May step (not rounded)')]
# 24 h increment of 6 h bin medians on stable prisms: residual about a 7-day running median of the increments
h['g'] = h.t.dt.ceil('6h'); b = h.groupby(['Prism', 'g'])[x].median().reset_index()
b = b.set_index('g').groupby('Prism')[x].apply(lambda s: s.asfreq('6h')).reset_index()
b['inc24'] = b.groupby('Prism')[x].diff(4)
b['inc_res'] = b.inc24 - b.groupby('Prism').inc24.transform(lambda s: s.rolling(28, center=True, min_periods=8).median())
rows += [dict(key='increment24_bin_median_noise_sd', value=rs(b.inc_res.dropna()), definition='robust SD of 24 h increments of 6 h bin medians about their 7-day running median, stable prisms'),
         dict(key='readings_per_bin_median', value=float(h.groupby(['Prism', 'g']).size().median()), definition='median number of readings per 6 h bin, stable prisms')]
pd.DataFrame(rows).to_csv(OUT + '/noise_audit.csv', index=False); print(pd.DataFrame(rows).round(3).to_string())
# rounding makes the MAD degenerate before 21 May, so also report a trimmed SD (|residual| <= 5 mm) per period
tsd = lambda r: r[r.abs() <= 5].std()
b = b.dropna(subset=['inc_res'])
more = [dict(key='reading_trimmed_sd_before_21May', value=tsd(h.res[h.t < step].dropna()), definition='SD of reading residuals with |residual| <= 5 mm, before 21 May'),
        dict(key='reading_trimmed_sd_after_21May', value=tsd(h.res[h.t >= step].dropna()), definition='same, after 21 May'),
        dict(key='increment24_trimmed_sd_before_21May', value=tsd(b.inc_res[b.g < step]), definition='SD of 24 h bin-median increment residuals with |residual| <= 5 mm, before 21 May'),
        dict(key='increment24_trimmed_sd_after_21May', value=tsd(b.inc_res[b.g >= step]), definition='same, after 21 May')]
pd.DataFrame(rows + more).to_csv(OUT + '/noise_audit.csv', index=False); print(pd.DataFrame(more).round(3).to_string())
