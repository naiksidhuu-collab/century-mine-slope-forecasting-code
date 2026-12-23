"""Counts of radar-prism readings and reading-to-reading changes (South-West Corner file), and the robust outlier
screen of the changes. Replaces the hand-copied numbers from audit/inspect.py, which counted changes before removing the
one exact duplicate row and reported only the changes with a defined robust z-score (it drops the 606 changes in the 3
prisms whose change MAD is 0). Usage: python -I reading_counts.py <data dir> <out dir>"""
import sys, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
sw = pd.read_csv(D + '/radar-deformation-data/South_West_Corner_06082014.csv', skiprows=3)
sw['t'] = pd.to_datetime(sw.Date + ' ' + sw.Time, format='%d-%b-%y %H:%M:%S')
out = {'rows_in_file': len(sw), 'exact_duplicate_rows': int(sw.duplicated(['Prism', 't']).sum())}
sw = sw.drop_duplicates(['Prism', 't']).sort_values(['Prism', 't'])
d = sw.groupby('Prism')['Adjusted Distance Diff'].diff()
mad = d.groupby(sw.Prism).transform(lambda x: (x - x.median()).abs().median())
z = (d - d.groupby(sw.Prism).transform('median')) / (1.4826 * mad.replace(0, np.nan))
nx = d.groupby(sw.Prism).shift(-1)
spike = (z.abs() > 6) & (np.sign(d) != np.sign(nx)) & (nx.abs() > 0.5 * d.abs())   # reverses at the next reading (audit/inspect.py definition)
out.update(changes_robust_abs_z_gt_6_reversing=int(spike.sum()))
out.update(unique_readings=len(sw), prisms=sw.Prism.nunique(), reading_to_reading_changes=int(d.notna().sum()),
           prisms_with_zero_change_MAD=int(sw.Prism[mad == 0].nunique()), changes_in_zero_MAD_prisms=int((d.notna() & (mad == 0)).sum()),
           changes_with_defined_robust_z=int(z.notna().sum()), changes_robust_abs_z_gt_6=int((z.abs() > 6).sum()))
pd.Series(out).to_csv(OUT + '/reading_counts.csv', header=['value']); print(pd.Series(out).to_string())
