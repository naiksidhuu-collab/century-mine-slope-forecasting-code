"""Prism-level audit of the prism-loss model population (time origin, eligibility, exclusions). Same definitions as audit_revision.py.
Usage: python -I prism_loss_audit.py <work dir> <out dir>"""
import sys, pandas as pd, numpy as np
W, OUT = sys.argv[1], sys.argv[2]
P = pd.read_pickle(W + '/panel.pkl')
obs = P[P.observed]
last = obs.groupby('Prism').g.max(); first = obs.groupby('Prism').g.min()
ref_t = pd.Timestamp('2014-02-21 18:00')
v7 = P[P.g == ref_t].set_index('Prism').v_7d
seen_ref = P[(P.g == ref_t)].set_index('Prism').observed
last_before_ref = obs[obs.g <= ref_t].groupby('Prism').g.max()
rows = []
for pid in sorted(last.index):
    lost = '2014-02-20' <= str(last[pid]) < '2014-02-27'
    surv = (last[pid] >= pd.Timestamp('2014-03-15')) and (first[pid] < pd.Timestamp('2014-02-01'))
    cand = (last[pid] >= pd.Timestamp('2014-02-20')) and (first[pid] < pd.Timestamp('2014-02-01'))
    v = v7.get(pid, np.nan)
    if not cand:
        why = 'first reading on or after 1 Feb' if first[pid] >= pd.Timestamp('2014-02-01') else 'last reading before 20 Feb'
    elif pd.isna(v):
        why = 'no 7-day velocity at 21 Feb 18:00 (no reading 7 days earlier or none within 24 h of 21 Feb 18:00)'
    else: why = ''
    rows.append(dict(prism=pid, first_observation=first[pid], last_observation=last[pid],
                     last_observation_by_21Feb_18h=last_before_ref.get(pid, pd.NaT),
                     active_on_or_after_20Feb=bool(last[pid] >= pd.Timestamp('2014-02-20')),
                     reporting_before_1Feb=bool(first[pid] < pd.Timestamp('2014-02-01')),
                     valid_v7d_21Feb_18h=bool(pd.notna(v)), v7d_21Feb_18h_mm_per_day=v,
                     lost_at_onset=bool(lost), last_reading_before_predictor_time=bool(lost and last[pid] < ref_t),
                     comparison_group='lost' if lost else ('surviving' if surv else 'neither'),
                     in_logistic_model=bool(cand and pd.notna(v)), exclusion_reason=why))
A = pd.DataFrame(rows); A.to_csv(OUT + '/PRISM_LOSS_TIME_ORIGIN_AUDIT.csv', index=False)
L = A[A.lost_at_onset]
S = pd.Series({'prisms': len(A), 'lost': len(L), 'surviving': int((A.comparison_group == 'surviving').sum()), 'neither': int((A.comparison_group == 'neither').sum()),
               'eligible_reporting_before_1Feb_active_after_20Feb': int((A.active_on_or_after_20Feb & A.reporting_before_1Feb).sum()),
               'logistic_n': int(A.in_logistic_model.sum()), 'logistic_lost': int((A.in_logistic_model & A.lost_at_onset).sum()),
               'lost_without_v7d': int((L.valid_v7d_21Feb_18h == False).sum()), 'lost_reporting_from_1Feb': int((L.reporting_before_1Feb == False).sum()),
               'lost_last_reading_before_21Feb_18h': int(L.last_reading_before_predictor_time.sum()),
               'lost_last_reading_min': str(L.last_observation.min()), 'lost_last_reading_max': str(L.last_observation.max())})
S.to_csv(OUT + '/prism_loss_audit_summary.csv', header=['value']); print(S.to_string())
print(L[['prism', 'first_observation', 'last_observation', 'valid_v7d_21Feb_18h', 'in_logistic_model', 'exclusion_reason']].to_string())
