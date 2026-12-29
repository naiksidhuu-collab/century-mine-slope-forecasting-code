# Analysis specification audit

## Sources

The audit compares the record written before any result with later work:

- **Before any result:**
  - the Phase 2 report and plan, 13 Dec 2026, written by 01:49 UTC;
  - the scripts phase3/src/common.py (01:53), forecast.py and evaluate.py (01:59).
- **First saved results:** 02:33 UTC.
- **Later work:** the git history (first commit 08:44 UTC) and later commits.

Script modification times record each script's latest edit. The Phase 3 README notes that one model (scaled-residual trees, hgb_scaled) was added "after the first results were seen (stage 2)". The forecast.py of 01:59, which contains hgb_scaled, may therefore postdate an earlier unsaved run. For the core design the Phase 2 plan is the firmer evidence. That model was dropped in review round 3.

| Analysis component | Fixed before results? | Evidence | Formalised later? | Interpretation |
|---|---|---|---|---|
| Primary task (displacement at 6, 24, 72 h) | Yes | Phase 2 plan, "Task A ... 6, 24 and 72 hours" | No | Fixed |
| Primary horizon = 24 h | Partly | The 24 h horizon is in the plan. Naming it *primary* first appears in the manuscript. | Yes | The comparison existed. Its "primary" status was assigned after results. |
| Primary ML model: residual boosted trees over CV | Yes | Plan: "Gradient-boosted trees predicting the residual over constant-velocity extrapolation" | No | Fixed. The planned monotone constraints were never implemented (deviation; now disclosed). |
| Ridge, direct boosted trees | Ridge yes; direct trees in the 01:59 scripts | Plan; forecast.py | No | Treated as specified |
| LSTM | No | The plan says deep learning only if boosting fails. Added at 09:31 (commit 89710d9) after the trees failed at the onset. | — | Added after results (Table 5 already says so) |
| Reference methods: persistence, CV, inverse velocity | Yes | Plan "Baselines" | No | Fixed |
| CV based on the 1-day velocity | Yes, in code | 1-day velocity is the base in forecast.py (01:59). The plan names CV without a window. | No | Fixed in code before the first saved results |
| 3-day, tuned and other CV windows; Kalman | No | cv_variants.py and statespace.py, commit e7729a4 (13 Dec 10:56) | — | Exploratory |
| Validation designs: walk-forward with horizon embargo, held-out spatial clusters | Yes | Plan "Validation" | No | Fixed |
| Test windows | Yes | common.py WINDOWS (01:53) | No | Fixed |
| Deformation regimes and boundaries | Yes | Plan: pre-failure to 22 Feb, 23 Feb–31 Mar, 1 Apr–6 Aug | No | Fixed |
| Metrics: MAE, RMSE, skill against CV | Yes | Plan "Metrics and tests" | No | Fixed |
| Statistical criteria: DM with HAC, bootstrap intervals | Yes in kind | Plan | Yes | DM and HAC were planned. The HAC lag, the two-way block bootstrap (094a9aa, 15 Dec) and the HLN correction (6b42b17) came later. |
| Six-test primary family and Holm adjustment | No | stats_revision.py first commit e7729a4 (13 Dec 10:56) | Yes | Defined after the first results, using the comparisons fixed before them |
| Expected direction of effects (ML better on slow ground, worse under shift) | No | Not in the plan. The plan's framing is "whether ML forecasts better". | Yes | Retrospective |
| Hypothesis wording H1–H3 | No | First appears in the manuscript drafts | Yes | Retrospective formalisation of fixed comparisons |
| Regime-switch rule | Protocol before its own results | THRESHOLD_SELECTION_AUDIT.md | — | Pre-specified for its own results; motivated by the earlier regime results |
| Interval schemes: split CQR, ACI | Yes | Plan "Uncertainty" | No | Fixed |
| Interval schemes: rolling, speed-conditioned | No | conformal_revision.py, revision rounds | — | Exploratory |
| Exceedance task, thresholds 2/10/50 mm/day, PR-AUC, recall at a fixed false-alarm rate | Yes | Plan "Task B" | No | Fixed |
| Alarm metrics (false alarms per prism-day, detection delay) | No | alarms_revision.py (revision round) | — | Exploratory |
| Ablation, SHAP | Yes | Plan "Explainability" | No | Fixed |
| Prism-loss, freshness, noise-unit and step analyses | No | Revision rounds | — | Exploratory |
| Elapsed-time CV, 3-day-anchored residual trees, held-out alarm threshold, noise and prism-loss audits | No | 25 and 29 Dec 2026 | — | Exploratory (major revision) |

## Six primary tests and Holm adjustment

The six tests are H1 and H2 (residual trees against 1-day CV, pre-onset and onset) and H3 (residual against direct trees, all regimes). Each was run at 24 h in both designs. They are in stats_comparisons_ci.csv with column DM_p_holm, computed by stats_revision.py. They were reproduced byte-for-byte by the clean rerun of 22 Dec 2026 (RESULTS_REPRODUCTION_AUDIT.csv). The Holm step is the standard step-down method applied to these six p-values.

## Manuscript change

- Section 3.11 and Table 5 now separate three things: the comparisons fixed before results, the labels and statistical family added afterwards, and the analyses that are exploratory.
- The two deviations from the plan are now disclosed: monotone constraints were not implemented, and the LSTM was added after results.
