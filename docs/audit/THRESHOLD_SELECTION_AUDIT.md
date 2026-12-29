# Threshold selection audit: 3 mm/day regime-switch rule

**Question:** what was known when the 3 mm/day cut-off of the regime-switch rule was chosen?

## Evidence examined

The times below are file modification times (UTC) on the project's shared drive. This folder keeps the working files of the original analysis session of 13 Dec 2026, and its files were not regenerated later. Git history cannot confirm these times: the first commit (7ef3179, 13 Dec 2026 08:44 UTC) came after all of them, and it holds the same files.

| Time (UTC, 13 Dec 2026) | File (original analysis folder) | What it shows |
|---|---|---|
| 01:49:27 | phase2/HANDOFF.md, plus the Phase 2 report | Phase 3 plan written before any pipeline code or result. It gives the noise floor as "about 0.6 mm" and says "Use 0.6 mm as the noise floor for velocity thresholds". |
| 01:52:17 | phase3/src/prepare.py | Defines the feature "hours since 1-day velocity first exceeded 3x noise" (`fast = P.v_1d > 3 * NOISE_V`, with NOISE_V = 1 mm/day). The 3 mm/day value exists here, before any model result. |
| 02:33:15 | phase3/results/metrics_taskA.csv, tests_taskA.csv, coverage_taskA.csv | First complete set of saved results: MAE by horizon, design, **regime** and model, including residual trees against 1-day CV. Results by speed class are not among them. |
| 04:57:56 | phase3/PREREGISTRATION_regime_switch.md | Protocol for the rule. Rule A has c = 3 mm/day, "fixed in advance", justified as "3 x the 1 mm/day noise floor already used in Phase 3 to define movement onset". Rule B selects c on training data. The file states a success criterion and that the test is run once. |
| 04:58:16 | phase3/src/switch.py | Implementation of the rule. |
| 05:00:30 / 05:00:44 | phase3/results/switch_chosen_cutoffs.csv / switch_tests.csv | Rule results. |
| 05:05:21 | phase3/HANDOFF.md | Reports rule A against its criterion ("NOT met"). |

## Chronology

1. **Before any result (by 01:52):** the 3 mm/day threshold (3 × 1 mm/day) was defined as a movement-onset feature. The 1-day CV reference, the residual trees and the regimes were also defined then (Phase 2 plan and prepare.py).
2. **First results (02:33):**
   - By regime, residual trees beat 1-day CV before the onset and were worse during onset and acceleration (Phase 3 HANDOFF).
   - The researcher could therefore see that ML helped on slow ground and hurt on fast ground. **The idea of a velocity-gated switch was motivated by these results.**
3. **Protocol (04:57:56):** the rule and its threshold were written down. The threshold was not tuned: it reused the earlier 3 mm/day onset definition.
4. **Rule results (05:00:44):** computed 2 min 48 s after the protocol. No result by speed class appears in any file written before this time. The speed-class analyses (figdata_ratio_by_speed.csv, rev2_speed_acc_classes.csv) date from 10:56 on 13 Dec and from 15 Dec.

## Remaining uncertainty

- **What was visible at selection:** the regime-level results, which show that ML helps on slow ground and hurts on fast ground, were visible when the threshold was chosen. The threshold value predates them, but the decision to test a switch does not. The rule is therefore pre-specified only with respect to its own results. It is not independent of the first results.
- **Unsaved interim output:** results not saved to files may have been viewed. One example is interactive output between 02:33 and 04:57. The record cannot rule this out.
- **How the times were captured:** they are file-system times on a writable drive, not a third-party timestamp, and the protocol was not lodged with an external registry.

## Manuscript change

Sections 3.10 and 3.11 now state that:
- the rule was written after the regime-level results were known;
- the 3 mm/day cut-off reused the onset threshold defined before any result;
- no speed-stratified result existed when the rule was written;
- the timestamps are file times in the project record, not an external registration.
