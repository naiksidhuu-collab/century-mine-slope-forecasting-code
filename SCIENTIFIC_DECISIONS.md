# Scientific decisions (review round 3)

Decisions made under the master instruction ("make conservative, scientifically justified decisions and document them").
Each can be reversed by the author; the code location is given so a reversal is one edit. Numbers quoted here come from
the named output files, not from hand calculation.

## D1. Measurement-noise σ (was: open Phase 1b decision 1)
- **Choice:** use the measured σ, not the hard-coded 0.6 mm.
- **Why:** a rounded constant in code is a hand-typed number; the measured value is reproducible from the archive.
- **Change:** `src/revision2.py` now reads `noise_sigma_mm` from `data_inventory.csv` (data_inventory.py).
- **Effect:** σ = 0.584 mm, increment noise σ√2 = 0.826 mm (was 0.6 and 0.849). Only the σ-unit columns
  (`MAE_in_sigma`, `diff_in_sigma`, `increment_noise_sd_mm`) changed; every other column of every rev2_*.csv is
  identical to the previous run (checked column by column). No conclusion changes. Manuscript "0.85 mm" becomes "0.83 mm" (Phase 6 text update).

## D2. 21 May instrument step (decision 2)
- **Choice:** the definition implemented in `src/text_support.py`: a prism counts if its first reading in the 08:00–10:00
  cycle on 21 May moved > 10 mm from its previous reading.
- **Result (text_support.csv):** 82 of the 90 prisms read in that cycle (106 reported that day); steps 13–122 mm, median 55 mm.
- **Why:** "71 of 106, median 54" has no script source; the scripted definition is explicit and reproducible.

## D3. Peak velocity, Section 4.1 (decision 3)
- **Choice:** replace "about 110 to 120 mm/day" by two scripted numbers (text_support.py, from the Figure 1d series):
  median of the plotted 90th-percentile 1-day velocity from 15 Mar to 15 Apr 2014 = 125 mm/day, maximum 219 mm/day (bin ending 5 Apr 2014 06:00).
- **Why:** the typed range had no source and understated the plotted peak.

## D4. 3D coordinate noise, Section 2.4 (decision 4)
- **Choice:** replace "median change 3 to 8 mm" (from a code comment) by the scripted per-prism median quartiles, 9.4 and 14.8 mm.

## D5. Table 2 reading interval (decision 5)
- **Choice:** keep the pooled median of all reading intervals (4.0 h) and word it as "median interval between consecutive readings, all prisms pooled"; the per-prism median (4.2 h) is given in the table note.

## D6. Prism time zone (Phase 2)
- **Evidence:** the export header says it was generated on 06-Aug-14 08:02:22; the last prism reading is 06-Aug-14 06:11:33.
  If prism times were UTC and the export time local (AEST = UTC+10), the last reading would fall after the export, which is
  impossible; the record is consistent with prism times in local time. The archive contains no blast flag, so the
  11 Feb blast cannot be matched in the prism record itself.
- **Choice:** keep prism times as AEST (unchanged) and state it as an assumption that is consistent with the export metadata
  but not independently verified.
- **Consequence:** only cross-source features (rain, microseismic, dv/v) depend on this; kinematic features do not. See D8.

## D7. dv/v and microseismic features (Phase 2)
- The dv/v series (mean-velocity-changes.txt) is 0 at its first epoch (25 Dec 2013); the archive does not document how the
  reference trace was formed, so a whole-record reference (look-ahead) cannot be excluded. The microseismic catalogue is a
  post-processed research catalogue with no documented real-time availability.
- **Update (23 Dec 2026, from the full text of de Wit and Snieder, 2026):** dv/v is computed between consecutive 2-day stacks (a moving reference), so there is no whole-record reference; the time-stamp convention of each stack is still undocumented (up to 1 day of look-ahead possible with the 1-day latency used in prepare.py). The paper's figure times are UTC and the blast time is local, consistent with D6.
- **Choice:** classify both feature groups as exploratory, not as information available at the forecast origin, and report the
  main models with and without them (D8). This needs a sentence in Methods and Limitations (Phase 6).

## D8. Kinematic-only check (Phase 2, run)
- `src/extras.py` ablation now also drops seismic + dv/v together, and all exogenous groups (rain, seismic, dv/v) together.
- **Result (ablation_taskA_24h.csv, residual trees, 24 h, chronological design, MAE mm):**
  see the table in results/tables_supp_S1_S15.md (ablation rows). Pre-onset MAE is essentially unchanged without exogenous
  features (1.69 → 1.70), so the pre-onset result does not depend on undocumented-availability features. In onset and
  acceleration, dropping seismic + dv/v raises MAE from 4.77 to 5.44 mm, while dropping all exogenous groups raises it only
  to 4.87 mm; the onset result therefore depends somewhat on which exploratory features are present, and this is reported, not tuned.

## D9. Claim-support checks of references
- Metadata of every DOI was checked against Crossref/DataCite (references/REFERENCE_VERIFICATION.csv, tools/verify_references.py).
  Whether each source supports its sentence was not re-checked from full texts in this pass; those rows say so.

## D10. 21 May step: exclusion instead of correction (Phase 3)
- `src/step_sensitivity.py` already re-evaluates every model without origins from 18 to 28 May, whose features or targets span the step.
  A `--correct-step` option would need re-estimating the per-prism step size, which is itself an analysis choice, and refitting every model.
- **Choice:** keep exclusion as the sensitivity check and do not add a correction (lower credit use; no extra tuning freedom). The step
  is reported as an artefact; the main analysis keeps all forecasts.

## D11. Phase 4 metrics (src/metrics_review3.py, exploratory, added after results)
- Under-prediction rate = share of forecasts with |forecast| below |outcome| in the outcome's direction (rows with non-zero outcome).
- MAE relative to persistence on the same rows replaces MASE: a per-prism in-sample naive scale is undefined for prisms with few training readings.
- HLN-corrected DM: rectangular kernel with lag = horizon steps − 1, HLN factor, Student-t with n−1 df (Bartlett fallback if the variance is negative).
- H2 ratio of ratios uses one set of all-regime bootstrap weights so the prism draw is shared by both regimes.
- Not done: alarm false-alarm rate against a 5% target and detection delay (alarms_revision.py already reports event-based alarm metrics).
