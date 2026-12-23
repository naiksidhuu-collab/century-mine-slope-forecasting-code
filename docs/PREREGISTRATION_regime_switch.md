# Pre-registration: regime-switch test (written 2026-12-13T04:57Z, before any switch result was computed)

Hypothesis: a forecast that uses the residual boosted-tree model (hgb_residual) only while the prism is slow,
and constant-velocity extrapolation otherwise, has lower MAE than constant velocity in every period.

Rule: forecast = hgb_residual if |v_1d| < c, else const_velocity. v_1d = current 1-day velocity (mm/day), known at forecast time;
if v_1d is missing, v_3d is used; if both are missing, hgb_residual is used.

Primary (rule A): c = 3 mm/day, fixed in advance. It is 3 x the 1 mm/day noise floor already used in Phase 3 to define movement onset.
Secondary (rule B): c chosen per walk-forward fold on training data only. The residual model is refit on the first 75% of the
fold's training time (embargo = horizon) and evaluated on the last 25%; c is picked from {1, 2, 3, 5, 10, 20, 50, infinity}
by lowest validation MAE. Ties go to the smaller c. The chosen c is then applied to the stored test forecasts.

Evaluation: same windows, horizons (6, 24, 72 h), designs (chronological and held-out cluster), metrics (MAE, MAE ratio with 95%
prism-bootstrap CI, Diebold-Mariano with HAC) as Phase 3. References: const_velocity and hgb_residual.
Success criterion: rule A MAE ratio vs const_velocity below 1 in all three periods at 24 h, chronological design, with CI upper bound below 1
in at least pre-failure and not above 1 in the others. The test is run once and reported whatever the outcome. No further variants.
