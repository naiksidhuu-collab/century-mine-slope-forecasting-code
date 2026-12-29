#!/usr/bin/env bash
# Reproduce every result, figure and supplementary table. Run steps one at a time: parallel runs oversubscribe OpenMP threads.
# Usage: ./get_data.sh && ./run_all.sh data work [results]
# Every table (make_tables.py) and every number quoted in the manuscript text (text_numbers.py) is generated from the CSVs;
# figures read only CSVs. The final step copies the outputs to results/ (third argument).
# Every confidence interval comes from src/bootstrap.py (one seed, weights shared by all models, references and designs).
# IV_LEGACY=1 reproduces the pre-review inverse-velocity cap, for comparison only.
set -euo pipefail
DATA=${1:-data}; WORK=${2:-work}; RESULTS=${3:-results}
mkdir -p "$WORK" figures
export DATA
# Original pipeline
python -I src/prepare.py  "$DATA" "$WORK"   # 6-hour causal panel
python -I src/reading_counts.py "$DATA" "$WORK"   # readings and reading-to-reading changes
python -I src/data_inventory.py "$DATA" "$WORK"   # facts about the archive quoted in Tables 2-3, Sections 2.3-2.4, S1
python -I src/forecast.py "$WORK" "$WORK"   # walk-forward forecasts + CQR/ACI intervals
python -I src/evaluate.py "$WORK"           # metrics, Diebold-Mariano tests, two-way block bootstrap (bootstrap.py), coverage
python -I src/extras.py   "$WORK" "$WORK"   # exceedance classification, inverse-velocity case study, ablation, SHAP
python -I src/switch.py   "$WORK" "$WORK"   # regime-switch test (protocol time-stamped before its results)
python -I src/sensitivity.py "$WORK" "$WORK"   # one-at-a-time hyperparameter check (24 h)
python -I src/lstm.py     "$WORK" "$WORK"   # LSTM direct/residual, same walk-forward design
for s in 1 2 3 4; do LSTM_SEED=$s python -I src/lstm.py "$WORK" "$WORK"; done   # LSTM seed check
# Analyses added in revision
python -I src/audit_revision.py     "$WORK" "$WORK"   # target/sampling counts, censoring analyses
python -I src/statespace.py         "$WORK" "$WORK"   # Kalman local linear trend baseline
python -I src/cv_variants.py        "$WORK" "$WORK"   # CV with 6 h, 3-day, 7-day and tuned windows
python -I src/iv_sensitivity.py     "$WORK" "$WORK"   # inverse-velocity window/threshold sensitivity
python -I src/features_additive.py  "$WORK" "$WORK"   # additive feature-group experiments, feature correlations
python -I src/nested_tuning.py      "$WORK" "$WORK"   # nested hyperparameter tuning of residual trees
python -I src/conformal_revision.py "$WORK" "$WORK"   # rolling, speed-conditioned and ACI intervals, weekly coverage
python -I src/alarms_revision.py    "$WORK" "$WORK"   # event-based alarm metrics
python -I src/window_sensitivity.py "$WORK" "$WORK"   # alternative test-window schemes
python -I src/stats_revision.py     "$WORK" "$WORK" 2000   # two-way block bootstrap, DM, Holm (H1-H3)
python -I src/step_sensitivity.py   "$WORK"           # exclude origins around the 21 May 2014 instrument step
# Analyses added in the second review round
python -I src/revision2.py          "$WORK" "$WORK" 2000   # 3-day/tuned CV baselines, data freshness, speed classes, noise units, lost prisms
python -I src/metrics_review3.py    "$WORK" "$WORK" 2000   # bias, under-prediction, HLN-corrected DM, H2 ratio of ratios, pinball loss
python -I src/review3_checks.py     "$WORK" "$WORK" 2000   # 1-day CV with true elapsed time; residual trees anchored on 3-day CV
python -I src/alarms_confusion.py   "$WORK" "$WORK"        # alarm confusion counts, held-out threshold check, Table S34
python -I src/available_features_check.py "$WORK" "$WORK" 2000   # residual trees without microseismic and dv/v features, Table S35
python -I src/prism_loss_audit.py   "$WORK" "$WORK"        # prism-level loss-model population
python -I src/noise_audit.py        "$DATA" "$WORK"           # noise estimate by prism and period
python -I src/figure_data.py        "$WORK" "$WORK"   # every series plotted in Figures 1-3 and 5-7, as CSV (figdata_*.csv)
python -I src/figures_revision.py   "$WORK" figures   # Figures 2, 3, 5, 6 and 7 (read only CSVs)
python -I src/fig1_revision.py      "$WORK" figures   # Figure 1 (reads only CSVs)
python -I src/fig_schematic.py      "$WORK" figures   # Figure 4 (validation design) and Figure S1 (window dates from window_sensitivity_windows.csv)
python -I src/supp_tables.py        "$WORK" "$WORK/supp_tables.md"   # Tables S16 to S27
python -I src/supp_tables_rev2.py   "$WORK" "$WORK/supp_tables_rev2.md"   # Tables S28 to S32
python -I src/text_support.py       "$DATA" "$WORK" "$WORK"   # text numbers no other script wrote (21 May step, 10 Mar window, January targets)
python -I src/make_tables.py        "$WORK" "$WORK"   # main Tables 1-10 and S2-S14 (tables_main.md, tables_supp_S1_S15.md)
if [ -f docs/manuscript/manuscript_rev84.md ]; then   # the manuscript snapshot is not in the public code repository
python -I src/text_numbers.py       "$WORK"           # text_numbers.json: every number in the manuscript text with its source
python -I - "$WORK/text_numbers.json" <<'PY'   # fail if any text number has no source
import json, sys
e = [x for x in json.load(open(sys.argv[1])) if not x['source']]
if e: sys.exit('text_numbers.json: %d numbers without a source:\n' % len(e) + '\n'.join(f"  {x['key']} {x['typed']}: {x['location']['context']}" for x in e))
print('text_numbers.json: every number has a source')
PY
fi
python -I tests/test_pipeline.py "$WORK" "$DATA"   # bins, targets, causal features, baselines, windows, time zone
python -I tests/test_bootstrap.py "$WORK"   # same weights everywhere: baseline CIs equal across designs, Table 9 = S29
mkdir -p "$RESULTS" && cp "$WORK"/*.csv "$WORK"/*.md "$RESULTS"/ && { [ -f "$WORK"/text_numbers.json ] && cp "$WORK"/text_numbers.json "$RESULTS"/ || true; }
echo "Results in $RESULTS/ (work files in $WORK/), figures in figures/"
