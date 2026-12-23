# When does machine learning outperform kinematic forecasting?

Code for a leakage-controlled evaluation of open-pit slope displacement forecasting through the documented
February 2014 slope failure at Century Mine, Queensland, Australia.

## Data

Monitoring data are **not** stored here. They come from:
de Wit, T. (2025). *Data used for the study of time-lapse velocity variations during an open-pit mine slope failure
using seismic noise interferometry.* Zenodo, record [15003054](https://zenodo.org/records/15003054). CC BY 4.0.
Described in de Wit & Snieder (2026), Seismica 5(1), https://doi.org/10.26443/seismica.v5i1.1902.

`./get_data.sh` downloads the archive and checks its MD5 (`3adeb6c853d2e87249b7d3549a2a00ca`).
Note: the archive's `radar-deformation-data` folder holds automated total station (prism) exports, not radar.
See `docs/data_dictionary.csv` and `docs/dataset_register.csv`.

## Reproduce

```bash
pip install -r requirements.txt
./get_data.sh
./run_all.sh data work     # about 1.5-2 h on 4 CPU cores (revision analyses included)
```

| Step | Script | Output |
| --- | --- | --- |
| 6-hour causal panel, features, targets | `src/prepare.py` | `panel.pkl` |
| Task A forecasts: persistence, constant velocity, inverse velocity, ridge, boosted trees; chronological and held-out-cluster walk-forward; CQR and ACI intervals | `src/forecast.py` | `forecasts.pkl`, `prism_clusters.csv` |
| MAE/RMSE, skill, Diebold-Mariano (HAC), two-way block bootstrap, interval coverage | `src/evaluate.py` | `metrics_taskA.csv`, `tests_taskA.csv`, `coverage_taskA.csv` |
| Task B exceedance classification, Task C inverse-velocity case study, feature-group ablation, SHAP | `src/extras.py` | `metrics_taskB.csv`, `taskC_*.csv`, `ablation_taskA_24h.csv`, `shap_*.csv` |
| Regime switch, protocol time-stamped before its results (`docs/PREREGISTRATION_regime_switch.md`; an internal record, not an external preregistration) | `src/switch.py` | `switch_tests.csv`, `switch_chosen_cutoffs.csv` |
| Hyperparameter sensitivity, residual boosted trees, 24 h | `src/sensitivity.py` | `sensitivity_hgb_24h.csv` |
| LSTM (direct and residual), same walk-forward and held-out designs | `src/lstm.py` | `lstm_tests.csv` |
| LSTM seed check (seeds 1 to 4, 24 h, residual) | `LSTM_SEED=n src/lstm.py` | `lstm_tests_seed1.csv` to `lstm_tests_seed4.csv` |
| Target and sampling counts; censoring analyses (lost vs surviving prisms, loss model, common-prism and IPW evaluation) | `src/audit_revision.py` | `rev_*.csv` |
| Kalman local linear trend baseline | `src/statespace.py` | `kalman_*.csv` |
| Constant velocity with 6 h, 3-day, 7-day and tuned windows | `src/cv_variants.py` | `cv_tuned_chosen.csv` |
| Inverse-velocity sensitivity | `src/iv_sensitivity.py` | `iv_sensitivity.csv` |
| Additive feature groups and kinematic feature correlations | `src/features_additive.py` | `features_additive_24h.csv`, `kinematic_feature_spearman.csv` |
| Nested hyperparameter tuning | `src/nested_tuning.py` | `tuning_chosen.csv` |
| Conformal variants (split, rolling, speed-conditioned, ACI), widths, interval score, weekly coverage | `src/conformal_revision.py` | `coverage_revision.csv`, `coverage_weekly.csv` |
| Event-based alarm metrics | `src/alarms_revision.py` | `alarms_revision.csv` |
| Test-window sensitivity | `src/window_sensitivity.py` | `window_sensitivity_24h.csv` |
| Shared two-way block bootstrap (one seed; weights reused by every model, reference, design and script) | `src/bootstrap.py` | used by evaluate, switch, lstm, stats_revision, revision2, figures_revision |
| Reading and reading-to-reading change counts | `src/reading_counts.py` | `reading_counts.csv` |
| Diebold-Mariano (lag h and 28), Holm correction for H1-H3, CIs from bootstrap.py | `src/stats_revision.py` | `stats_metrics_ci.csv`, `stats_comparisons_ci.csv` |
| Sensitivity to the 21 May 2014 instrument step | `src/step_sensitivity.py` | `step_sensitivity.csv` |
| Strong kinematic baselines (3-day and tuned CV) for every model, horizon and design; data freshness and strict-freshness re-estimate; speed and acceleration classes; errors in noise units; lost-prism contributions; pre-onset velocity classes | `src/revision2.py` | `rev2_*.csv` |
| Facts about the archived data (rows, prisms, dates, intervals, noise, rainfall, events, dv/v) | `src/data_inventory.py` | `data_inventory.csv` |
| Every series plotted in the figures | `src/figure_data.py` | `figdata_*.csv` |
| Figures 1 to 7 and S1 (read only result CSVs) | `src/fig1_revision.py`, `src/figures_revision.py`, `src/fig_schematic.py` | `figures/*.png` |
| Supplementary Tables S16 to S27 and S28 to S32 | `src/supp_tables.py`, `src/supp_tables_rev2.py` | `supp_tables.md`, `supp_tables_rev2.md` |
| Main Tables 1 to 10 and Supplementary Tables S2 to S14 | `src/make_tables.py` | `tables_main.md`, `tables_supp_S1_S15.md` |
| Text numbers that no other script writes (21 May step, 10 March window MAE, January targets, lost prisms by date) | `src/text_support.py` | `text_support.csv` |


`src/figures.py` (figures of the first submission) was removed in the third review round; the revision figure scripts replace it.

`results/` holds every CSV and the generated tables; `run_all.sh` copies them there from the work folder.
`docs/manuscript/` holds the text-only Tables 1, 5 and S2. The manuscript text and its number registry (`src/text_numbers.py`, `text_numbers.json`) are not in this repository; `run_all.sh` skips that step when the manuscript snapshot is absent.
No table or number is typed by hand: interval ends within 0.005 of 1 are printed to 3 decimals (`src/fmt.py`).

## Design notes

- Modelled series: line-of-sight slope-distance change (sign flipped, positive toward the instrument). Coordinate-derived
  3D displacement is noisier and shifts by up to 0.37 m around 21-23 May 2014 (text_support.csv).
- On 21 May 2014 at about 09:00 the slope-distance series of every reporting prism steps at the same time (82 of the 90
  prisms read in that cycle, 13-122 mm, median 55 mm; text_support.csv), together with a coordinate shift and the end of whole-millimetre rounding. This looks
  like an instrument or processing change, not slope movement. It is kept in the main analysis and its effect is tested in
  `src/step_sensitivity.py` (forecast origins from 18 May 12:00 to 28 May 12:00 excluded); the conclusions do not change.
- No target is imputed; features use only information available at forecast time; training ends one horizon before each test window.
- Hyperparameters were fixed in advance; seeds are 0.
- The post hoc scaled-residual trees (`hgb_scaled`) were removed in the third review round (see SCIENTIFIC_DECISIONS.md). The regime-switch rule was recorded in a time-stamped protocol file before its results and run once; this is an internal record, not an external preregistration.
- The LSTM, the sensitivity check and every script listed after `lstm.py` in `run_all.sh` were added at revision and are reported as exploratory, except the H1-H3 tests in `stats_revision.py`. Settings were fixed before each first run; `step_sensitivity.py` was written after the 21 May step was found and is post hoc. LSTM results are for seed 0; seeds 1 to 4 are a stability check only. LSTM training on CPU takes about 10 minutes for all horizons.

## Licence

Code: MIT. Data: CC BY 4.0 (cite de Wit 2025 and de Wit & Snieder 2026).
