## S28. Hypotheses, comparisons, tests and adjustment

Status: comparisons (model, reference, horizon, regimes, designs) specified before any result; hypotheses formalised afterwards; not externally preregistered. Effect sizes are primary: MAE ratio and MAE difference (mm) with 95% two-way block-bootstrap intervals (prisms within spatial clusters, 3-day blocks within regimes; 2,000 replicates), conditional on this single event. DM p-values use the cross-prism mean loss differential per origin with a Newey-West variance at lag h (primary) and lag 28 (7 days, sensitivity). Holm adjustment is over these six tests only, because they are the only comparisons whose model, reference, horizon and designs were fixed before the results. With the 7-day lag, H2 on held-out clusters gives p = 0.059; its bootstrap interval excludes 1. All other p-values in the supplement are unadjusted and descriptive.

| Hypothesis | Question | Comparison | Design | MAE ratio (95% CI) | MAE difference, mm (95% CI) | DM p, lag h | DM p, lag 28 | Holm p (lag h) | Supported if |
|---|---|---|---|---|---|---|---|---|---|
| H1 | ML adds skill over kinematic extrapolation during slow deformation | Residual trees vs 1-day CV, pre-onset, 24 h | Chronological | 0.81 (0.71–0.89) | -0.40 (-0.61 to -0.25) | <0.001 | <0.001 | 0.001 | Ratio below 1 |
| H1 | ML adds skill over kinematic extrapolation during slow deformation | Residual trees vs 1-day CV, pre-onset, 24 h | Held-out clusters | 0.87 (0.79–0.95) | -0.26 (-0.49 to -0.09) | 0.010 | 0.008 | 0.010 | Ratio below 1 |
| H2 | The advantage deteriorates during accelerating deformation | Residual trees vs 1-day CV, onset and acceleration, 24 h | Chronological | 1.33 (1.09–1.57) | +1.19 (+0.33 to +2.10) | 0.002 | 0.016 | 0.006 | Ratio above 1 |
| H2 | The advantage deteriorates during accelerating deformation | Residual trees vs 1-day CV, onset and acceleration, 24 h | Held-out clusters | 1.26 (1.09–1.47) | +0.92 (+0.39 to +1.39) | 0.005 | 0.059 | 0.010 | Ratio above 1 |
| H3 | Residual learning beats direct learning | Residual vs direct trees, all regimes, 24 h | Chronological | 0.60 (0.52–0.72) | -2.51 (-4.17 to -1.19) | <0.001 | 0.005 | <0.001 | Ratio below 1 |
| H3 | Residual learning beats direct learning | Residual vs direct trees, all regimes, 24 h | Held-out clusters | 0.59 (0.49–0.71) | -2.33 (-3.68 to -1.24) | <0.001 | 0.002 | <0.001 | Ratio below 1 |

## S29. Forecast skill against 3-day and tuned constant velocity

Status: added after first results, exploratory. MAE ratio (95% two-way block-bootstrap interval) of each model to the stated reference; below 1 favours the model. Tuned CV chooses its velocity window on training data in each walk-forward window and exists in the chronological design only. LSTM held-out forecasts exist at 24 h only.

**Reference: 3-day CV**

| Horizon | Design | Model | Pre-onset | Onset and acceleration | Peak and deceleration | All |
|---|---|---|---|---|---|---|
| 6 h | Chronological | Direct LSTM | 1.34 (1.01–1.76) | 2.72 (2.10–3.21) | 1.09 (0.95–1.27) | 1.33 (1.10–1.61) |
| 6 h | Chronological | Direct trees | 1.29 (1.03–1.62) | 1.93 (1.28–2.48) | 1.40 (1.17–1.76) | 1.47 (1.24–1.78) |
| 6 h | Chronological | Kalman LLT | 1.71 (1.01–2.49) | 0.95 (0.90–1.01) | 0.98 (0.90–1.10) | 1.01 (0.93–1.12) |
| 6 h | Chronological | Residual LSTM | 0.98 (0.90–1.08) | 1.16 (1.06–1.26) | 1.04 (0.96–1.13) | 1.05 (0.98–1.12) |
| 6 h | Chronological | Residual ridge | 2.80 (1.46–5.02) | 1.26 (1.14–1.37) | 1.43 (1.14–1.85) | 1.47 (1.22–1.84) |
| 6 h | Chronological | Residual trees | 1.02 (0.93–1.12) | 1.37 (1.11–1.62) | 1.29 (1.09–1.60) | 1.29 (1.12–1.52) |
| 6 h | Chronological | Residual trees (nested tuning) | 0.97 (0.90–1.06) | 1.24 (1.06–1.38) | 1.05 (0.99–1.11) | 1.07 (1.01–1.13) |
| 6 h | Chronological | Tuned CV | 1.02 (0.95–1.13) | 1.04 (0.96–1.16) | 1.00 (1.000–1.000) | 1.01 (0.995–1.02) |
| 6 h | Held-out clusters | Direct trees | 1.40 (1.16–1.72) | 2.58 (1.75–3.23) | 1.63 (1.32–2.03) | 1.75 (1.43–2.13) |
| 6 h | Held-out clusters | Kalman LLT | 1.57 (0.97–2.24) | 0.97 (0.91–1.06) | 0.98 (0.91–1.10) | 1.01 (0.93–1.11) |
| 6 h | Held-out clusters | Residual ridge | 2.87 (1.51–4.72) | 1.29 (1.13–1.54) | 1.40 (1.16–1.76) | 1.46 (1.24–1.77) |
| 6 h | Held-out clusters | Residual trees | 1.11 (0.998–1.24) | 1.23 (1.14–1.33) | 1.24 (1.14–1.39) | 1.23 (1.15–1.34) |
| 24 h | Chronological | Direct LSTM | 1.30 (1.02–1.68) | 4.78 (3.35–6.18) | 1.29 (0.96–1.75) | 1.97 (1.42–2.63) |
| 24 h | Chronological | Direct trees | 1.16 (0.92–1.52) | 3.06 (1.74–4.30) | 2.53 (1.57–4.07) | 2.54 (1.75–3.59) |
| 24 h | Chronological | Kalman LLT | 1.25 (0.89–1.65) | 2.39 (1.62–3.03) | 0.89 (0.75–1.01) | 1.20 (1.003–1.44) |
| 24 h | Chronological | Residual LSTM | 1.04 (0.90–1.17) | 1.29 (1.04–1.73) | 1.09 (0.89–1.24) | 1.13 (0.97–1.26) |
| 24 h | Chronological | Residual ridge | 2.29 (1.26–4.02) | 1.74 (1.29–2.34) | 2.50 (1.55–3.92) | 2.34 (1.69–3.35) |
| 24 h | Chronological | Residual trees | 0.98 (0.82–1.11) | 1.40 (1.16–1.69) | 1.62 (1.19–2.26) | 1.53 (1.24–1.98) |
| 24 h | Chronological | Residual trees (nested tuning) | 0.96 (0.79–1.11) | 1.40 (1.17–1.66) | 1.85 (1.24–2.80) | 1.70 (1.29–2.36) |
| 24 h | Chronological | Tuned CV | 1.02 (0.94–1.15) | 1.06 (0.93–1.26) | 1.00 (1.000–1.000) | 1.01 (0.99–1.05) |
| 24 h | Held-out clusters | Direct LSTM | 1.35 (1.06–1.74) | 5.29 (3.67–6.81) | 1.45 (1.05–2.01) | 2.19 (1.54–2.95) |
| 24 h | Held-out clusters | Direct trees | 1.27 (1.04–1.62) | 3.55 (2.12–4.89) | 2.05 (1.49–3.00) | 2.28 (1.74–3.01) |
| 24 h | Held-out clusters | Kalman LLT | 1.21 (0.85–1.68) | 1.59 (1.25–1.91) | 0.88 (0.76–0.99) | 1.04 (0.92–1.16) |
| 24 h | Held-out clusters | Residual LSTM | 1.05 (0.90–1.17) | 1.21 (1.01–1.52) | 1.14 (0.94–1.29) | 1.14 (0.99–1.27) |
| 24 h | Held-out clusters | Residual ridge | 2.28 (1.36–3.62) | 1.63 (1.25–2.27) | 3.17 (1.81–5.23) | 2.81 (1.90–4.21) |
| 24 h | Held-out clusters | Residual trees | 1.05 (0.89–1.18) | 1.32 (1.09–1.63) | 1.38 (1.14–1.82) | 1.35 (1.16–1.64) |
| 24 h | Held-out clusters | Residual trees (nested tuning) | 1.03 (0.86–1.16) | 1.34 (1.13–1.64) | 1.31 (1.06–1.71) | 1.30 (1.10–1.57) |
| 72 h | Chronological | Direct LSTM | 1.13 (0.90–1.43) | 4.28 (2.80–6.04) | 1.32 (0.89–1.97) | 1.96 (1.38–2.67) |
| 72 h | Chronological | Direct trees | 1.02 (0.80–1.26) | 3.39 (2.11–4.97) | 2.51 (1.40–4.21) | 2.58 (1.70–3.74) |
| 72 h | Chronological | Kalman LLT | 0.93 (0.64–1.15) | 2.18 (1.47–2.80) | 0.89 (0.67–1.15) | 1.19 (0.95–1.43) |
| 72 h | Chronological | Residual LSTM | 1.00 (0.75–1.17) | 1.33 (1.06–1.82) | 0.97 (0.76–1.16) | 1.05 (0.88–1.22) |
| 72 h | Chronological | Residual ridge | 1.86 (0.83–5.20) | 2.96 (1.89–4.82) | 3.04 (2.01–4.50) | 2.92 (2.16–3.95) |
| 72 h | Chronological | Residual trees | 0.96 (0.59–1.24) | 1.40 (1.12–1.82) | 1.35 (0.98–1.87) | 1.33 (1.06–1.68) |
| 72 h | Chronological | Residual trees (nested tuning) | 0.96 (0.59–1.23) | 1.58 (1.27–2.05) | 1.39 (1.02–1.91) | 1.40 (1.12–1.75) |
| 72 h | Chronological | Tuned CV | 0.84 (0.55–1.03) | 1.52 (1.19–1.78) | 1.00 (1.000–1.000) | 1.10 (1.02–1.21) |
| 72 h | Held-out clusters | Direct trees | 1.08 (0.87–1.35) | 4.12 (2.63–5.77) | 1.97 (1.27–3.11) | 2.38 (1.71–3.22) |
| 72 h | Held-out clusters | Kalman LLT | 0.95 (0.67–1.16) | 2.18 (1.47–2.80) | 0.91 (0.75–1.09) | 1.20 (0.99–1.43) |
| 72 h | Held-out clusters | Residual ridge | 1.81 (0.93–4.54) | 2.76 (1.86–4.37) | 3.14 (2.14–4.52) | 2.95 (2.25–3.87) |
| 72 h | Held-out clusters | Residual trees | 0.99 (0.62–1.28) | 1.75 (1.44–2.22) | 1.12 (0.90–1.43) | 1.25 (1.06–1.51) |

**Reference: Tuned CV**

| Horizon | Design | Model | Pre-onset | Onset and acceleration | Peak and deceleration | All |
|---|---|---|---|---|---|---|
| 6 h | Chronological | Direct LSTM | 1.31 (1.02–1.65) | 2.62 (1.94–3.17) | 1.09 (0.95–1.27) | 1.32 (1.09–1.60) |
| 6 h | Chronological | Direct trees | 1.26 (1.03–1.54) | 1.86 (1.19–2.47) | 1.40 (1.17–1.76) | 1.46 (1.23–1.76) |
| 6 h | Chronological | Kalman LLT | 1.68 (1.02–2.38) | 0.92 (0.83–0.999) | 0.98 (0.90–1.10) | 1.01 (0.92–1.11) |
| 6 h | Chronological | Residual LSTM | 0.96 (0.89–1.03) | 1.12 (0.95–1.27) | 1.04 (0.96–1.13) | 1.05 (0.97–1.12) |
| 6 h | Chronological | Residual ridge | 2.75 (1.43–4.84) | 1.21 (1.03–1.37) | 1.43 (1.14–1.85) | 1.46 (1.21–1.82) |
| 6 h | Chronological | Residual trees | 1.00 (0.90–1.10) | 1.32 (1.04–1.60) | 1.29 (1.09–1.60) | 1.28 (1.11–1.51) |
| 6 h | Chronological | Residual trees (nested tuning) | 0.95 (0.86–1.04) | 1.19 (0.96–1.38) | 1.05 (0.99–1.11) | 1.07 (1.003–1.13) |
| 24 h | Chronological | Direct LSTM | 1.27 (1.04–1.51) | 4.49 (2.97–5.99) | 1.29 (0.96–1.75) | 1.94 (1.40–2.58) |
| 24 h | Chronological | Direct trees | 1.13 (0.92–1.36) | 2.87 (1.55–4.20) | 2.53 (1.57–4.07) | 2.51 (1.72–3.55) |
| 24 h | Chronological | Kalman LLT | 1.23 (0.91–1.47) | 2.25 (1.40–2.97) | 0.89 (0.75–1.01) | 1.19 (0.98–1.42) |
| 24 h | Chronological | Residual LSTM | 1.02 (0.85–1.18) | 1.21 (0.93–1.64) | 1.09 (0.89–1.24) | 1.11 (0.95–1.24) |
| 24 h | Chronological | Residual ridge | 2.24 (1.27–3.94) | 1.64 (1.19–2.22) | 2.50 (1.55–3.92) | 2.30 (1.66–3.28) |
| 24 h | Chronological | Residual trees | 0.95 (0.81–1.12) | 1.31 (1.01–1.64) | 1.62 (1.19–2.26) | 1.51 (1.22–1.95) |
| 24 h | Chronological | Residual trees (nested tuning) | 0.94 (0.79–1.12) | 1.32 (1.001–1.63) | 1.85 (1.24–2.80) | 1.68 (1.27–2.31) |
| 72 h | Chronological | Direct LSTM | 1.35 (1.13–1.90) | 2.81 (2.05–3.79) | 1.32 (0.89–1.97) | 1.78 (1.30–2.33) |
| 72 h | Chronological | Direct trees | 1.21 (0.98–1.70) | 2.23 (1.56–3.13) | 2.51 (1.40–4.21) | 2.34 (1.61–3.36) |
| 72 h | Chronological | Kalman LLT | 1.11 (0.94–1.36) | 1.43 (1.14–1.69) | 0.89 (0.67–1.15) | 1.07 (0.89–1.25) |
| 72 h | Chronological | Residual LSTM | 1.19 (1.08–1.48) | 0.87 (0.70–1.27) | 0.97 (0.76–1.16) | 0.95 (0.80–1.12) |
| 72 h | Chronological | Residual ridge | 2.21 (1.05–6.10) | 1.95 (1.29–3.19) | 3.04 (2.01–4.50) | 2.65 (1.98–3.53) |
| 72 h | Chronological | Residual trees | 1.15 (0.94–1.45) | 0.92 (0.77–1.21) | 1.35 (0.98–1.87) | 1.21 (0.98–1.51) |
| 72 h | Chronological | Residual trees (nested tuning) | 1.14 (0.94–1.45) | 1.04 (0.88–1.36) | 1.39 (1.02–1.91) | 1.27 (1.03–1.59) |

**Reference: 1-day CV**

| Horizon | Design | Model | Pre-onset | Onset and acceleration | Peak and deceleration | All |
|---|---|---|---|---|---|---|
| 6 h | Chronological | 3-day CV | 0.95 (0.91–1.01) | 0.93 (0.84–0.99) | 0.89 (0.81–0.96) | 0.89 (0.83–0.96) |
| 6 h | Chronological | Tuned CV | 0.97 (0.89–1.10) | 0.96 (0.85–1.11) | 0.89 (0.81–0.96) | 0.90 (0.83–0.96) |
| 6 h | Held-out clusters | 3-day CV | 0.95 (0.91–1.01) | 0.93 (0.84–0.99) | 0.89 (0.81–0.96) | 0.89 (0.83–0.96) |
| 24 h | Chronological | 3-day CV | 0.83 (0.76–0.96) | 0.95 (0.77–1.10) | 0.78 (0.70–0.93) | 0.82 (0.74–0.93) |
| 24 h | Chronological | Tuned CV | 0.85 (0.75–0.99) | 1.01 (0.81–1.25) | 0.78 (0.70–0.93) | 0.83 (0.74–0.95) |
| 24 h | Held-out clusters | 3-day CV | 0.83 (0.76–0.96) | 0.95 (0.77–1.10) | 0.78 (0.70–0.93) | 0.82 (0.74–0.93) |
| 72 h | Chronological | 3-day CV | 0.86 (0.59–1.19) | 1.05 (0.88–1.20) | 0.74 (0.62–0.94) | 0.80 (0.68–0.96) |
| 72 h | Chronological | Tuned CV | 0.73 (0.50–0.94) | 1.61 (1.18–1.90) | 0.74 (0.62–0.94) | 0.89 (0.72–1.09) |
| 72 h | Held-out clusters | 3-day CV | 0.86 (0.59–1.19) | 1.05 (0.88–1.20) | 0.74 (0.62–0.94) | 0.80 (0.68–0.96) |

## S30. Forecast skill by speed and acceleration at the origin (24 h)

Status: added after first results, exploratory. Speed is the absolute 1-day velocity at the origin; acceleration classes: decelerating (a ≤ −2), steady (−2 < a < 2), accelerating (a ≥ 2 mm/day²); unknown where the acceleration cannot be computed. MAE in mm; ratios are MAE ratios.

| Design | Regime | Grouping | Class | Forecasts | MAE 1-day CV | MAE 3-day CV | Trees / 1-day CV | Trees / 3-day CV | LSTM / 3-day CV | Kalman / 3-day CV |
|---|---|---|---|---|---|---|---|---|---|---|
| Chronological | Pre-onset | Speed (mm/day) | <3 | 2,825 | 1.38 | 1.23 | 0.77 | 0.86 | 1.02 | 0.97 |
| Chronological | Pre-onset | Speed (mm/day) | 3–10 | 326 | 2.45 | 2.52 | 0.97 | 0.94 | 0.91 | 1.32 |
| Chronological | Pre-onset | Speed (mm/day) | ≥10 | 164 | 13.35 | 8.36 | 0.81 | 1.29 | 1.20 | 1.90 |
| Chronological | Pre-onset | Speed (mm/day) | unknown | 126 | 2.22 | 2.22 | 0.98 | 0.98 | 0.97 | 1.39 |
| Chronological | Onset and acceleration | Speed (mm/day) | <3 | 3,002 | 1.09 | 0.84 | 1.17 | 1.52 | 1.20 | 1.15 |
| Chronological | Onset and acceleration | Speed (mm/day) | 3–10 | 404 | 1.98 | 1.53 | 1.12 | 1.46 | 1.68 | 1.26 |
| Chronological | Onset and acceleration | Speed (mm/day) | ≥10 | 1,488 | 8.34 | 8.40 | 1.43 | 1.42 | 1.33 | 2.87 |
| Chronological | Onset and acceleration | Speed (mm/day) | unknown | 170 | 9.92 | 9.92 | 0.98 | 0.98 | 0.99 | 1.10 |
| Chronological | Peak and deceleration | Speed (mm/day) | <3 | 19,592 | 1.62 | 1.54 | 0.96 | 1.01 | 0.84 | 0.92 |
| Chronological | Peak and deceleration | Speed (mm/day) | 3–10 | 1,639 | 3.21 | 2.57 | 0.86 | 1.08 | 1.05 | 0.88 |
| Chronological | Peak and deceleration | Speed (mm/day) | ≥10 | 5,540 | 8.23 | 5.41 | 1.53 | 2.33 | 1.34 | 0.86 |
| Chronological | Peak and deceleration | Speed (mm/day) | unknown | 737 | 2.47 | 2.47 | 1.26 | 1.26 | 1.34 | 0.62 |
| Held-out clusters | Pre-onset | Speed (mm/day) | <3 | 2,825 | 1.38 | 1.23 | 0.86 | 0.97 | 1.04 | 0.94 |
| Held-out clusters | Pre-onset | Speed (mm/day) | 3–10 | 326 | 2.45 | 2.52 | 1.06 | 1.03 | 0.82 | 1.25 |
| Held-out clusters | Pre-onset | Speed (mm/day) | ≥10 | 164 | 13.35 | 8.36 | 0.80 | 1.28 | 1.23 | 1.83 |
| Held-out clusters | Pre-onset | Speed (mm/day) | unknown | 126 | 2.22 | 2.22 | 1.05 | 1.05 | 0.95 | 1.40 |
| Held-out clusters | Onset and acceleration | Speed (mm/day) | <3 | 3,002 | 1.09 | 0.84 | 1.66 | 2.15 | 1.27 | 1.08 |
| Held-out clusters | Onset and acceleration | Speed (mm/day) | 3–10 | 404 | 1.98 | 1.53 | 1.25 | 1.62 | 1.66 | 1.24 |
| Held-out clusters | Onset and acceleration | Speed (mm/day) | ≥10 | 1,488 | 8.34 | 8.40 | 1.21 | 1.20 | 1.20 | 1.81 |
| Held-out clusters | Onset and acceleration | Speed (mm/day) | unknown | 170 | 9.92 | 9.92 | 0.85 | 0.85 | 1.02 | 0.90 |
| Held-out clusters | Peak and deceleration | Speed (mm/day) | <3 | 19,592 | 1.62 | 1.54 | 1.10 | 1.16 | 0.90 | 0.94 |
| Held-out clusters | Peak and deceleration | Speed (mm/day) | 3–10 | 1,639 | 3.21 | 2.57 | 0.86 | 1.07 | 1.06 | 0.89 |
| Held-out clusters | Peak and deceleration | Speed (mm/day) | ≥10 | 5,540 | 8.23 | 5.41 | 1.07 | 1.63 | 1.38 | 0.85 |
| Held-out clusters | Peak and deceleration | Speed (mm/day) | unknown | 737 | 2.47 | 2.47 | 1.78 | 1.78 | 1.29 | 0.62 |
| Chronological | Pre-onset | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 427 | 6.51 | 3.77 | 0.79 | 1.36 | 1.30 | 1.74 |
| Chronological | Pre-onset | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 342 | 2.82 | 3.32 | 0.66 | 0.56 | 0.77 | 0.89 |
| Chronological | Pre-onset | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 2,469 | 1.23 | 1.15 | 0.86 | 0.92 | 1.01 | 1.10 |
| Chronological | Pre-onset | 1-day acceleration (mm/day²) | unknown | 203 | 1.94 | 1.83 | 0.98 | 1.03 | 0.96 | 1.50 |
| Chronological | Onset and acceleration | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 1,011 | 7.73 | 6.81 | 1.28 | 1.46 | 1.16 | 3.17 |
| Chronological | Onset and acceleration | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 587 | 6.37 | 6.31 | 1.40 | 1.41 | 1.56 | 2.45 |
| Chronological | Onset and acceleration | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 3,091 | 1.34 | 1.24 | 1.47 | 1.58 | 1.58 | 1.70 |
| Chronological | Onset and acceleration | 1-day acceleration (mm/day²) | unknown | 375 | 6.58 | 7.69 | 1.16 | 0.99 | 0.82 | 1.40 |
| Chronological | Peak and deceleration | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 4,164 | 8.80 | 4.24 | 0.82 | 1.71 | 1.58 | 0.94 |
| Chronological | Peak and deceleration | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 3,917 | 3.61 | 3.70 | 2.35 | 2.29 | 0.93 | 0.87 |
| Chronological | Peak and deceleration | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 17,915 | 1.68 | 1.70 | 1.30 | 1.29 | 0.87 | 0.87 |
| Chronological | Peak and deceleration | 1-day acceleration (mm/day²) | unknown | 1,512 | 2.36 | 2.44 | 1.27 | 1.23 | 1.21 | 0.76 |
| Held-out clusters | Pre-onset | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 427 | 6.51 | 3.77 | 0.81 | 1.39 | 1.34 | 1.64 |
| Held-out clusters | Pre-onset | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 342 | 2.82 | 3.32 | 0.70 | 0.60 | 0.75 | 0.90 |
| Held-out clusters | Pre-onset | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 2,469 | 1.23 | 1.15 | 0.97 | 1.04 | 1.01 | 1.06 |
| Held-out clusters | Pre-onset | 1-day acceleration (mm/day²) | unknown | 203 | 1.94 | 1.83 | 0.99 | 1.05 | 0.98 | 1.50 |
| Held-out clusters | Onset and acceleration | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 1,011 | 7.73 | 6.81 | 1.14 | 1.29 | 1.14 | 1.86 |
| Held-out clusters | Onset and acceleration | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 587 | 6.37 | 6.31 | 1.16 | 1.17 | 1.37 | 1.64 |
| Held-out clusters | Onset and acceleration | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 3,091 | 1.34 | 1.24 | 1.73 | 1.87 | 1.45 | 1.38 |
| Held-out clusters | Onset and acceleration | 1-day acceleration (mm/day²) | unknown | 375 | 6.58 | 7.69 | 0.98 | 0.84 | 0.85 | 1.19 |
| Held-out clusters | Peak and deceleration | 1-day acceleration (mm/day²) | accelerating (a ≥ 2) | 4,164 | 8.80 | 4.24 | 0.68 | 1.41 | 1.59 | 0.91 |
| Held-out clusters | Peak and deceleration | 1-day acceleration (mm/day²) | decelerating (a ≤ −2) | 3,917 | 3.61 | 3.70 | 1.50 | 1.47 | 1.02 | 0.89 |
| Held-out clusters | Peak and deceleration | 1-day acceleration (mm/day²) | steady (−2 < a < 2) | 17,915 | 1.68 | 1.70 | 1.32 | 1.31 | 0.92 | 0.88 |
| Held-out clusters | Peak and deceleration | 1-day acceleration (mm/day²) | unknown | 1,512 | 2.36 | 2.44 | 1.60 | 1.55 | 1.21 | 0.75 |

## S31. Forecast skill by pre-onset velocity class (24 h)

Status: added after first results, exploratory. Prisms grouped by their absolute 7-day velocity on 21 Feb 2014 (mm/day); prisms without a reading 7 days earlier are not classed. Lost prisms contribute pre-onset forecasts (and one onset-period forecast). After the onset each class contains only its surviving prisms.

| Design | Regime | 7-day velocity class | Prisms | Of which lost | Forecasts | MAE 1-day CV (mm) | Trees / 1-day CV | Trees / 3-day CV | LSTM / 1-day CV |
|---|---|---|---|---|---|---|---|---|---|
| Chronological | Pre-onset | <1 | 31 | 1 | 519 | 1.08 | 0.61 | 0.83 | 0.83 |
| Chronological | Pre-onset | 1–3 | 36 | 5 | 1,069 | 1.46 | 0.74 | 0.90 | 0.82 |
| Chronological | Pre-onset | 3–10 | 24 | 6 | 799 | 2.01 | 0.80 | 0.84 | 0.84 |
| Chronological | Pre-onset | ≥10 | 28 | 10 | 849 | 3.54 | 0.91 | 1.15 | 0.92 |
| Chronological | Onset and acceleration | <1 | 30 | 0 | 1,076 | 1.09 | 1.05 | 1.42 | 0.93 |
| Chronological | Onset and acceleration | 1–3 | 31 | 0 | 1,538 | 1.27 | 1.10 | 1.43 | 0.93 |
| Chronological | Onset and acceleration | 3–10 | 19 | 1 | 1,158 | 2.91 | 1.32 | 1.36 | 1.34 |
| Chronological | Onset and acceleration | ≥10 | 18 | 0 | 1,085 | 10.01 | 1.42 | 1.41 | 1.29 |
| Chronological | Peak and deceleration | <1 | 29 | 0 | 7,566 | 2.19 | 0.85 | 1.00 | 0.78 |
| Chronological | Peak and deceleration | 1–3 | 28 | 0 | 7,892 | 1.87 | 0.86 | 1.04 | 0.80 |
| Chronological | Peak and deceleration | 3–10 | 18 | 0 | 5,477 | 3.09 | 1.72 | 2.28 | 0.90 |
| Chronological | Peak and deceleration | ≥10 | 17 | 0 | 3,838 | 7.15 | 1.58 | 2.09 | 0.92 |
| Held-out clusters | Pre-onset | <1 | 31 | 1 | 519 | 1.08 | 0.63 | 0.84 | 0.87 |
| Held-out clusters | Pre-onset | 1–3 | 36 | 5 | 1,069 | 1.46 | 0.82 | 1.00 | 0.87 |
| Held-out clusters | Pre-onset | 3–10 | 24 | 6 | 799 | 2.01 | 0.85 | 0.89 | 0.83 |
| Held-out clusters | Pre-onset | ≥10 | 28 | 10 | 849 | 3.54 | 0.99 | 1.24 | 0.90 |
| Held-out clusters | Onset and acceleration | <1 | 30 | 0 | 1,076 | 1.09 | 1.19 | 1.61 | 0.98 |
| Held-out clusters | Onset and acceleration | 1–3 | 31 | 0 | 1,538 | 1.27 | 1.53 | 1.99 | 0.99 |
| Held-out clusters | Onset and acceleration | 3–10 | 19 | 1 | 1,158 | 2.91 | 1.35 | 1.40 | 1.26 |
| Held-out clusters | Onset and acceleration | ≥10 | 18 | 0 | 1,085 | 10.01 | 1.19 | 1.19 | 1.18 |
| Held-out clusters | Peak and deceleration | <1 | 29 | 0 | 7,566 | 2.19 | 0.89 | 1.05 | 0.82 |
| Held-out clusters | Peak and deceleration | 1–3 | 28 | 0 | 7,892 | 1.87 | 0.98 | 1.19 | 0.86 |
| Held-out clusters | Peak and deceleration | 3–10 | 18 | 0 | 5,477 | 3.09 | 1.71 | 2.27 | 0.92 |
| Held-out clusters | Peak and deceleration | ≥10 | 17 | 0 | 3,838 | 7.15 | 0.93 | 1.23 | 0.95 |

**Contribution of lost, surviving and other prisms.** Lost: the 25 prisms that stopped on 22 and 23 Feb. Surviving: the 113 prisms reporting before 1 Feb and after 15 Mar. Other: the remaining 22 prisms (started late or stopped at other times). All columns cover the test period, 1 Feb to 7 Aug 2014.

| Group | Regime | Prisms | Readings | Active prism-bins | Observed prism-bins | Valid 24 h forecasts |
|---|---|---|---|---|---|---|
| Lost | Pre-onset | 25 | 1,349 | 2,194 | 1,128 | 699 |
| Lost | Onset and acceleration | 10 | 4 | 16 | 12 | 1 |
| Other | Pre-onset | 15 | 300 | 968 | 294 | 128 |
| Other | Onset and acceleration | 5 | 24 | 336 | 25 | 5 |
| Other | Peak and deceleration | 2 | 1,055 | 648 | 546 | 459 |
| Surviving | Pre-onset | 113 | 5,075 | 9,944 | 4,539 | 2,614 |
| Surviving | Onset and acceleration | 113 | 8,583 | 16,643 | 7,587 | 5,058 |
| Surviving | Peak and deceleration | 111 | 55,753 | 52,382 | 34,720 | 27,049 |

## S32. Fresh and stale observations

Status: added after first results, exploratory. Every scored origin has a reading at the origin, because targets require observed endpoints. The 1-day velocity start point (24 h before the origin) may be carried forward from an earlier reading (at most 24 h). Share of valid 24 h origins with a carried-forward start point: Pre-onset 27%; Onset and acceleration 33%; Peak and deceleration 19%.

| Design | Regime | Origin class | Forecasts | MAE 1-day CV (mm) | MAE 3-day CV (mm) | Trees / 1-day CV | LSTM / 1-day CV | Trees / 3-day CV |
|---|---|---|---|---|---|---|---|---|
| Chronological | Pre-onset | origin and start observed | 2,500 | 1.69 | 1.55 | 0.84 | 0.94 | 0.91 |
| Chronological | Pre-onset | origin observed, start carried forward | 941 | 3.13 | 2.19 | 0.76 | 0.76 | 1.09 |
| Chronological | Onset and acceleration | origin and start observed | 3,394 | 3.16 | 3.54 | 1.64 | 1.45 | 1.47 |
| Chronological | Onset and acceleration | origin observed, start carried forward | 1,670 | 4.45 | 3.17 | 0.88 | 0.90 | 1.23 |
| Chronological | Peak and deceleration | origin and start observed | 22,215 | 2.46 | 2.24 | 1.55 | 0.88 | 1.70 |
| Chronological | Peak and deceleration | origin observed, start carried forward | 5,293 | 5.64 | 3.11 | 0.75 | 0.81 | 1.35 |
| Chronological | All | origin and start observed | 28,109 | 2.48 | 2.34 | 1.52 | 0.97 | 1.61 |
| Chronological | All | origin observed, start carried forward | 7,904 | 5.09 | 3.01 | 0.77 | 0.82 | 1.30 |
| Held-out clusters | Pre-onset | origin and start observed | 2,500 | 1.69 | 1.55 | 0.93 | 0.92 | 1.01 |
| Held-out clusters | Pre-onset | origin observed, start carried forward | 941 | 3.13 | 2.19 | 0.80 | 0.80 | 1.14 |
| Held-out clusters | Onset and acceleration | origin and start observed | 3,394 | 3.16 | 3.54 | 1.46 | 1.30 | 1.31 |
| Held-out clusters | Onset and acceleration | origin observed, start carried forward | 1,670 | 4.45 | 3.17 | 0.96 | 0.94 | 1.35 |
| Held-out clusters | Peak and deceleration | origin and start observed | 22,215 | 2.46 | 2.24 | 1.26 | 0.93 | 1.38 |
| Held-out clusters | Peak and deceleration | origin observed, start carried forward | 5,293 | 5.64 | 3.11 | 0.77 | 0.82 | 1.39 |
| Held-out clusters | All | origin and start observed | 28,109 | 2.48 | 2.34 | 1.27 | 0.99 | 1.34 |
| Held-out clusters | All | origin observed, start carried forward | 7,904 | 5.09 | 3.01 | 0.81 | 0.84 | 1.36 |

**Strict-freshness re-estimate.** The primary comparisons repeated on fully observed origins only (origin and velocity start point both observed); results on all valid origins are in S28 and S29. Unadjusted p-values.

| Test | Design | Regime | Comparison | Forecasts | MAE ratio (95% CI) | Difference (mm) | DM p, lag h |
|---|---|---|---|---|---|---|---|
| H1 | Chronological | Pre-onset | Residual trees vs 1-day CV | 2,500 | 0.84 (0.71–0.97) | -0.27 | 0.015 |
| H2 | Chronological | Onset and acceleration | Residual trees vs 1-day CV | 3,394 | 1.64 (1.39–1.95) | +2.04 | <0.001 |
| H3 | Chronological | All | Residual trees vs Direct trees | 28,109 | 0.57 (0.50–0.69) | -2.82 | <0.001 |
| vs 3-day CV | Chronological | Pre-onset | Residual trees vs 3-day CV | 2,500 | 0.91 (0.74–1.05) | -0.13 | 0.535 |
| vs 3-day CV | Chronological | Onset and acceleration | Residual trees vs 3-day CV | 3,394 | 1.47 (1.22–1.80) | +1.66 | <0.001 |
| H1 | Held-out clusters | Pre-onset | Residual trees vs 1-day CV | 2,500 | 0.93 (0.82–1.04) | -0.12 | 0.170 |
| H2 | Held-out clusters | Onset and acceleration | Residual trees vs 1-day CV | 3,394 | 1.46 (1.29–1.70) | +1.46 | <0.001 |
| H3 | Held-out clusters | All | Residual trees vs Direct trees | 28,109 | 0.54 (0.44–0.67) | -2.65 | <0.001 |
| vs 3-day CV | Held-out clusters | Pre-onset | Residual trees vs 3-day CV | 2,500 | 1.01 (0.82–1.16) | +0.01 | 0.842 |
| vs 3-day CV | Held-out clusters | Onset and acceleration | Residual trees vs 3-day CV | 3,394 | 1.31 (1.07–1.63) | +1.08 | <0.001 |

**Errors relative to measurement noise (24 h).** σ = 0.58 mm per reading (robust SD on stable prisms, data_inventory.py); the noise SD of a displacement increment is √2·σ = 0.83 mm. MAE in mm with 95% block-bootstrap interval, and in units of σ.

| Design | Regime | Model | Forecasts | MAE (95% CI) | MAE / σ |
|---|---|---|---|---|---|
| Chronological | Pre-onset | 1-day CV | 3,441 | 2.08 (1.29–3.93) | 3.6 |
| Chronological | Pre-onset | 3-day CV | 3,441 | 1.73 (1.03–3.24) | 3.0 |
| Chronological | Pre-onset | Kalman LLT | 3,441 | 2.17 (0.93–4.81) | 3.7 |
| Chronological | Pre-onset | Residual trees | 3,441 | 1.69 (0.94–3.42) | 2.9 |
| Chronological | Pre-onset | Residual LSTM | 3,441 | 1.80 (1.14–3.36) | 3.1 |
| Chronological | Onset and acceleration | 1-day CV | 5,064 | 3.59 (2.41–5.23) | 6.1 |
| Chronological | Onset and acceleration | 3-day CV | 5,064 | 3.42 (2.14–5.12) | 5.9 |
| Chronological | Onset and acceleration | Kalman LLT | 5,064 | 8.19 (3.97–13.59) | 14.0 |
| Chronological | Onset and acceleration | Residual trees | 5,064 | 4.77 (3.13–6.85) | 8.2 |
| Chronological | Onset and acceleration | Residual LSTM | 5,064 | 4.40 (3.10–6.06) | 7.5 |
| Chronological | Peak and deceleration | 1-day CV | 27,508 | 3.07 (1.97–4.86) | 5.3 |
| Chronological | Peak and deceleration | 3-day CV | 27,508 | 2.41 (1.55–3.68) | 4.1 |
| Chronological | Peak and deceleration | Kalman LLT | 27,508 | 2.13 (1.32–3.59) | 3.7 |
| Chronological | Peak and deceleration | Residual trees | 27,508 | 3.89 (2.46–5.76) | 6.7 |
| Chronological | Peak and deceleration | Residual LSTM | 27,508 | 2.63 (1.63–4.23) | 4.5 |
| Chronological | All | 1-day CV | 36,013 | 3.05 (2.12–4.45) | 5.2 |
| Chronological | All | 3-day CV | 36,013 | 2.49 (1.76–3.52) | 4.3 |
| Chronological | All | Kalman LLT | 36,013 | 2.99 (1.93–4.39) | 5.1 |
| Chronological | All | Residual trees | 36,013 | 3.81 (2.61–5.34) | 6.5 |
| Chronological | All | Residual LSTM | 36,013 | 2.80 (1.93–4.09) | 4.8 |
| Held-out clusters | Pre-onset | 1-day CV | 3,441 | 2.08 (1.29–3.93) | 3.6 |
| Held-out clusters | Pre-onset | 3-day CV | 3,441 | 1.73 (1.03–3.24) | 3.0 |
| Held-out clusters | Pre-onset | Kalman LLT | 3,441 | 2.09 (0.90–4.60) | 3.6 |
| Held-out clusters | Pre-onset | Residual trees | 3,441 | 1.82 (1.09–3.52) | 3.1 |
| Held-out clusters | Pre-onset | Residual LSTM | 3,441 | 1.81 (1.16–3.39) | 3.1 |
| Held-out clusters | Onset and acceleration | 1-day CV | 5,064 | 3.59 (2.41–5.23) | 6.1 |
| Held-out clusters | Onset and acceleration | 3-day CV | 5,064 | 3.42 (2.14–5.12) | 5.9 |
| Held-out clusters | Onset and acceleration | Kalman LLT | 5,064 | 5.45 (3.02–8.62) | 9.3 |
| Held-out clusters | Onset and acceleration | Residual trees | 5,064 | 4.51 (3.28–6.10) | 7.7 |
| Held-out clusters | Onset and acceleration | Residual LSTM | 5,064 | 4.14 (2.91–5.77) | 7.1 |
| Held-out clusters | Peak and deceleration | 1-day CV | 27,508 | 3.07 (1.97–4.86) | 5.3 |
| Held-out clusters | Peak and deceleration | 3-day CV | 27,508 | 2.41 (1.55–3.68) | 4.1 |
| Held-out clusters | Peak and deceleration | Kalman LLT | 27,508 | 2.13 (1.33–3.55) | 3.6 |
| Held-out clusters | Peak and deceleration | Residual trees | 27,508 | 3.33 (2.31–4.64) | 5.7 |
| Held-out clusters | Peak and deceleration | Residual LSTM | 27,508 | 2.74 (1.73–4.39) | 4.7 |
| Held-out clusters | All | 1-day CV | 36,013 | 3.05 (2.12–4.45) | 5.2 |
| Held-out clusters | All | 3-day CV | 36,013 | 2.49 (1.76–3.52) | 4.3 |
| Held-out clusters | All | Kalman LLT | 36,013 | 2.59 (1.74–3.84) | 4.4 |
| Held-out clusters | All | Residual trees | 36,013 | 3.35 (2.51–4.51) | 5.7 |
| Held-out clusters | All | Residual LSTM | 36,013 | 2.85 (1.98–4.15) | 4.9 |
