# v9_7 — Regional absolute thickness: automated PD/IW vs expert manual DESS (primary set: 294 knees, 146 progressor / 148 stable; both visits)

Values mm. Bias = PD − manual DESS. Reference = OAI kMRI_QCart_Eckstein (V00, V06); automated = baseline-grid regional mean of the same knee/visit.

| Region | Visit | n | PD mean ± SD | Manual mean ± SD | Bias ± SD | 95% LoA | r | CCC | MAE |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MFTC | Baseline | 294 | 2.42 ± 0.36 | 3.27 ± 0.65 | -0.85 ± 0.38 | -1.60, -0.10 | 0.86 | 0.32 | 0.85 |
| MFTC | 48 months | 294 | 2.16 ± 0.47 | 2.92 ± 0.80 | -0.76 ± 0.43 | -1.61, +0.10 | 0.90 | 0.47 | 0.77 |
| MFTC | Pooled | 588 | 2.29 ± 0.44 | 3.09 ± 0.75 | -0.80 ± 0.41 | -1.61, +0.01 | 0.89 | 0.42 | 0.81 |
| cMF | Baseline | 294 | 1.11 ± 0.23 | 1.65 ± 0.42 | -0.54 ± 0.25 | -1.04, -0.04 | 0.85 | 0.31 | 0.54 |
| cMF | 48 months | 294 | 0.92 ± 0.30 | 1.41 ± 0.53 | -0.49 ± 0.30 | -1.07, +0.10 | 0.88 | 0.46 | 0.51 |
| cMF | Pooled | 588 | 1.02 ± 0.28 | 1.53 ± 0.49 | -0.51 ± 0.28 | -1.06, +0.03 | 0.87 | 0.42 | 0.52 |
| MT | Baseline | 294 | 1.31 ± 0.18 | 1.62 ± 0.28 | -0.31 ± 0.19 | -0.67, +0.05 | 0.77 | 0.37 | 0.32 |
| MT | 48 months | 294 | 1.24 ± 0.21 | 1.51 ± 0.33 | -0.27 ± 0.19 | -0.64, +0.11 | 0.84 | 0.51 | 0.28 |
| MT | Pooled | 588 | 1.27 ± 0.20 | 1.56 ± 0.31 | -0.29 ± 0.19 | -0.66, +0.08 | 0.82 | 0.45 | 0.30 |
| LFTC | Baseline | 294 | 2.64 ± 0.38 | 3.84 ± 0.67 | -1.20 ± 0.40 | -1.98, -0.43 | 0.85 | 0.22 | 1.20 |
| LFTC | 48 months | 294 | 2.59 ± 0.45 | 3.73 ± 0.76 | -1.14 ± 0.42 | -1.97, -0.31 | 0.88 | 0.29 | 1.15 |
| LFTC | Pooled | 588 | 2.61 ± 0.42 | 3.79 ± 0.72 | -1.17 ± 0.41 | -1.98, -0.37 | 0.87 | 0.25 | 1.18 |
| cLF | Baseline | 294 | 1.13 ± 0.17 | 1.93 ± 0.33 | -0.80 ± 0.23 | -1.24, -0.36 | 0.78 | 0.11 | 0.80 |
| cLF | 48 months | 294 | 1.12 ± 0.20 | 1.90 ± 0.38 | -0.78 ± 0.25 | -1.26, -0.29 | 0.81 | 0.15 | 0.78 |
| cLF | Pooled | 588 | 1.13 ± 0.18 | 1.92 ± 0.36 | -0.79 ± 0.24 | -1.25, -0.32 | 0.80 | 0.13 | 0.79 |
| LT | Baseline | 294 | 1.50 ± 0.27 | 1.91 ± 0.42 | -0.40 ± 0.25 | -0.89, +0.08 | 0.83 | 0.46 | 0.42 |
| LT | 48 months | 294 | 1.47 ± 0.30 | 1.83 ± 0.46 | -0.36 ± 0.25 | -0.86, +0.13 | 0.86 | 0.55 | 0.39 |
| LT | Pooled | 588 | 1.49 ± 0.29 | 1.87 ± 0.44 | -0.38 ± 0.25 | -0.87, +0.11 | 0.84 | 0.51 | 0.40 |

## By arm (MFTC, pooled visits)

| Arm | n knees | Bias ± SD | r | CCC |
|---|--:|--:|--:|--:|
| nonprogressor | 148 | -0.89 ± 0.39 | 0.87 | 0.33 |
| nonprogressor 00m | 148 | -0.89 ± 0.38 | 0.85 | 0.29 |
| nonprogressor 48m | 148 | -0.89 ± 0.39 | 0.89 | 0.36 |
| progressor | 146 | -0.71 ± 0.42 | 0.89 | 0.48 |
| progressor 00m | 146 | -0.80 ± 0.39 | 0.87 | 0.34 |
| progressor 48m | 146 | -0.62 ± 0.43 | 0.86 | 0.50 |

Consistency check: MFTC change (48m − 00m) recomputed from the absolute values, PD vs manual r = 0.86 (all knees in this frame, both arms).

## Dependence on thickness (pooled visits)

| Region | Slope PD on manual | Intercept (mm) | Ratio of means | Bias by tertile of manual thickness (mm) |
|---|--:|--:|--:|---|
| MFTC | 0.52 | +0.68 | 0.74 | -0.41, -0.80, -1.19 |
| cMF | 0.51 | +0.24 | 0.66 | -0.25, -0.53, -0.76 |
| MT | 0.52 | +0.47 | 0.81 | -0.12, -0.30, -0.45 |
| LFTC | 0.51 | +0.70 | 0.69 | -0.79, -1.19, -1.54 |
| cLF | 0.41 | +0.34 | 0.59 | -0.57, -0.79, -1.01 |
| LT | 0.55 | +0.45 | 0.79 | -0.17, -0.40, -0.58 |
