# v9_4b — Regional absolute thickness: automated PD/IW vs expert manual DESS (frame `leakfree`: 260 knees, 126 progressor / 134 stable; both visits)

Values mm. Bias = PD − manual DESS. Reference = OAI kMRI_QCart_Eckstein (V00, V06); automated = baseline-grid regional mean of the same knee/visit.

| Region | Visit | n | PD mean ± SD | Manual mean ± SD | Bias ± SD | 95% LoA | r | CCC | MAE |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MFTC | Baseline | 260 | 2.38 ± 0.32 | 3.26 ± 0.63 | -0.88 ± 0.42 | -1.71, -0.06 | 0.80 | 0.25 | 0.89 |
| MFTC | 48 months | 260 | 2.12 ± 0.43 | 2.93 ± 0.77 | -0.81 ± 0.46 | -1.71, +0.09 | 0.86 | 0.40 | 0.83 |
| MFTC | Pooled | 520 | 2.25 ± 0.40 | 3.09 ± 0.72 | -0.85 ± 0.44 | -1.71, +0.02 | 0.84 | 0.35 | 0.86 |
| cMF | Baseline | 260 | 1.18 ± 0.21 | 1.64 ± 0.40 | -0.46 ± 0.27 | -0.99, +0.06 | 0.79 | 0.31 | 0.47 |
| cMF | 48 months | 260 | 0.98 ± 0.30 | 1.42 ± 0.50 | -0.44 ± 0.30 | -1.02, +0.15 | 0.84 | 0.48 | 0.47 |
| cMF | Pooled | 520 | 1.08 ± 0.28 | 1.53 ± 0.47 | -0.45 ± 0.29 | -1.01, +0.11 | 0.83 | 0.43 | 0.47 |
| MT | Baseline | 260 | 1.20 ± 0.17 | 1.62 ± 0.28 | -0.42 ± 0.21 | -0.84, -0.00 | 0.65 | 0.22 | 0.42 |
| MT | 48 months | 260 | 1.14 ± 0.18 | 1.51 ± 0.32 | -0.37 ± 0.21 | -0.79, +0.05 | 0.76 | 0.32 | 0.38 |
| MT | Pooled | 520 | 1.17 ± 0.18 | 1.56 ± 0.30 | -0.40 ± 0.21 | -0.82, +0.02 | 0.72 | 0.28 | 0.40 |
| LFTC | Baseline | 260 | 2.60 ± 0.40 | 3.82 ± 0.68 | -1.22 ± 0.43 | -2.07, -0.38 | 0.81 | 0.21 | 1.23 |
| LFTC | 48 months | 260 | 2.55 ± 0.48 | 3.72 ± 0.77 | -1.17 ± 0.44 | -2.04, -0.30 | 0.85 | 0.29 | 1.18 |
| LFTC | Pooled | 520 | 2.57 ± 0.44 | 3.77 ± 0.73 | -1.20 ± 0.44 | -2.06, -0.34 | 0.83 | 0.25 | 1.20 |
| cLF | Baseline | 260 | 1.15 ± 0.17 | 1.92 ± 0.33 | -0.77 ± 0.24 | -1.24, -0.30 | 0.73 | 0.12 | 0.77 |
| cLF | 48 months | 260 | 1.14 ± 0.21 | 1.89 ± 0.38 | -0.75 ± 0.25 | -1.24, -0.26 | 0.79 | 0.17 | 0.75 |
| cLF | Pooled | 520 | 1.15 ± 0.19 | 1.91 ± 0.36 | -0.76 ± 0.24 | -1.24, -0.28 | 0.77 | 0.14 | 0.76 |
| LT | Baseline | 260 | 1.45 ± 0.31 | 1.90 ± 0.43 | -0.45 ± 0.27 | -0.98, +0.07 | 0.78 | 0.42 | 0.47 |
| LT | 48 months | 260 | 1.41 ± 0.34 | 1.83 ± 0.46 | -0.42 ± 0.27 | -0.96, +0.11 | 0.81 | 0.50 | 0.45 |
| LT | Pooled | 520 | 1.43 ± 0.32 | 1.87 ± 0.45 | -0.44 ± 0.27 | -0.97, +0.09 | 0.80 | 0.46 | 0.46 |

## By arm (MFTC, pooled visits)

| Arm | n knees | Bias ± SD | r | CCC |
|---|--:|--:|--:|--:|
| nonprogressor | 134 | -0.93 ± 0.41 | 0.80 | 0.25 |
| nonprogressor 00m | 134 | -0.93 ± 0.40 | 0.78 | 0.22 |
| nonprogressor 48m | 134 | -0.94 ± 0.42 | 0.81 | 0.27 |
| progressor | 126 | -0.76 ± 0.45 | 0.85 | 0.41 |
| progressor 00m | 126 | -0.84 ± 0.43 | 0.81 | 0.28 |
| progressor 48m | 126 | -0.68 ± 0.46 | 0.82 | 0.42 |

Consistency check: MFTC change (48m − 00m) recomputed from the absolute values, PD vs manual r = 0.79 (all knees in this frame, both arms).

## Dependence on thickness (pooled visits)

| Region | Slope PD on manual | Intercept (mm) | Ratio of means | Bias by tertile of manual thickness (mm) |
|---|--:|--:|--:|---|
| MFTC | 0.47 | +0.80 | 0.73 | -0.44, -0.83, -1.28 |
| cMF | 0.49 | +0.33 | 0.71 | -0.19, -0.47, -0.70 |
| MT | 0.43 | +0.49 | 0.75 | -0.21, -0.40, -0.58 |
| LFTC | 0.51 | +0.67 | 0.68 | -0.82, -1.21, -1.57 |
| cLF | 0.41 | +0.36 | 0.60 | -0.54, -0.77, -0.98 |
| LT | 0.58 | +0.35 | 0.76 | -0.25, -0.45, -0.62 |
