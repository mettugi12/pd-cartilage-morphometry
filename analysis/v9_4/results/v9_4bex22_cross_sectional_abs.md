# v9_4bex22 — Regional absolute thickness: automated PD/IW vs expert manual DESS (frame `leakfree`: 99 knees, 42 progressor / 57 stable; both visits)

Values mm. Bias = PD − manual DESS. Reference = OAI kMRI_QCart_Eckstein (V00, V06); automated = baseline-grid regional mean of the same knee/visit.

| Region | Visit | n | PD mean ± SD | Manual mean ± SD | Bias ± SD | 95% LoA | r | CCC | MAE |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MFTC | Baseline | 99 | 2.38 ± 0.35 | 3.21 ± 0.71 | -0.83 ± 0.49 | -1.79, +0.12 | 0.78 | 0.29 | 0.84 |
| MFTC | 48 months | 99 | 2.08 ± 0.49 | 2.87 ± 0.91 | -0.79 ± 0.52 | -1.81, +0.23 | 0.88 | 0.47 | 0.81 |
| MFTC | Pooled | 198 | 2.23 ± 0.45 | 3.04 ± 0.83 | -0.81 ± 0.51 | -1.80, +0.18 | 0.85 | 0.41 | 0.83 |
| cMF | Baseline | 99 | 1.16 ± 0.23 | 1.59 ± 0.46 | -0.43 ± 0.31 | -1.04, +0.18 | 0.79 | 0.38 | 0.45 |
| cMF | 48 months | 99 | 0.95 ± 0.33 | 1.37 ± 0.60 | -0.42 ± 0.35 | -1.10, +0.26 | 0.88 | 0.54 | 0.47 |
| cMF | Pooled | 198 | 1.05 ± 0.31 | 1.48 ± 0.55 | -0.43 ± 0.33 | -1.07, +0.22 | 0.85 | 0.50 | 0.46 |
| MT | Baseline | 99 | 1.22 ± 0.19 | 1.62 ± 0.29 | -0.40 ± 0.24 | -0.88, +0.07 | 0.57 | 0.22 | 0.42 |
| MT | 48 months | 99 | 1.14 ± 0.20 | 1.50 ± 0.35 | -0.37 ± 0.24 | -0.84, +0.11 | 0.74 | 0.35 | 0.38 |
| MT | Pooled | 198 | 1.18 ± 0.20 | 1.56 ± 0.33 | -0.39 ± 0.24 | -0.86, +0.09 | 0.68 | 0.30 | 0.40 |
| LFTC | Baseline | 99 | 2.56 ± 0.42 | 3.75 ± 0.78 | -1.19 ± 0.51 | -2.19, -0.19 | 0.80 | 0.24 | 1.20 |
| LFTC | 48 months | 99 | 2.45 ± 0.57 | 3.58 ± 0.92 | -1.13 ± 0.50 | -2.11, -0.15 | 0.88 | 0.38 | 1.14 |
| LFTC | Pooled | 198 | 2.51 ± 0.50 | 3.67 ± 0.86 | -1.16 ± 0.50 | -2.15, -0.17 | 0.85 | 0.31 | 1.17 |
| cLF | Baseline | 99 | 1.15 ± 0.19 | 1.93 ± 0.36 | -0.78 ± 0.26 | -1.29, -0.26 | 0.71 | 0.12 | 0.78 |
| cLF | 48 months | 99 | 1.11 ± 0.26 | 1.86 ± 0.44 | -0.76 ± 0.26 | -1.27, -0.24 | 0.84 | 0.23 | 0.76 |
| cLF | Pooled | 198 | 1.13 ± 0.22 | 1.90 ± 0.40 | -0.77 ± 0.26 | -1.28, -0.25 | 0.79 | 0.18 | 0.77 |
| LT | Baseline | 99 | 1.41 ± 0.30 | 1.82 ± 0.50 | -0.41 ± 0.33 | -1.05, +0.23 | 0.77 | 0.46 | 0.46 |
| LT | 48 months | 99 | 1.34 ± 0.36 | 1.72 ± 0.56 | -0.38 ± 0.32 | -1.01, +0.26 | 0.83 | 0.57 | 0.43 |
| LT | Pooled | 198 | 1.38 ± 0.33 | 1.77 ± 0.53 | -0.39 ± 0.32 | -1.03, +0.24 | 0.81 | 0.52 | 0.44 |

## By arm (MFTC, pooled visits)

| Arm | n knees | Bias ± SD | r | CCC |
|---|--:|--:|--:|--:|
| nonprogressor | 57 | -0.98 ± 0.49 | 0.82 | 0.29 |
| nonprogressor 00m | 57 | -0.99 ± 0.48 | 0.77 | 0.23 |
| nonprogressor 48m | 57 | -0.97 ± 0.50 | 0.86 | 0.34 |
| progressor | 42 | -0.59 ± 0.44 | 0.80 | 0.47 |
| progressor 00m | 42 | -0.63 ± 0.42 | 0.73 | 0.34 |
| progressor 48m | 42 | -0.54 ± 0.45 | 0.77 | 0.43 |

Consistency check: MFTC change (48m − 00m) recomputed from the absolute values, PD vs manual r = 0.79 (all knees in this frame, both arms).

## Dependence on thickness (pooled visits)

| Region | Slope PD on manual | Intercept (mm) | Ratio of means | Bias by tertile of manual thickness (mm) |
|---|--:|--:|--:|---|
| MFTC | 0.46 | +0.82 | 0.73 | -0.29, -0.84, -1.30 |
| cMF | 0.48 | +0.35 | 0.71 | -0.09, -0.47, -0.72 |
| MT | 0.41 | +0.53 | 0.75 | -0.16, -0.40, -0.60 |
| LFTC | 0.50 | +0.68 | 0.68 | -0.69, -1.21, -1.58 |
| cLF | 0.44 | +0.29 | 0.60 | -0.53, -0.80, -0.97 |
| LT | 0.51 | +0.48 | 0.78 | -0.09, -0.44, -0.65 |
