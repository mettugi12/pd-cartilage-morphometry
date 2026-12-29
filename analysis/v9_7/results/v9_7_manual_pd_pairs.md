# v9.7 — manual PD/IW label versus manual DESS label in the same knees

12 same-visit knees (48-month visit) whose PD/IW scan has a manual label in the segmentation dataset (segmentation split: train 9, val 2, test 1). Pipeline as in the 61-pair analysis: shape-based interpolation of the PD/IW label volume, shortest-distance thickness (`mindist_3d`), cartilage-morphometry 8000991. Values mm; differences are per knee, mean ± SD; P from the paired t test (Wilcoxon signed-rank in brackets). The automated segmentation is not independent of training in these knees; the manual PD/IW − manual DESS comparison involves no model.

## Same-pipeline check

- Regional values recomputed here against the 61-pair run (`r2_sdf_cs61_regional.csv`), largest absolute difference over 12 knees × 4 regions: automated PD/IW 2.22e-16 mm, DESS label 4.44e-16 mm.
- DESS template thickness of the manual-label run against the 61-pair run (24 bone maps): largest absolute difference 0.00e+00 mm; identical set of valid vertices in 24 of 24.

## A. Reference-matched regions of each knee

| Region | DESS label | manual PD/IW | automated PD/IW | manual PD/IW − DESS | knees thinner | P | automated PD/IW − DESS | P | automated − manual PD/IW | P |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| MFTC | 3.33 ± 0.57 | 2.24 ± 0.33 | 2.31 ± 0.27 | -1.10 ± 0.40 | 12/12 | <0.001 (<0.001) | -1.02 ± 0.42 | <0.001 (<0.001) | +0.07 ± 0.20 | 0.223 (0.301) |
| cMF | 1.59 ± 0.39 | 1.08 ± 0.26 | 1.05 ± 0.20 | -0.51 ± 0.22 | 12/12 | <0.001 (<0.001) | -0.54 ± 0.26 | <0.001 (<0.001) | -0.03 ± 0.11 | 0.386 (0.622) |
| MT | 1.74 ± 0.27 | 1.16 ± 0.20 | 1.26 ± 0.17 | -0.58 ± 0.29 | 12/12 | <0.001 (<0.001) | -0.48 ± 0.20 | <0.001 (<0.001) | +0.10 ± 0.17 | 0.065 (0.077) |
| LFTC | 3.60 ± 0.66 | 2.39 ± 0.50 | 2.57 ± 0.43 | -1.21 ± 0.26 | 12/12 | <0.001 (<0.001) | -1.03 ± 0.31 | <0.001 (<0.001) | +0.19 ± 0.15 | 0.001 (0.003) |
| cLF | 1.71 ± 0.22 | 0.97 ± 0.15 | 1.00 ± 0.11 | -0.74 ± 0.21 | 12/12 | <0.001 (<0.001) | -0.71 ± 0.18 | <0.001 (<0.001) | +0.03 ± 0.08 | 0.229 (0.151) |
| LT | 1.89 ± 0.46 | 1.42 ± 0.42 | 1.58 ± 0.36 | -0.47 ± 0.13 | 12/12 | <0.001 (<0.001) | -0.31 ± 0.16 | <0.001 (<0.001) | +0.16 ± 0.13 | 0.002 (0.009) |

## B. Regions on the population template

Per-knee regional means over the template vertices that carry a value from all three sources.

| Region | DESS label | manual PD/IW | automated PD/IW | manual PD/IW − DESS | ratio | knees thinner | P | automated PD/IW − DESS | ratio | P | automated − manual PD/IW | P |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| trochlea | 2.08 ± 0.32 | 1.25 ± 0.23 | 1.53 ± 0.19 | -0.83 ± 0.22 | 0.60 | 12/12 | <0.001 (<0.001) | -0.55 ± 0.18 | 0.74 | <0.001 (<0.001) | +0.28 ± 0.09 | <0.001 (<0.001) |
| cMF | 1.53 ± 0.34 | 0.85 ± 0.30 | 0.88 ± 0.24 | -0.68 ± 0.17 | 0.55 | 12/12 | <0.001 (<0.001) | -0.65 ± 0.14 | 0.57 | <0.001 (<0.001) | +0.03 ± 0.12 | 0.409 (0.424) |
| pMF | 1.95 ± 0.33 | 1.09 ± 0.33 | 1.27 ± 0.29 | -0.86 ± 0.22 | 0.56 | 12/12 | <0.001 (<0.001) | -0.67 ± 0.17 | 0.65 | <0.001 (<0.001) | +0.19 ± 0.11 | <0.001 (<0.001) |
| cLF | 1.75 ± 0.27 | 0.71 ± 0.17 | 0.84 ± 0.15 | -1.04 ± 0.31 | 0.40 | 12/12 | <0.001 (<0.001) | -0.91 ± 0.21 | 0.48 | <0.001 (<0.001) | +0.13 ± 0.14 | 0.007 (0.009) |
| pLF | 1.93 ± 0.34 | 0.99 ± 0.37 | 1.23 ± 0.29 | -0.93 ± 0.27 | 0.52 | 12/12 | <0.001 (<0.001) | -0.70 ± 0.19 | 0.64 | <0.001 (<0.001) | +0.23 ± 0.14 | <0.001 (<0.001) |
| MT | 2.02 ± 0.33 | 1.30 ± 0.30 | 1.47 ± 0.21 | -0.73 ± 0.45 | 0.64 | 12/12 | <0.001 (<0.001) | -0.55 ± 0.34 | 0.73 | <0.001 (<0.001) | +0.17 ± 0.30 | 0.069 (0.077) |
| LT | 1.75 ± 0.45 | 1.36 ± 0.46 | 1.61 ± 0.40 | -0.39 ± 0.13 | 0.77 | 12/12 | <0.001 (<0.001) | -0.15 ± 0.13 | 0.92 | 0.002 (<0.001) | +0.25 ± 0.15 | <0.001 (<0.001) |
