# r2_sdf — PD/IW − in-house DESS label on the population template (61 same-visit pairs, V06)

Per-template-vertex thickness from `process_pair_shared_mesh` (DESS bone = sampling surface, articular rigid ICP, shared IDW); values mm; vertices kept where at least 50 % of knees have a value. Regions on the template: femur = trochlea (anterior to the notch), cMF/pMF, cLF/pLF (first-crossing 75 % split); tibia = MT/LT with anterior/central/posterior thirds.

## Femur (61 knees; 49 outside the segmentation dataset)

| Region | vertices | DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner | Outside the subset: DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| trochlea | 15689 | 2.00 | 1.43 | -0.58 ± 0.24 | 0.71 | 98 | 1.99 | 1.40 | -0.58 ± 0.26 (n=49) | 0.71 | 98 |
| cMF | 6183 | 1.45 | 0.80 | -0.65 ± 0.17 | 0.55 | 100 | 1.43 | 0.78 | -0.64 ± 0.18 (n=49) | 0.55 | 100 |
| pMF | 6104 | 1.92 | 1.31 | -0.61 ± 0.19 | 0.68 | 100 | 1.92 | 1.32 | -0.60 ± 0.20 (n=49) | 0.69 | 100 |
| cLF | 5158 | 1.68 | 0.86 | -0.83 ± 0.21 | 0.51 | 100 | 1.67 | 0.86 | -0.81 ± 0.21 (n=49) | 0.52 | 100 |
| pLF | 5521 | 1.96 | 1.26 | -0.70 ± 0.25 | 0.64 | 100 | 1.97 | 1.27 | -0.70 ± 0.26 (n=49) | 0.64 | 100 |

## Tibia (61 knees; 49 outside the segmentation dataset)

| Region | vertices | DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner | Outside the subset: DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| MT | 5205 | 1.92 | 1.47 | -0.46 ± 0.29 | 0.76 | 97 | 1.90 | 1.47 | -0.43 ± 0.28 (n=49) | 0.77 | 96 |
| aMT | 1324 | 1.53 | 1.30 | -0.23 ± 0.28 | 0.85 | 79 | 1.50 | 1.29 | -0.22 ± 0.28 (n=49) | 0.86 | 76 |
| cMT | 2626 | 2.19 | 1.66 | -0.53 ± 0.38 | 0.76 | 93 | 2.15 | 1.66 | -0.49 ± 0.36 (n=49) | 0.77 | 92 |
| pMT | 1255 | 1.77 | 1.24 | -0.53 ± 0.28 | 0.70 | 97 | 1.78 | 1.25 | -0.53 ± 0.26 (n=49) | 0.70 | 100 |
| LT | 5129 | 1.62 | 1.42 | -0.20 ± 0.18 | 0.87 | 85 | 1.59 | 1.37 | -0.22 ± 0.19 (n=49) | 0.86 | 84 |
| aLT | 1101 | 1.24 | 1.01 | -0.23 ± 0.30 | 0.81 | 85 | 1.26 | 1.02 | -0.24 ± 0.32 (n=49) | 0.81 | 84 |
| cLT | 2102 | 1.96 | 1.76 | -0.20 ± 0.21 | 0.90 | 79 | 1.86 | 1.66 | -0.19 ± 0.22 (n=49) | 0.90 | 76 |
| pLT | 1926 | 1.48 | 1.29 | -0.19 ± 0.27 | 0.87 | 74 | 1.49 | 1.26 | -0.23 ± 0.27 (n=49) | 0.85 | 82 |

