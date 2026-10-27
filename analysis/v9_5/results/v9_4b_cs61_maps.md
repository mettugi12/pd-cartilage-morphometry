# v9_4b — PD/IW − in-house DESS label on the population template (61 same-visit pairs, V06)

Per-template-vertex thickness from `process_pair_shared_mesh` (DESS bone = sampling surface, articular rigid ICP, shared IDW); values mm; vertices kept where at least 50 % of knees have a value. Regions on the template: femur = trochlea (anterior to the notch), cMF/pMF, cLF/pLF (first-crossing 75 % split); tibia = MT/LT with anterior/central/posterior thirds.

## Femur (61 knees; 18 outside the depth-SR training pool)

| Region | vertices | DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner | PD − DESS, pool-free (mm) |
|---|--:|--:|--:|--:|--:|--:|--:|
| trochlea | 15689 | 2.00 | 1.42 | -0.58 ± 0.23 | 0.71 | 98 | -0.65 (n=18) |
| cMF | 6183 | 1.45 | 0.80 | -0.65 ± 0.17 | 0.55 | 100 | -0.75 (n=18) |
| pMF | 6104 | 1.92 | 1.33 | -0.59 ± 0.19 | 0.69 | 100 | -0.61 (n=18) |
| cLF | 5158 | 1.68 | 0.80 | -0.88 ± 0.22 | 0.48 | 100 | -1.00 (n=18) |
| pLF | 5521 | 1.96 | 1.25 | -0.71 ± 0.24 | 0.64 | 100 | -0.68 (n=18) |

## Tibia (61 knees; 18 outside the depth-SR training pool)

| Region | vertices | DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner | PD − DESS, pool-free (mm) |
|---|--:|--:|--:|--:|--:|--:|--:|
| MT | 5205 | 1.92 | 1.18 | -0.74 ± 0.29 | 0.61 | 100 | -0.99 (n=18) |
| aMT | 1324 | 1.53 | 0.96 | -0.57 ± 0.26 | 0.63 | 100 | -0.74 (n=18) |
| cMT | 2626 | 2.19 | 1.39 | -0.80 ± 0.38 | 0.64 | 100 | -1.11 (n=18) |
| pMT | 1255 | 1.77 | 0.96 | -0.81 ± 0.32 | 0.54 | 100 | -1.01 (n=18) |
| LT | 5129 | 1.62 | 1.17 | -0.45 ± 0.18 | 0.72 | 100 | -0.41 (n=18) |
| aLT | 1101 | 1.24 | 0.77 | -0.47 ± 0.28 | 0.62 | 95 | -0.55 (n=18) |
| cLT | 2102 | 1.96 | 1.50 | -0.46 ± 0.20 | 0.77 | 98 | -0.45 (n=18) |
| pLT | 1926 | 1.48 | 1.06 | -0.42 ± 0.29 | 0.71 | 93 | -0.27 (n=18) |

