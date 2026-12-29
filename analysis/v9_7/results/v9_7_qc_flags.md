# v9.7 — registration quality control recomputed on the interpolation run

Rule (unchanged): final ASSD > 2.0 mm in either bone, or |translation| > 30 mm. Registration lines parsed for 344 of 344 processed knees.

| Arm | processed | excluded | surface distance only | translation only | both | excluded in the network run |
|---|--:|--:|--:|--:|--:|--:|
| progressor | 172 | 17 | 8 | 6 | 3 | 18 |
| stable | 172 | 20 | 7 | 2 | 11 | 18 |

Flag differs from the network run in 3 of 344 knees:

| Arm | Knee | Network run | Interpolation run | femur ASSD (mm) | tibia ASSD (mm) | femur / tibia translation (mm) |
|---|---|---|---|--:|--:|--:|
| progressor | P163_LEFT | excluded | kept | 1.29 | 1.91 | 16.7 / 18.1 |
| stable | P078_LEFT | kept | excluded | 2.55 | 0.80 | 26.6 / 14.6 |
| stable | P004_RIGHT | kept | excluded | 2.67 | 0.70 | 38.9 / 15.0 |

QC-pass knees: 155 progressor, 152 stable. One knee per participant (seed 42): 151 / 149. Without participants of the segmentation dataset: **146 / 148** (primary). Also without participants of either DSR training stage: 87 / 100 (sensitivity).
