# v9.7 — overlap audit of evaluation sets against model training sets

## 1. PD/IW segmentation model: train / validation / held-out test

| Source | train | validation | test | participants in more than one split |
|---|--:|--:|--:|---|
| OAI scans | 39 | 10 | 12 | train∩val 2, train∩test 3, val∩test 0 |
| Hospital scans | 102 | 26 | 32 | train∩val 2, train∩test 2, val∩test 1 |

Hospital files read: 160. Split ids in create_splits.py: 141 train, 36 val.
Held-out test scans whose participant also has a scan in training or validation: OAI 3 of 12, hospital 3 of 32.

## 2. Evaluation sets against training sets (same knee / same participant)

| Evaluation set | segmentation train | segmentation validation | segmentation test | network fine-tuning train (in-house) | network fine-tuning validation | network pretraining, in-house | network pretraining, OAI-ZIB |
|---|--:|--:|--:|--:|--:|--:|--:|
| longitudinal, processed (344) | 2 / 4 | 1 / 1 | 1 / 2 | 33 / 36 | 5 / 8 | 38 / 44 | 44 / 79 |
| progressors after quality control (151) | 2 / 4 | 1 / 1 | 1 / 1 | 17 / 21 | 3 / 3 | 20 / 24 | 19 / 42 |
| stable knees after quality control (149) | 0 / 1 | 0 / 0 | 0 / 0 | 10 / 11 | 2 / 5 | 12 / 16 | 21 / 35 |
| same-visit pairs (61) | 9 / 10 | 2 / 2 | 1 / 1 | 34 / 34 | 9 / 9 | 43 / 43 | 7 / 9 |
| thickness-definition check (35) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 35 / 35 |
| segmentation test, OAI (12) | 0 / 3 | 0 / 0 | — | 2 / 2 | 0 / 0 | 2 / 2 | 0 / 0 |
| primary longitudinal set, progressors (146) | 0 / 0 | 0 / 0 | 0 / 0 | 14 / 18 | 3 / 3 | 17 / 21 | 17 / 40 |
| primary longitudinal set, stable knees (148) | 0 / 0 | 0 / 0 | 0 / 0 | 10 / 11 | 2 / 5 | 12 / 16 | 21 / 34 |
| thickness maps (49) | 0 / 0 | 0 / 0 | 0 / 0 | 32 / 32 | 7 / 7 | 39 / 39 | 7 / 9 |
| interpolation validation, public segmentations (25) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| segmentation test, independent (38: 9 OAI, 29 hospital) | 0 / 0 | 0 / 0 | — | 1 / 1 | 0 / 0 | 1 / 1 | 0 / 0 |

## 3. Evaluation sets against each other (same knee / same participant)

| | longitudinal, processed (344) | progressors after quality control (151) | stable knees after quality control (149) | same-visit pairs (61) | thickness-definition check (35) | segmentation test, OAI (12) | primary longitudinal set, progressors (146) | primary longitudinal set, stable knees (148) | thickness maps (49) | interpolation validation, public segmentations (25) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| longitudinal, processed (344) | — | 151 / 151 | 149 / 149 | 19 / 23 | 12 / 13 | 1 / 2 | 146 / 146 | 148 / 148 | 17 / 21 | 0 / 0 |
| progressors after quality control (151) | 151 / 151 | — | 0 / 6 | 11 / 13 | 5 / 6 | 1 / 1 | 146 / 146 | 0 / 5 | 9 / 11 | 0 / 0 |
| stable knees after quality control (149) | 149 / 149 | 0 / 6 | — | 5 / 7 | 7 / 7 | 0 / 0 | 0 / 5 | 148 / 148 | 5 / 7 | 0 / 0 |
| same-visit pairs (61) | 19 / 23 | 11 / 13 | 5 / 7 | — | 0 / 0 | 1 / 1 | 9 / 11 | 5 / 7 | 49 / 49 | 0 / 0 |
| thickness-definition check (35) | 12 / 13 | 5 / 6 | 7 / 7 | 0 / 0 | — | 0 / 0 | 5 / 6 | 7 / 7 | 0 / 0 | 0 / 0 |
| segmentation test, OAI (12) | 1 / 2 | 1 / 1 | 0 / 0 | 1 / 1 | 0 / 0 | — | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| primary longitudinal set, progressors (146) | 146 / 146 | 146 / 146 | 0 / 5 | 9 / 11 | 5 / 6 | 0 / 0 | — | 0 / 5 | 9 / 11 | 0 / 0 |
| primary longitudinal set, stable knees (148) | 148 / 148 | 0 / 5 | 148 / 148 | 5 / 7 | 7 / 7 | 0 / 0 | 0 / 5 | — | 5 / 7 | 0 / 0 |
| thickness maps (49) | 17 / 21 | 9 / 11 | 5 / 7 | 49 / 49 | 0 / 0 | 0 / 0 | 9 / 11 | 5 / 7 | — | 0 / 0 |
| interpolation validation, public segmentations (25) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — |

## 4. Knees to list

- progressors after quality control (151), participant in the segmentation dataset: 5 — P024_RIGHT (same knee: train), P117_RIGHT (other knee: train), P073_LEFT (same knee: test), P145_RIGHT (same knee: train), P325_RIGHT (same knee: val)
- stable knees after quality control (149), participant in the segmentation dataset: 1 — P024_LEFT (other knee: train)
- same-visit pairs (61), participant in the segmentation dataset: 12 — P372_RIGHT (same knee: train), P342_RIGHT (same knee: train), P371_RIGHT (same knee: train), P375_RIGHT (same knee: train), P339_RIGHT (same knee: train), P335_RIGHT (same knee: train), P073_LEFT (same knee: test), P329_RIGHT (same knee: val), P385_RIGHT (same knee: val), P145_RIGHT (same knee: train), P351_RIGHT (same knee: train), P356_RIGHT (same knee: train)
- thickness-definition check (35), participant in the segmentation dataset: 0 — 

## 5. Set sizes under each exclusion (progressors / stable)

- after quality control, one knee per participant within each arm: 151 / 149
- primary longitudinal set: 146 / 148
- without segmentation-dataset participants: 146 / 148
- without network-training participants (either stage): 88 / 100
- without both: 87 / 100
