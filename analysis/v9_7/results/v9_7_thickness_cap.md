# v9.7 — the 6-mm thickness limit (shape-based interpolation)

Implementation: `thickness = min(thickness, 6.0 mm)` per bone-surface vertex (capped, not excluded).

Sample: 40 primary-set knees (seed 42), baseline and 48 months.
Knees with any vertex at the limit: 0 of 40.


| Bone | surfaces | vertices under cartilage | at the 6-mm limit | > 5 mm | > 4 mm | surfaces with any vertex at the limit | largest value (mm) | median 99.9th percentile (mm) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| femur | 80 | 2845079 | 0 (0.0000%) | 146 (0.0051%) | 4768 (0.168%) | 0 | 5.26 | 3.38 |
| tibia | 80 | 1073314 | 0 (0.0000%) | 0 (0.0000%) | 2698 (0.251%) | 0 | 4.65 | 3.41 |
| both | 160 | 3918393 | 0 (0.0000%) | 146 (0.0037%) | 7466 (0.191%) | 0 | 5.26 | 3.39 |
