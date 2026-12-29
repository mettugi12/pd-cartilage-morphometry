# v9.7 — interpolation validated on thick and thin sections (held-out dense DESS label volumes)

Thick sections (cond slab5: majority of the five 0.7-mm sections centred on every fourth section; bone and bone+cartilage voted separately, no ties): Modal, 2026-12-29,
`modal_sparse_input_heldout_v9_7.py --cond slab5` (T4, 58 knees, 0 skipped). Thin sections (cond every4): local run of 2026-12-28.
Label source: public = OAI-ZIB manual segmentations outside every evaluation set and outside the network's pool (reported in the paper);
in-house = `inhouse_not_revised` volumes, model-generated and not reviewed slice by slice (not reported in the paper; response to R2.2 only).
Set aside: 1 public volume with undefined central medial femur in the dense label.

## Route equivalence (every4, 8 knees repeated on Modal against the local run)

| Quantity | largest absolute difference |
|---|--:|
| dense label thickness (mm) | 0.0000 |
| interpolation thickness (mm) | 0.0000 |
| network thickness (mm) | 0.0158 |
| interpolation Dice | 0.0000 |
| network Dice | 0.0001 |

## slab5 (thick sections), Modal

Thickness of the filled-in volume minus the dense label (mm, mean ± SD) and Dice against the dense label.

| Labels | Method | n | cMF | cLF | MT | LT | Dice femoral cartilage | Dice tibial cartilage |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| public manual | shape-based interpolation | 25 | -0.08 ± 0.07 | -0.09 ± 0.07 | -0.05 ± 0.02 | -0.04 ± 0.04 | 0.941 ± 0.011 | 0.930 ± 0.012 |
| public manual | network | 25 | -0.03 ± 0.04 | -0.08 ± 0.08 | -0.13 ± 0.10 | -0.11 ± 0.12 | 0.897 ± 0.012 | 0.838 ± 0.038 |
| in-house, not reviewed | shape-based interpolation | 32 | -0.08 ± 0.04 | -0.06 ± 0.05 | -0.06 ± 0.03 | -0.06 ± 0.03 | 0.930 ± 0.018 | 0.933 ± 0.018 |
| in-house, not reviewed | network | 32 | -0.05 ± 0.04 | -0.05 ± 0.05 | -0.14 ± 0.11 | -0.06 ± 0.08 | 0.883 ± 0.017 | 0.844 ± 0.046 |
| all | shape-based interpolation | 57 | -0.08 ± 0.05 | -0.07 ± 0.06 | -0.06 ± 0.03 | -0.06 ± 0.04 | 0.935 ± 0.016 | 0.932 ± 0.015 |
| all | network | 57 | -0.04 ± 0.04 | -0.06 ± 0.06 | -0.14 ± 0.10 | -0.08 ± 0.10 | 0.889 ± 0.017 | 0.841 ± 0.042 |

Interpolation Dice higher than the network: femoral 57/57, tibial 57/57.

## every4 (thin sections), local

Thickness of the filled-in volume minus the dense label (mm, mean ± SD) and Dice against the dense label.

| Labels | Method | n | cMF | cLF | MT | LT | Dice femoral cartilage | Dice tibial cartilage |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| public manual | shape-based interpolation | 25 | -0.09 ± 0.08 | -0.08 ± 0.07 | -0.03 ± 0.03 | -0.04 ± 0.04 | 0.941 ± 0.011 | 0.931 ± 0.012 |
| public manual | network | 25 | -0.03 ± 0.03 | -0.08 ± 0.08 | -0.12 ± 0.10 | -0.10 ± 0.11 | 0.897 ± 0.012 | 0.837 ± 0.038 |
| in-house, not reviewed | shape-based interpolation | 32 | -0.07 ± 0.04 | -0.06 ± 0.05 | -0.05 ± 0.03 | -0.05 ± 0.03 | 0.931 ± 0.019 | 0.935 ± 0.019 |
| in-house, not reviewed | network | 32 | -0.05 ± 0.04 | -0.06 ± 0.05 | -0.15 ± 0.12 | -0.06 ± 0.08 | 0.884 ± 0.017 | 0.842 ± 0.046 |
| all | shape-based interpolation | 57 | -0.08 ± 0.06 | -0.07 ± 0.06 | -0.04 ± 0.03 | -0.05 ± 0.03 | 0.935 ± 0.017 | 0.933 ± 0.016 |
| all | network | 57 | -0.04 ± 0.04 | -0.07 ± 0.06 | -0.14 ± 0.11 | -0.08 ± 0.09 | 0.890 ± 0.017 | 0.840 ± 0.042 |

Interpolation Dice higher than the network: femoral 57/57, tibial 57/57.

