# v9.7 analysis

`build_v9_7.py` derives every table and figure of the interpolation version: registration QC recomputed on the interpolation run, the
one-knee-per-participant frames, endpoints, the paired network-vs-interpolation comparison, and the v9.4 tables and figures pointed at
`../results` and `../manuscript/figures`.

    python build_v9_7.py --dry_run --n_boot 200     # print QC, endpoints and the paired comparison; write nothing
    python build_v9_7.py                            # everything (about 5 min)
    python build_v9_7.py --steps 2,5,6              # selected steps (step 0 always runs)

The per-knee measurement is not repeated here. It was produced by `../../v9.5/analysis/r2_run_ablation.py --set long --method sdf`
(interpolation in `r2_interp_densify.py`), with `cartilage-morphometry` commit `8000991` and `knee-mr-seg` `d62881e`.

## R2 additions (2026-12-24 to 26)

| Script | Output | What |
|---|---|---|
| `overlap_audit_v9_7.py`, `segdata_visit_check_v9_7.py` | `results/v9_7_overlap_audit.md`, `v9_7_segdata_visit_check.md` | training sets against evaluation sets (2026-12-29: the 25 public segmentations of the interpolation validation added; 0 knees / 0 participants in common with every other set) |
| `seg_test_independent_v9_7.py` | `results/v9_7_seg_test_independent.{md,csv}` | segmentation accuracy on the 38 participant-independent test scans |
| `thickness_cap_v9_7.py` | `results/v9_7_thickness_cap.{md,csv}` | vertices at the 6-mm limit, 40 primary-set knees, interpolation |
| `manual_pd_pairs_v9_7.py` | `results/v9_7_manual_pd_pairs.{md,csv}`; maps `E:/KneeMR/Studies/PD-vs-DESS/v9.7/manualpd_maps/` | 2026-12-28: manual PD/IW label vs automated PD/IW vs manual DESS label in the 12 same-visit knees that have a manual PD/IW label (`IW_GT`); same calls as the 61-pair run, interpolation; recomputed automated and DESS values reproduce `r2_sdf_cs61_regional.csv` (≤ 4e-16 mm). Supplementary Table S8 |
| `sparse_input_heldout_v9_7.py` | `results/v9_7_sparse_input_heldout.{csv,md}` | sparse-input experiment (interpolation vs network) in dense DESS labels outside every evaluation set: 32 in-house, 26 OAI-ZIB unseen by the network |
| `../../v9.5/analysis/r2_dsr_input_dice_fix.py` | `v9.5/results/r2_dsr_input_every4_dice_fixed.{md,csv}` | reconstruction Dice, left-knee alignment corrected |
| `../../v9.5/analysis/aggregate_cs61_maps_v9_5.py --tag r2_sdf --subset segdata --fig_free --fig_dir ../../v9.7/manuscript/figures --out_tag v9_7_r2_sdf` | `results/v9_7_r2_sdf_cs61_maps.{md,json}`, `Figure3_cs61_maps.png` | template thickness maps, 49 and 61 knees (shaded surfaces) |
| `make_study_flow_v9_7.py` | `Figure1_study_flow.{png,pdf}` | flowchart, four panels (segmentation dataset, longitudinal set, same-visit pairs, public segmentations for the interpolation validation); 2026-12-29 redrawn as a plain flow diagram at print size (180 mm, Arial 7 pt), counts computed from the result files; thin rules part the four panels |
| `make_figure2_larger_text_v9_7.py` | `Figure2_regions.png` | Fig. 2: the submitted rendering (v9.5.8 `Figures/Figure2.png`) with its lettering redrawn at 7 pt for a 6.3-in print width (key, orientation triads, scale bars; region tags 5.5 pt bold); rendering pixels unchanged |
| `make_rendering_figure_v9_7.py` | `FigureS1_renderings.png` | three-panel rendering of one same-visit knee (replaces the hand-made screenshot); one scale and one anatomical centre, bones in one colour, cruciate ligaments not drawn |
| `make_figure_seg_examples_v9_7.py` | `FigureS2_segmentation_examples.png` | segmentation examples, independent test scans only; 3 × 3 tiles of one size and scale (73 × 63 mm), row headings with the Dice values, 20-mm scale bar |
| `build_supplement_draft_v9_7.py` | `manuscript/Supplement_R2_draft.md` | supplement text and tables from the result files |
| `../manuscript/build_r2_submission.py` | `manuscript/SciRep_submission_v9_7_R2/` | Word files (clean, marked), response letter, figures |

Grid note: in this pipeline (`cartilage-morphometry` `8000991`) the PD/IW label volume is never resampled to a 0.7-mm isotropic grid.
It stays at 0.357×0.357 mm in plane with 0.75-mm sections after interpolation, and surfaces are extracted with the voxel spacing. The
0.7-mm description in the submitted manuscript came from the older pd2dess pipeline.
