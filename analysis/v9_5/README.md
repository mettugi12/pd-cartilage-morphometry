# v9.5 analysis — the 61 same-visit pairs (everything else is inherited from `../../v9.4/analysis/`)

Pinned code as in v9.4 (`cartilage-morphometry` `8000991`, strategy `mindist_3d`).

1. `cross_sectional_61_v9_5.py --tag v9_4b` — one pass per knee (~5 min, single process, resumable): baseline-grid regional thickness for
   the in-house DESS label and the automated PD/IW (reference-matched regions, total bone area, shortest distance) joined to the expert
   V06 reading, plus `process_pair_shared_mesh` projection of both onto the population templates →
   `../results/v9_4b_cs61_regional.{csv,md}` and `E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps/v9_4b/<pid>_<side>_<bone>.npz`.
   One hang (knee 28, 2026-10-11) was killed and resumed; 61/61 measured.
2. `aggregate_cs61_maps_v9_5.py --tag v9_4b` → `../results/v9_4b_cs61_maps.{md,json}`, `../manuscript/figures/Figure3_cs61_maps.png`
   (femur from below / tibia from above; since 2026-10-15: PD | DESS label | PD − DESS, separate femur 0–4 / tibia 0–3 mm bars,
   `--dmax 1.8` so no displayed vertex is clipped (femur min −1.74 mm), medial/anterior arrows from the template axes with a
   centroid sign check; views `view_dir(10, 80)`), `_population_<bone>.vtk`. ~2 min; do not read the PNG while it is being written
   (OneDrive/Windows sharing error).
3. `check_cs61_independent_projection_v9_5.py --n_run 8` → `../results/v9_4b_cs61_projection_check.{csv,md}`: independent per-modality
   projection reproduces the shared-mesh map (cMF −0.64 vs −0.68 mm); the gap to the own-bone grid (−0.51) is region weighting
   (template regions = central thick cartilage), not cross-modality sampling.
4. Manuscript: `../manuscript/edit_2026-10-11_v9_5_cross_sectional.py` (one-time, run-level, on a copy of the v9.4 package).
5. `make_cohort_flow_v9_5.py` → `../manuscript/figures/FigureS1_cohort_flow.png` (Supplementary Fig. S1 with the 61-pair branch; counts
   from the v9 QC flags, the v9.4b leak-free CSVs and `v9_4b_cs61_regional.csv`).
6. `fix_figure2_medial_label_v9_5.py` → `../manuscript/figures/Figure2_regions_fixed.png` (Figure 2: the clipped "medial" of the tibial
   triad redrawn on a widened canvas; the view is the 2026-10-04 viewer export).
7. Manuscript feedback round: `../manuscript/edit_2026-10-15_v9_5_feedback.py` (one-time, run-level; see `SciRep_submission_v9_5/CHECKLIST.md`).
8. v9.5.1 concision pass (text only): `../manuscript/edit_2026-10-16_v9_5_1_concision.py` → before/after record
   `../manuscript/edit_2026-10-16_v9_5_1_diff.md`; `make_cohort_flow_v9_5.py` now draws the 61-pair set as two branches and says
   "outcome-independent QC".

Figure 4 (scatter + regression-based Bland–Altman) is produced by `../../v9.4/analysis/make_figure_cross_sectional_scatter_v9_4.py`.
