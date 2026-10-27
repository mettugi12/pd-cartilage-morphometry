# v9.4 analysis — pinned code and chain

| Component | Commit |
|---|---|
| `cartilage-morphometry` (private dev repo, branch `docs/patella-femur-subregion-notes`) | `8000991` (= v9.3 `383d4b2` + `mindist_3d` thickness strategy) |
| Public release `mettugi12/pd-cartilage-morphometry` | v9.4 release pending (placeholder in Code availability); last public = tag `v9.3`, `211cbd0` |
| `knee-mr-seg` / `knee-mr-pd2dess` | `d62881e` / `6616c9a` (unchanged since v9) |

## Chain (tag `v9_4b` = primary)

1. `run_long_abs_v9_4.py --tag v9_4b --shard i/10` ×10, then `--finalize --tag v9_4b` → `results/v9_4b_long_abs.csv` (344 knees; expert columns from v9.3)
2. `make_frames_v9_4.py --source v9_4b` → QC-pass frames; `endpoints_v9_4.py --source v9_4b --frame both` → `v9_4b_endpoints_{leakfree,full}.{json,md}`
3. `cross_sectional_abs_v9_4.py --source v9_4b --figure` → `v9_4b_cross_sectional_abs.{json,md}` (+ thickness-dependence block) and the constant-limits Bland–Altman (`FigureS5_regional_abs_BA.png`, Supplementary Fig. S5 since 2026-10-09; it was Figure 3 before)
3b. `make_figure_cross_sectional_scatter_v9_4.py` → manuscript **Figure 3** (`Figure3_regional_abs_scatter.png` + `.json`): scatter with Passing–Bablok fit over Bland–Altman with regression-based limits (difference on mean), visits pooled
4. `qc_decomposition_v9_4.py --source v9_4b` → Table S2; `make_figures_long_v9_4.py`, `make_figures_v9_4.py` → Figures 4, 5, S2, S4 (`../manuscript/figures/`)
5. Reference-side variants: `make_expert_variants_v9_4.py` → `v9_4b_allprj`, `v9_4bex22` tables, then steps 2–3 with `--source <tag>`
6. Pipeline-side variants (Table S7): `run_guarded_v9_4.py --skip_zib` (memory-guarded queue of `run_long_abs_v9_4.py --tag v9_4b_gridband --femur_region grid --bones femur` and `--tag v9_4b_covered --covered_area`, 12 shards each, two passes, then finalize/frames/endpoints). `run_factorial_v9_4.sh` is the unguarded equivalent — do not run more than ~4 workers on the 15-GB machine.
7. Thickness-definition check on public masks (Table S9): `../../v9.3/analysis/zib_thickness_definition_v9_3.py --pd --n_run 40 --shard 1/1` → `v9.3/results/v9_3_zib_mindist_pd.{csv,md,json}` (35 knees with a verified same-knee PD prediction)
8. Manuscript: `../manuscript/apply_v9_4_edits.py` (one-time migration of the hand-edited v9.3 docx; see `../manuscript/SciRep_submission_v9_4/CHECKLIST.md`), then dated run-level edit scripts `../manuscript/edit_<date>_*.py` (latest: `edit_2026-10-09_figure3_scatter.py`)

Superseded tags `v9_4` (cartilage-only surface, thin cartilage over-read) and `v9_4s04` are kept for the record; never cite them.

## 61 same-visit pairs (added 2026-10-11)

9. `cross_sectional_61_v9_4.py --tag v9_4b` (resumable, ~5 min/knee, single process) → `results/v9_4b_cs61_regional.{csv,md}` (in-house DESS label / automated PD vs expert V06, baseline-grid regional, `mindist_3d`) + per-knee template maps `E:/KneeMR/Studies/PD-vs-DESS/v9.4/cs61_maps/v9_4b/<pid>_<side>_<bone>.npz`
10. `aggregate_cs61_maps_v9_4.py --tag v9_4b` → `results/v9_4b_cs61_maps.{md,json}`, `manuscript/figures/FigureX_cs61_maps.png`, `_population_<bone>.vtk` next to the maps
11. `check_cs61_independent_projection_v9_4.py --n_run 8` → `results/v9_4b_cs61_projection_check.{csv,md}` (shared-mesh map vs independent projection vs own-bone grid)
