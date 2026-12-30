# pd-cartilage-morphometry

Source code for the analysis pipeline of the manuscript:

> Automated cartilage morphometry from routine proton density weighted knee MRI compared with expert DESS morphometry in the Osteoarthritis Initiative (Scientific Reports, in revision).

Automated cartilage morphometry from routine sagittal proton-density/intermediate-weighted (PD/IW) fat-suppressed knee
MRI: nnU-Net 11-structure segmentation, shape-based interpolation between the acquired sections, surface-based cartilage
thickness with a patient-specific baseline-grid longitudinal projection, registration quality control, and the
statistical analyses and figures reported in the paper. The current version is v9.7 (section "v9.7" below); the earlier
sections describe the versions of earlier submissions and are kept for the record.

## Layout

| Folder | Contents |
|---|---|
| `segmentation/` | `knee_mr_seg` package: nnU-Net inference wrappers, RECON depth super-resolution (not used since v9.7), atlas post-processing, DICOM/NIfTI I/O; 11/13-class label maps in `configs/` |
| `morphometry/` | `cartilage_morphometry` package: surface extraction, ray-cast thickness, atlas-template and baseline-grid projections, regional statistics; validation harness in `scripts/` |
| `analysis/` | Study analysis scripts: cohort runners, label-free registration QC, discrimination and responsiveness tables, figures; `analysis/v9_3/` … `analysis/v9_7/` by manuscript version (v9.7 current) |
| `data/` | Per-knee 48-month change values, absolute regional thickness, quality-control flags and held-out segmentation metrics with anonymised participant / knee / case codes (no OAI participant IDs, no hospital identifiers) |

## What is NOT included

- **Trained model weights** (the segmentation model; the super-resolution network of earlier versions is no longer used) and the
  hospital training cohort derive from clinical data and are excluded. They
  are available from the corresponding author on reasonable request, subject
  to institutional approval and a data-use agreement.
- **Imaging data.** Osteoarthritis Initiative (OAI) images and the expert
  QCart readings are publicly available from the NIMH Data Archive
  (https://nda.nih.gov/oai).

## Requirements

Python >= 3.10; `nnunetv2`, `torch`, `numpy`, `scipy`, `SimpleITK`,
`nibabel`, `scikit-image`, `trimesh`, `matplotlib`. See each subfolder's
`pyproject.toml`.

Analysis scripts reference local data paths (e.g., `E:/...`); adapt them to
your environment. They are provided for transparency and reproducibility of
the reported statistics.

## v9.3 (submitted version)

Measurement definitions matched to the expert reference (`morphometry/cartilage_morphometry/baseline_grid.py`):

- `regional_deltas(..., femur_region="eckstein75")` / `PipelineConfig.long_femur_region`: central femoral regions
  delimited as in the reference, from the trochlear-notch plane up to the first crossing of a plane at 75 % of the
  anterior–posterior notch-to-posterior-end distance (landmarks from `subregions.find_femur_eckstein_landmarks`).
- `regional_deltas(..., total_bone_area=True)` / `PipelineConfig.long_total_bone_area`: thickness averaged over the
  total subchondral bone area of the baseline plate (denuded bone = 0 mm at either visit; failed ray casts excluded
  from both visits), femur and tibia.
- Expert reference restricted to the sagittal-DESS 75 %-definition reading projects, paired within project
  (`analysis/v9_3/build_long_abs_v9_3.py`).

Library defaults are unchanged (legacy grid band, cartilage-covered means). Scripts and aggregate results in
`analysis/v9_3/`; per-knee data in `data/`. Pinned private development commits: `cartilage-morphometry@383d4b2`,
`knee-mr-seg@d62881e`, `knee-mr-pd2dess@6616c9a`.

## v9.5 (submitted version)

Thickness definition matched to the expert reference (`morphometry/cartilage_morphometry/strategies/thickness.py`,
strategy `mindist_3d`): the average of the two shortest three-dimensional distances, bone surface → cartilage surface and
cartilage surface → bone surface, over the cartilage-covered bone surface, censored at 6 mm. The v9.3 region and bone-area
definitions are unchanged. Analyses:

- `analysis/v9_4/` — primary longitudinal and regional-mean comparisons under `mindist_3d` (tag `v9_4b`; 126/134 primary
  set, 150/151 registration-QC set) with the reference-side (`allprj`, `ex22`) and pipeline-side (`gridband`, `covered`)
  variants; aggregate results in `analysis/v9_4/results/`.
- `analysis/v9_5/` — the 61 same-visit PD/IW + DESS pairs: in-house DESS label and automated PD/IW against the expert
  reading over the reference regions, and the per-vertex thickness maps on the population bone templates (Figure 3).
- `analysis/v9_3/zib_thickness_definition_v9_3.py` — the thickness definition checked against the expert reference on 35
  public OAI-ZIB manual DESS segmentations.
- `data/` — per-knee values with anonymised participant (`P###`) and knee (`K###`) codes: `longitudinal_per_knee_v9_4b.csv`
  (344 processed knees; QC and set-membership flags), `same_visit_pairs_61_v9_4b.csv`, `projection_check_8_v9_4b.csv`,
  `zib_thickness_definition_35_v9_3.csv`, and the v9.3 file. Codes are shared across files and with the v9.3 release.

Pinned private development commits: `cartilage-morphometry@8000991`, `knee-mr-seg@d62881e`, `knee-mr-pd2dess@6616c9a`.

## v9.7 (revised version, current)

Between-section step. The PD/IW segmentation (3-mm sections) is brought to 0.75-mm sections by shape-based interpolation
of the segmentation masks (`analysis/v9_5/r2_interp_densify.py`: linear interpolation of signed distance maps, three
sections inserted between each acquired pair). It has no trained parameters and uses no DESS data. The depth
super-resolution network of the earlier versions (`segmentation/knee_mr_seg/recon`) is **not used** in the revised
manuscript; its code stays in the repository for the record. Region, bone-area and thickness definitions are those of
v9.3 and v9.5.

- `analysis/v9_5/r2_run_ablation.py --set long --method sdf` (and `--set cs61`) — the per-knee measurement with
  interpolation; `r2_run_guarded.py` runs it one knee per process.
- `analysis/v9_7/build_v9_7.py` — registration quality control, one knee per participant, the primary longitudinal set
  (146 progressors / 148 stable knees: participants of the segmentation dataset excluded), endpoints, tables and figures;
  it calls the v9.4 scripts in `analysis/v9_4/`.
- `analysis/v9_7/seg_test_independent_v9_7.py` — segmentation accuracy on the 38 participant-independent test scans.
- `analysis/v9_7/overlap_audit_v9_7.py`, `segdata_visit_check_v9_7.py` — every evaluation set against the scans used to
  develop the segmentation model.
- `analysis/v9_5/aggregate_cs61_maps_v9_5.py --tag r2_sdf --subset segdata` — thickness maps on the population bone
  templates in the same-visit pairs (49 knees outside the segmentation dataset, and all 61).
- `analysis/v9_7/manual_pd_pairs_v9_7.py` — manual PD/IW label against manual DESS label in the 12 same-visit knees that
  have both.
- `analysis/v9_7/sparse_input_heldout_v9_7.py`, `modal_sparse_input_heldout_v9_7.py` — validation of the interpolation
  on public manual DESS segmentations (OAI-ZIB) reduced to thin (every fourth section) and thick (3.5 mm at 2.8-mm
  spacing) sections.
- `analysis/v9_7/thickness_cap_v9_7.py`, figure scripts `make_*_v9_7.py`.
- Aggregate results in `analysis/v9_7/results/`.
- `data/` — per-knee values under the participant (`P###`) and knee (`K###`) codes of the earlier releases:
  `longitudinal_per_knee_v9_7.csv` (344 processed knees with quality-control and set-membership flags),
  `same_visit_pairs_61_v9_7.csv`, `manual_pdiw_labels_12_v9_7.csv`, `interpolation_validation_public_26_v9_7.csv`
  (public OAI-ZIB knees, new codes; one knee is set aside because its central medial femoral region is undefined).

Pinned private development commits: `cartilage-morphometry@8000991`, `knee-mr-seg@d62881e`.

v9.7.1 (2026-12-30) replaces the script of Fig. 1, `analysis/v9_7/make_study_flow_v9_7.py`: panel b now starts at the 180
knees per arm of the cohort definition, and panel d shows the 35-knee check of the thickness definition beside the
validation of the interpolation. No result changed.

## License

MIT (see `LICENSE`).
