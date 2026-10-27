# pd-cartilage-morphometry

Source code for the analysis pipeline of the manuscript:

> Cartilage Thickness and Its 48-Month Change From Routine Proton-Density
> Fat-Suppressed Knee MRI: Agreement With Expert Dual-Echo Steady-State
> Morphometry (submitted to Scientific Reports).

Fully automated cartilage morphometry from routine sagittal proton-density
fat-suppressed knee MRI: nnU-Net 11-structure segmentation, 4x depth
super-resolution (RECON), surface-based cartilage thickness with a
patient-specific baseline-grid longitudinal projection, label-free
registration quality control, and the statistical analyses reported in the
paper.

## Layout

| Folder | Contents |
|---|---|
| `segmentation/` | `knee_mr_seg` package: nnU-Net inference wrappers, RECON depth super-resolution, atlas post-processing, DICOM/NIfTI I/O; 11/13-class label maps in `configs/` |
| `morphometry/` | `cartilage_morphometry` package: surface extraction, ray-cast thickness, atlas-template and baseline-grid projections, regional statistics; validation harness in `scripts/` |
| `analysis/` | Study analysis scripts: cohort runners, label-free registration QC, discrimination and responsiveness tables, figures; `analysis/v9_3/` … `analysis/v9_5/` = the submitted versions (v9.5 current) |
| `data/` | Per-knee 48-month change values, absolute regional thickness, quality-control flags and held-out segmentation metrics with anonymised participant / knee / case codes (no OAI participant IDs, no hospital identifiers) |

## What is NOT included

- **Trained model weights** (segmentation and super-resolution) and the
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

## License

MIT (see `LICENSE`).
