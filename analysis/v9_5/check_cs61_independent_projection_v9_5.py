"""v9.4 — does the shared-mesh template map inflate the PD − DESS difference?

On the template the PD thickness is IDW-sampled onto the DESS bone surface after a rigid ICP (residual ASSD ~1 mm), so
part of the map difference could be cross-modality sampling. Check: project each modality INDEPENDENTLY onto the
template (`process_pair_independent`, each on its own bone, own anchor) and compare the regional template means with
(a) the shared-mesh map and (b) the own-bone baseline-grid regional values, on the first N knees.

Output: ../results/v9_4b_cs61_projection_check.{csv,md}
Usage: python check_cs61_independent_projection_v9_4.py [--n_run 8] [--dry_run]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PAIRS = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii")
MAPS = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps/v9_4b")
TPL = Path(r"E:/KneeMR/Datasets/Bone-Atlas")
REPO = r"../../morphometry"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_run", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, REPO)
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm
    from cartilage_morphometry.subregions import (LBL_CLF_REGION, LBL_CMF_REGION, LBL_LAT, LBL_MED,
                                                  compute_femur_eckstein_apsplit_subregions, compute_tibia_template_subregions)
    cfg = PipelineConfig(); cfg.thickness_method = "mindist_3d"
    tf = pv.read(str(TPL / "femur_template_full_with_subch.vtk")); tt = pv.read(str(TPL / "tibia_template_full_with_subch.vtk"))
    S = compute_femur_eckstein_apsplit_subregions(tf, fraction=0.75); T = compute_tibia_template_subregions(tt)
    masks = {"femur": {"cMF": S.region == LBL_CMF_REGION, "cLF": S.region == LBL_CLF_REGION},
             "tibia": {"MT": T.region == LBL_MED, "LT": T.region == LBL_LAT}}
    grid = pd.read_csv(RES / "v9_4b_cs61_regional.csv")
    rows = []
    cases = []
    for f in sorted((PAIRS / "DESS_label").glob("*_3D_DESS_*.nii.gz")):
        m = re.match(r"(\d{7})_3D_DESS_(RIGHT|LEFT)", f.name); pid, side = int(m.group(1)), m.group(2)
        pdf = PAIRS / "PD_inference" / f"{pid}_IW_TSE_{side}.nii.gz"
        if pdf.exists():
            cases.append((pid, side, f, pdf))
    for pid, side, dess, pdf in cases[: a.n_run]:
        rec = {"pid": pid, "side": side}
        for bone in ("femur", "tibia"):
            try:
                ri = sm.process_pair_independent(pdf, dess, side, bone, cfg, dess_is_11class=True)
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {pid}_{side} {bone}: {e}"); continue
            z = np.load(MAPS / f"{pid}_{side}_{bone}.npz")
            for reg, mk in masks[bone].items():
                pi, di = ri["pd_template_thickness"][mk], ri["dess_template_thickness"][mk]
                ps, ds = z["pd"][mk], z["dess"][mk]
                rec[f"ind_pd_{reg}"] = float(np.nanmean(pi)); rec[f"ind_dess_{reg}"] = float(np.nanmean(di))
                rec[f"shared_pd_{reg}"] = float(np.nanmean(ps)); rec[f"shared_dess_{reg}"] = float(np.nanmean(ds))
            _pipeline.clear_recon_cache()
        g = grid[(grid.pid == pid) & (grid.side == side)]
        if len(g):
            for reg in ("cMF", "cLF", "MT", "LT"):
                rec[f"grid_pd_{reg}"] = float(g[f"pd_{reg}"].iloc[0]); rec[f"grid_dess_{reg}"] = float(g[f"dess_{reg}"].iloc[0])
        rows.append(rec); print(f"  {pid}_{side}: " + ", ".join(f"{k}={v:.2f}" for k, v in rec.items() if k.endswith("_cMF")), flush=True)
        if a.dry_run:
            print("[dry_run]", rec); return
    df = pd.DataFrame(rows); df.to_csv(RES / "v9_4b_cs61_projection_check.csv", index=False)
    L = [f"# v9_4b — PD − DESS label by projection method, first {len(df)} of the 61 pairs (mm, mean over knees)", "",
         "| Region | own-bone baseline grid | independent template projection | shared-mesh template map |", "|---|--:|--:|--:|"]
    for reg in ("cMF", "cLF", "MT", "LT"):
        L.append(f"| {reg} | {(df[f'grid_pd_{reg}'] - df[f'grid_dess_{reg}']).mean():+.2f} | {(df[f'ind_pd_{reg}'] - df[f'ind_dess_{reg}']).mean():+.2f} | "
                 f"{(df[f'shared_pd_{reg}'] - df[f'shared_dess_{reg}']).mean():+.2f} |")
    L += ["", "PD alone (mm): " + "; ".join(f"{reg} grid {df[f'grid_pd_{reg}'].mean():.2f} / independent {df[f'ind_pd_{reg}'].mean():.2f} / shared {df[f'shared_pd_{reg}'].mean():.2f}" for reg in ("cMF", "MT")),
          "DESS alone (mm): " + "; ".join(f"{reg} grid {df[f'grid_dess_{reg}'].mean():.2f} / independent {df[f'ind_dess_{reg}'].mean():.2f} / shared {df[f'shared_dess_{reg}'].mean():.2f}" for reg in ("cMF", "MT"))]
    text = "\n".join(L) + "\n"; print(text); (RES / "v9_4b_cs61_projection_check.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
