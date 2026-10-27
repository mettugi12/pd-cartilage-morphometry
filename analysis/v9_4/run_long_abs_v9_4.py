"""v9.4 — Longitudinal rerun with the reference thickness definition (shortest 3D distance, both directions).

Same 344 knees, segmentations, registration, regions (first-crossing cMF75/cLF75), total subchondral bone area and
symmetric follow-up handling as v9.3. ONE change: per-vertex thickness is `mindist_3d` (cartilage-morphometry) —
the average of the shortest distance bone surface -> articular cartilage surface and cartilage surface -> bone
surface, as documented for the expert reference (Chondrometrics ThC…aMe, kMRI_QCart_Eckstein_Descrip §1.4e) —
instead of the in-plane surface-normal ray cast (`raycast_2d`), which reads ~0.35 mm (femur) / ~0.24 mm (tibia)
longer on the same masks (v9.3/results/v9_3_zib_mindist.md).

Output: ../results/v9_4_long_abs.csv = v9.3/results/v9_3_long_abs.csv with every pd_* column and the follow-up
fraction columns replaced by this run (expert eck_* columns unchanged). Per-shard working files
../results/_v9_4_pd_shard<i>of<n>.csv are resumable.

Usage:
  python run_long_abs_v9_4.py [--n_run N] [--dry_run] [--shard i/n] [--thickness mindist_3d]
  python run_long_abs_v9_4.py --finalize        # merge shards -> v9_4_long_abs.csv

One-factor-removed variants of the v9_4b specification (Supplementary Table S7), 2026-10-05:
  --tag v9_4b_gridband --femur_region grid --bones femur --base v9_4b   grid femoral band (tibia taken from v9_4b)
  --tag v9_4b_covered --covered_area --base v9_4b                       cartilage-covered means, both bones
(--base names the long_abs table whose other columns are kept at --finalize; default = v9.3.)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V93 = HERE.parent.parent / "v9.3" / "results" / "v9_3_long_abs.csv"
REPO = r"../../morphometry"
REGIONS = ["cMF", "cLF", "MT", "LT", "aMT", "cMT", "pMT", "aLT", "cLT", "pLT"]
SYM = ["frac_measured", "frac_denuded", "frac_failed", "frac_failed_cells", "frac_denuded_cells"]


def finalize(tag, base_tag=None):
    base = pd.read_csv(RES / f"{base_tag}_long_abs.csv" if base_tag else V93)
    new = pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"_{tag}_pd_shard*.csv"))], ignore_index=True)
    new = new.drop_duplicates(["pid", "side"]).set_index(["pid", "side"])
    out = base.set_index(["pid", "side"])
    missing = out.index.difference(new.index)
    cols = [c for c in new.columns if c in out.columns]
    out = out.loc[out.index.intersection(new.index)].copy()
    out[cols] = new.loc[out.index, cols]
    for comp, (x, y) in (("MFTC", ("cMF", "MT")), ("LFTC", ("cLF", "LT"))):   # femur-only runs: compartments from the merged table
        for k in ("00m", "48m", "d"):
            out[f"pd_{comp}_{k}"] = out[f"pd_{x}_{k}"] + out[f"pd_{y}_{k}"]
    out.reset_index().to_csv(RES / f"{tag}_long_abs.csv", index=False)
    print(f"[finalize] {len(out)} knees -> {RES / f'{tag}_long_abs.csv'}; {len(missing)} v9.3 knees missing: {list(missing)[:10]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--thickness", default="mindist_3d")
    ap.add_argument("--tag", default="v9_4")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--cart_sigma", type=float, default=None, help="mindist_cart_sigma override (voxels); default 0.8")
    ap.add_argument("--femur_region", default="eckstein75", choices=["eckstein75", "grid"])
    ap.add_argument("--covered_area", action="store_true", help="average over cartilage-covered vertices only (long_total_bone_area=False)")
    ap.add_argument("--bones", default="femur,tibia", help="comma list; femur-only runs keep the tibia of --base")
    ap.add_argument("--base", default=None, help="source tag of the table completed at --finalize (default: v9.3)")
    a = ap.parse_args()
    if a.finalize:
        finalize(a.tag, a.base); return
    bones = tuple(a.bones.split(","))
    si, sn = (int(x) for x in a.shard.split("/"))
    out_csv = RES / f"_{a.tag}_pd_shard{si}of{sn}.csv"

    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation.cohorts import load_v33_cohort, DEFAULT_RECON_CACHE_DIR
    from cartilage_morphometry.validation.shared_mesh import process_long_baseline_grid
    if DEFAULT_RECON_CACHE_DIR.exists():
        from cartilage_morphometry.validation.api import _patch_disk_cache_path_unique
        _pipeline.set_recon_disk_cache_dir(DEFAULT_RECON_CACHE_DIR)
        _patch_disk_cache_path_unique()
        print(f"[recon] disk cache (path-unique): {DEFAULT_RECON_CACHE_DIR}")

    cfg = PipelineConfig()
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = a.femur_region; cfg.long_total_bone_area = not a.covered_area
    cfg.thickness_method = a.thickness
    if a.cart_sigma is not None:
        cfg.mindist_cart_sigma = a.cart_sigma

    keep = {(int(r.pid), str(r.side)) for r in pd.read_csv(V93).itertuples()}
    cases = [c for c in load_v33_cohort(progressor_only=False) if (int(c.pid), str(c.side)) in keep]
    cases = cases[si - 1::sn]
    if a.n_run is not None:
        cases = cases[: a.n_run]
    rows, done = [], set()
    if out_csv.exists() and not a.dry_run:
        prev = pd.read_csv(out_csv); rows = prev.to_dict("records"); done = set(zip(prev.pid.astype(int), prev.side))
    print(f"[v9.4] shard {si}/{sn}: {len(cases)} knees, {len(done)} done, thickness={a.thickness}")
    t0 = time.time(); n_new = 0
    for i, c in enumerate(cases, 1):
        if (int(c.pid), str(c.side)) in done:
            continue
        row = {"pid": int(c.pid), "side": c.side}
        try:
            per = {}
            for bone in bones:
                r = process_long_baseline_grid(c.seg_00m_path, c.seg_48m_path, c.side, bone, cfg)
                per.update(r["baseline_grid_regions"])
                for k_ in SYM:
                    row[f"{bone}_{k_}"] = r.get("symmetric_info", {}).get(k_, np.nan)
            for reg in REGIONS:
                if reg not in per and len(bones) < 2:
                    continue                      # region of a bone not run here; kept from --base at --finalize
                for k in ("00m", "48m", "d"):
                    row[f"pd_{reg}_{k}"] = per.get(reg, {}).get(k, np.nan)
            if len(bones) == 2:
                for comp, (x, y) in (("MFTC", ("cMF", "MT")), ("LFTC", ("cLF", "LT"))):
                    for k in ("00m", "48m", "d"):
                        row[f"pd_{comp}_{k}"] = row[f"pd_{x}_{k}"] + row[f"pd_{y}_{k}"]
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {c.pid}_{c.side}: {type(e).__name__}: {e}"); continue
        finally:
            _pipeline.clear_recon_cache()
        rows.append(row); n_new += 1
        print(f"  [{i}/{len(cases)}] {c.pid}_{c.side} {c.cohort[:4]} " + " ".join(
            f"{r_} 00m={row[f'pd_{r_}_00m']:.2f} d={row[f'pd_{r_}_d']:+.3f}" for r_ in ("cMF", "MT", "MFTC") if f"pd_{r_}_d" in row)
              + f" ({(time.time()-t0)/60:.1f} min)", flush=True)
        if a.dry_run:
            print("[dry_run]", row); return
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[ok] {out_csv} ({len(rows)} knees, {n_new} new) in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
