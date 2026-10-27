"""v9.3 — How much of the ZIB-mask-minus-expert offset is the thickness definition?

zib_mask_vs_expert_v9_3.py found the public OAI-ZIB DESS masks, measured with the study's in-plane surface-normal
ray cast, thicker than the expert (Chondrometrics) reading in the femur. The expert thickness is a 3D distance
between the traced subchondral-bone and cartilage surfaces. This script re-measures the same ZIB masks with a
shortest-3D-distance definition (bone-surface vertex -> nearest point of the articular cartilage surface), keeping
everything else identical (regions, total subchondral bone area, denuded bone = 0), and compares, on the same knees:
  ray   surface-normal in-plane ray cast (results/v9_3_zib_regional.csv)
  min   shortest 3D distance (this script)
  expert

Knees: ZIB knees with an expert V00 75 % reading and KL <= 3, seeded random sample (seed 42).
Output: ../results/v9_3_zib_mindist.csv, ../results/v9_3_zib_mindist.md
With --pd the automated PD/IW prediction of the same knee (E:/KneeMR/Studies/PD-vs-DESS/v9.3/zib_pd_pred) is measured
with both definitions too (knees restricted to those with a verified same-knee prediction) -> v9_3_zib_mindist_pd.{csv,md}.
Usage: python zib_thickness_definition_v9_3.py [--n_run N] [--dry_run] [--summarize_only] [--pd]
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

import zib_mask_vs_expert_v9_3 as z

from pathlib import Path

OUT = "v9_3_zib_mindist"
PD_PRED = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.3/zib_pd_pred")
REG6 = ("MFTC", "cMF", "MT", "LFTC", "cLF", "LT")


def register_min_distance():
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    from cartilage_morphometry import register_thickness

    @register_thickness("min_distance_3d")
    def thickness_min_distance_3d(bone_mesh, bone_mask, cart_mask, spacing, cfg):
        """Bone-surface vertex -> nearest point of the articular (non-bone-side) cartilage surface, 3D, mm."""
        sp = np.asarray(spacing, float)
        pts = np.asarray(bone_mesh.points, float)
        th = np.zeros(len(pts), np.float32)
        if cart_mask.sum() == 0:
            return th
        cs = gaussian_filter(cart_mask.astype(np.float32), 0.8)      # same cartilage smoothing as the ray cast
        v, _, _, _ = marching_cubes(cs, 0.5, spacing=tuple(sp))
        dt_bone = distance_transform_edt(~bone_mask.astype(bool), sampling=sp)
        dt_cart = distance_transform_edt(~cart_mask.astype(bool), sampling=sp)

        def at(vol, p):
            i = np.round(p / sp).astype(int)
            for k in range(3):
                np.clip(i[:, k], 0, vol.shape[k] - 1, out=i[:, k])
            return vol[i[:, 0], i[:, 1], i[:, 2]]

        ac = v[at(dt_bone, v) > 0.4]                                  # drop the bone-side face of the cartilage
        if len(ac) == 0:
            return th
        d, _ = cKDTree(ac).query(pts)
        near = at(dt_cart, pts) <= 0.75                               # vertex under cartilage (bone-cartilage interface)
        th[near] = np.minimum(d[near], 6.0)
        return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_run", type=int, default=40)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--pd", action="store_true")
    ap.add_argument("--shard", default="1/1", help="i/n: run every n-th knee starting at i (parallel processes); summarize with --summarize_only")
    a = ap.parse_args()
    si, sn = (int(x) for x in a.shard.split("/"))
    base = f"{OUT}_pd" if a.pd else OUT
    out_csv = z.RES / (f"{base}.csv" if sn == 1 else f"{base}_s{si}of{sn}.csv")
    read_all = lambda: pd.concat([pd.read_csv(f) for f in sorted(z.RES.glob(f"{base}.csv")) + sorted(z.RES.glob(f"{base}_s*of*.csv"))], ignore_index=True).drop_duplicates("case_id")  # noqa: E731
    ray = z.load_all() if a.pd else pd.read_csv(z.RES / f"{z.OUT}.csv")
    summ = summarize_pd if a.pd else summarize
    if a.summarize_only:
        summ(read_all(), ray); return
    if z.REPO not in sys.path:
        sys.path.insert(0, z.REPO)
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry.validation import shared_mesh as sm
    # register_min_distance()  # prototype, superseded by the library strategy mindist_3d

    cfg = PipelineConfig()
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True
    cfg.thickness_method = "mindist_3d"   # library strategy (bidirectional); the local one-directional prototype above gave v9_3_zib_mindist_proto

    pick = ray[ray.eck75_cMF.notna() & ray.zib_cMF.notna() & (ray.KL <= 3)]
    if a.pd:
        pick = pick[pick.pdseg_cMF.notna() & ~pick.in_pool & ~pick.in_seg_train]
        pick = pick[[(PD_PRED / f"{c}.nii.gz").exists() for c in pick.case_id]]   # verified same-knee prediction on disk
    pick = pick.sample(frac=1, random_state=42).head(a.n_run).iloc[si - 1::sn]
    from cartilage_morphometry import pipeline as _pipeline
    rows, done = [], set()
    if out_csv.exists() and not a.dry_run:
        prev = pd.read_csv(out_csv); rows = prev.to_dict("records"); done = set(prev.case_id)
    print(f"[mindist] {len(pick)} knees")
    t0 = time.time()
    for i, r in enumerate(pick.itertuples(), 1):
        if r.case_id in done:
            continue
        path = z.CANON / "cases" / r.case_id / "DESS_mask.nii.gz"
        rec = {"case_id": r.case_id, "pid": r.pid, "side": r.side, "KL": r.KL}
        try:
            for bone in ("femur", "tibia"):
                g = sm.process_long_baseline_grid(path, path, r.side, bone, cfg, pd_is_dess_equivalent=True)
                for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                    rec[f"min_{reg}"] = g["baseline_grid_regions"][reg]["00m"]
                if a.pd:
                    pp = PD_PRED / f"{r.case_id}.nii.gz"
                    g = sm.process_long_baseline_grid(pp, pp, r.side, bone, cfg)
                    for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                        rec[f"minpd_{reg}"] = g["baseline_grid_regions"][reg]["00m"]
            _pipeline.clear_recon_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {r.case_id}: {type(e).__name__}: {e}"); continue
        rows.append(rec)
        print(f"  [{i}/{len(pick)}] {r.case_id}: cMF min {rec['min_cMF']:.2f} ray {r.zib_cMF:.2f} expert {r.eck75_cMF:.2f} | "
              f"MT min {rec['min_MT']:.2f} ray {r.zib_MT:.2f} expert {r.eck75_MT:.2f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        if a.dry_run:
            print("[dry_run]", rec); return
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    if sn == 1:
        summ(pd.DataFrame(rows), ray)


def summarize_pd(df, ray):
    df = df.merge(ray[["case_id"] + [f"{m}_{r}" for m in ("zib", "pdseg", "eck75") for r in z.REGS]], on="case_id")
    df = df.rename(columns={f"zib_{r}": f"ray_{r}" for r in z.REGS} | {f"pdseg_{r}": f"raypd_{r}" for r in z.REGS})
    for m in ("min", "minpd", "ray", "raypd", "eck75"):
        df[f"{m}_MFTC"] = df[f"{m}_cMF"] + df[f"{m}_MT"]; df[f"{m}_LFTC"] = df[f"{m}_cLF"] + df[f"{m}_LT"]
    L = ["# v9.3 — thickness definition, automated PD/IW vs OAI-ZIB DESS mask vs expert (KL <= 3, independent of all training)", "",
         f"{len(df)} knees. ray = study method (in-plane surface-normal ray cast); min = shortest 3D distance. Values mm; bias = first − second.", ""]
    for title, a_, b_ in (("PD/IW, shortest distance vs expert", "minpd", "eck75"), ("PD/IW, ray cast (study method) vs expert", "raypd", "eck75"),
                          ("ZIB mask, shortest distance vs expert", "min", "eck75"), ("ZIB mask, ray cast vs expert", "ray", "eck75"),
                          ("PD/IW vs ZIB mask, both shortest distance", "minpd", "min"), ("PD/IW vs ZIB mask, both ray cast", "raypd", "ray"),
                          ("PD/IW: shortest distance vs ray cast", "minpd", "raypd")):
        L += [f"## {title}", ""] + z._table(df, a_, b_)
    text = "\n".join(L) + "\n"
    print(text)
    (z.RES / f"{OUT}_pd.md").write_text(text, encoding="utf-8")
    import json
    out = {"n": int(len(df))}
    for key, a_, b_ in (("pd_min_vs_expert", "minpd", "eck75"), ("pd_ray_vs_expert", "raypd", "eck75"), ("zib_min_vs_expert", "min", "eck75"),
                        ("zib_ray_vs_expert", "ray", "eck75"), ("pd_vs_zib_min", "minpd", "min"), ("pd_vs_zib_ray", "raypd", "ray"), ("pd_min_vs_ray", "minpd", "raypd")):
        out[key] = {reg: {k: float(v) for k, v in z.ba(df[f"{a_}_{reg}"], df[f"{b_}_{reg}"]).items()} for reg in REG6}
    (z.RES / f"{OUT}_pd.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def summarize(df, ray):
    df = df.merge(ray[["case_id"] + [c for c in ray.columns if c.startswith(("zib_c", "zib_M", "zib_L", "eck75_"))]], on="case_id")
    df = df.rename(columns={f"zib_{r}": f"ray_{r}" for r in z.REGS})
    for m in ("min", "ray", "eck75"):
        df[f"{m}_MFTC"] = df[f"{m}_cMF"] + df[f"{m}_MT"]; df[f"{m}_LFTC"] = df[f"{m}_cLF"] + df[f"{m}_LT"]
    L = ["# v9.3 — thickness definition on the same OAI-ZIB DESS masks (KL <= 3)", "",
         f"{len(df)} knees. ray = study method (in-plane surface-normal ray cast); min = shortest 3D distance from the bone surface "
         "to the articular cartilage surface. Same regions and total subchondral bone area. Values mm; bias = first − second.", ""]
    for title, a_, b_ in (("Shortest 3D distance vs expert", "min", "eck75"), ("Ray cast vs expert (same knees)", "ray", "eck75"),
                          ("Shortest 3D distance vs ray cast", "min", "ray")):
        L += [f"## {title}", ""] + z._table(df, a_, b_)
    text = "\n".join(L) + "\n"
    print(text)
    (z.RES / f"{OUT}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
