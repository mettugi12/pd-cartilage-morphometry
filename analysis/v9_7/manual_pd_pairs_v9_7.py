"""v9.7 — manual PD/IW labels against manual DESS labels in the same knees (the 12 same-visit knees that
have both), measured with the unchanged v9.7 pipeline.

Question: is the PD/IW thickness deficit produced by the segmentation model, or is it already present when
a reader draws the cartilage on the PD/IW image? Three label sources per knee, one code path:
  man   manual PD/IW label of the segmentation dataset (IW_GT; 3-mm sections, shape-based interpolation)
  auto  automated PD/IW segmentation of the same scan (nnU-Net; shape-based interpolation) — the study's measurement
  dess  in-house manual DESS label of the same knee at the same visit (0.7-mm sections)
The 12 knees are the same-visit pairs whose PD/IW scan carries a manual label (affine-matched to the pair image).
They are scans of the segmentation dataset, so `auto` is not independent of training in most of them; the
`man` − `dess` comparison involves no model.

Two read-outs, both identical to the 61-pair analysis (cross_sectional_61_v9_5.py, aggregate_cs61_maps_v9_5.py):
 A. reference-matched regions of each knee (cMF, cLF, MT, LT; total bone area; shortest-distance thickness)
 B. regions on the population template (trochlea, cMF, pMF, cLF, pLF, MT, LT) after PD→DESS articular ICP

Same-pipeline checks (one pipeline, one machine): `auto` and `dess` are recomputed here and compared with the
values of the 61-pair run (v9.5/results/r2_sdf_cs61_regional.csv; E:/.../cs61_maps/r2_sdf); the DESS template
thickness, which cannot depend on the PD/IW label, must be reproduced.

Outputs: ../results/v9_7_manual_pd_pairs.{csv,md};  E:/KneeMR/Studies/PD-vs-DESS/v9.7/manualpd_maps/<pid>_<side>_<bone>.npz
Usage:   python manual_pd_pairs_v9_7.py [--n_run N] [--dry_run] [--summary_only]      (resumable)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
STUDY = HERE.parent.parent
REPOS = STUDY.parent.parent / "Repos"
REPO = str(REPOS / "cartilage-morphometry")
V95 = STUDY / "v9.5"
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
PAIRS = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii")
MAPS_AUTO = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps/r2_sdf")
MAPS_MAN = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.7/manualpd_maps")
TPL = Path(r"E:/KneeMR/Datasets/Bone-Atlas")
REGS = ["cMF", "cLF", "MT", "LT"]
TREGS = ["trochlea", "cMF", "pMF", "cLF", "pLF", "MT", "LT"]
OUT = RES / "v9_7_manual_pd_pairs.csv"


def find_cases():
    """Same-visit pairs whose PD/IW scan has a manual label on the identical grid."""
    cases = []
    for f in sorted(os.listdir(IW_GT)):
        m = re.match(r"(\d{7})_IW_TSE_(LEFT|RIGHT)\.nii\.gz$", f)
        if not m:
            continue
        pid, side = int(m.group(1)), m.group(2)
        auto = PAIRS / "PD_inference" / f"{pid}_IW_TSE_{side}.nii.gz"
        dess = list((PAIRS / "DESS_label").glob(f"{pid}_3D_DESS_{side}*.nii.gz"))
        if not auto.exists() or not dess:
            continue
        g, p = nib.load(IW_GT / f), nib.load(auto)
        if g.shape == p.shape and np.allclose(g.affine, p.affine, atol=1e-2):
            cases.append((pid, side, IW_GT / f, auto, dess[0]))
    return cases


def seg_split_of():
    sys.path.insert(0, str(REPOS / "knee-mr-seg" / "training"))
    import create_splits as cs
    si = cs.load_split_info()

    def f(pid, side):
        i = f"{pid}_{side.capitalize()}"
        return "train" if i in si["train"] else "val" if i in si["val"] else "test"
    return f


def template_labels():
    import pyvista as pv
    from cartilage_morphometry.subregions import (LBL_CLF_REGION, LBL_CMF_REGION, LBL_LAT, LBL_MED, LBL_NOTCH_PRE, LBL_PLF_REGION,
                                                  LBL_PMF_REGION, compute_femur_eckstein_apsplit_subregions,
                                                  compute_tibia_template_subregions)
    fe = pv.read(str(TPL / "femur_template_full_with_subch.vtk")); ti = pv.read(str(TPL / "tibia_template_full_with_subch.vtk"))
    S = compute_femur_eckstein_apsplit_subregions(fe, fraction=0.75); T = compute_tibia_template_subregions(ti)
    return {"femur": {"trochlea": S.region == LBL_NOTCH_PRE, "cMF": S.region == LBL_CMF_REGION, "pMF": S.region == LBL_PMF_REGION,
                      "cLF": S.region == LBL_CLF_REGION, "pLF": S.region == LBL_PLF_REGION},
            "tibia": {"MT": T.region == LBL_MED, "LT": T.region == LBL_LAT}}


def run(a):
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    sys.path.insert(0, str(V95 / "analysis"))
    import r2_interp_densify
    r2_interp_densify.install("sdf")
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm

    cfg = PipelineConfig()
    cfg.thickness_method = "mindist_3d"
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True

    cases = find_cases()
    split = seg_split_of()
    print(f"[manual-pd] {len(cases)} same-visit knees with a manual PD/IW label on the pair grid", flush=True)
    if a.n_run:
        cases = cases[: a.n_run]
    rows, done = [], set()
    if OUT.exists() and not a.dry_run:
        prev = pd.read_csv(OUT); rows = prev.to_dict("records"); done = set(zip(prev.pid, prev.side))
    if not a.dry_run:
        MAPS_MAN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (pid, side, man, auto, dess) in enumerate(cases, 1):
        if (pid, side) in done:
            continue
        rec = {"pid": pid, "side": side, "seg_split": split(pid, side)}
        try:
            # A. reference-matched regions, three label sources through the same call as the 61-pair run
            for mod, path in (("man", man), ("auto", auto), ("dess", dess)):
                for bone in ("femur", "tibia"):
                    ctx = sm._dess_labels_11class() if mod == "dess" else sm.contextlib.nullcontext()
                    with ctx:
                        r = sm.process_long_baseline_grid(path, path, side, bone, cfg, pd_is_dess_equivalent=(mod == "dess"))
                    for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                        rec[f"{mod}_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
                _pipeline.clear_recon_cache()
            # B. template maps with the manual PD/IW label as the PD arm
            for bone in ("femur", "tibia"):
                f_out = MAPS_MAN / f"{pid}_{side}_{bone}.npz"
                if f_out.exists():
                    continue
                rm = sm.process_pair_shared_mesh(man, dess, side, bone, cfg, dess_is_11class=True)
                q = rm["pair_quality"]
                rec[f"map_{bone}_assd_mm"] = q["bone_assd_after_mm"]
                if not a.dry_run:
                    np.savez_compressed(f_out, pd=rm["pd_template_thickness"].astype(np.float32),
                                        dess=rm["dess_template_thickness"].astype(np.float32),
                                        assd_after=q["bone_assd_after_mm"], rot_deg=q["pd2dess_rot_deg"], trans_mm=q["pd2dess_trans_mm"])
                elif bone == "femur":
                    z = np.load(MAPS_AUTO / f"{pid}_{side}_{bone}.npz")
                    d_new, d_old = rm["dess_template_thickness"].astype(np.float32), z["dess"]
                    both = np.isfinite(d_new) & np.isfinite(d_old)
                    print(f"  [dry_run] DESS template thickness vs 61-pair run: max |diff| {np.abs(d_new - d_old)[both].max():.2e} mm, "
                          f"NaN pattern equal: {np.array_equal(np.isfinite(d_new), np.isfinite(d_old))}")
            _pipeline.clear_recon_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {pid}_{side}: {type(e).__name__}: {e}", flush=True); _pipeline.clear_recon_cache(); continue
        rows.append(rec)
        print(f"  [{i}/{len(cases)}] {pid}_{side} ({rec['seg_split']}): cMF man {rec['man_cMF']:.2f} auto {rec['auto_cMF']:.2f} dess {rec['dess_cMF']:.2f} | "
              f"MT man {rec['man_MT']:.2f} auto {rec['auto_MT']:.2f} dess {rec['dess_MT']:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if a.dry_run:
            print("[dry_run]", rec); return None
        pd.DataFrame(rows).to_csv(OUT, index=False)
    return pd.DataFrame(rows)


def pstat(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    t = stats.ttest_1samp(d, 0.0).pvalue
    w = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
    return dict(n=len(d), mean=d.mean(), sd=d.std(ddof=1), neg=int((d < 0).sum()), p_t=t, p_w=w)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def summarize(df, a):
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    L = ["# v9.7 — manual PD/IW label versus manual DESS label in the same knees", "",
         f"{len(df)} same-visit knees (48-month visit) whose PD/IW scan has a manual label in the segmentation dataset "
         f"(segmentation split: " + ", ".join(f"{k} {v}" for k, v in df.seg_split.value_counts().items()) + "). "
         "Pipeline as in the 61-pair analysis: shape-based interpolation of the PD/IW label volume, shortest-distance thickness "
         "(`mindist_3d`), cartilage-morphometry 8000991. Values mm; differences are per knee, mean ± SD; P from the paired t test "
         "(Wilcoxon signed-rank in brackets). The automated segmentation is not independent of training in these knees; "
         "the manual PD/IW − manual DESS comparison involves no model.", ""]

    # ---- same-pipeline checks against the 61-pair run
    ref = pd.read_csv(V95 / "results" / "r2_sdf_cs61_regional.csv").set_index(["pid", "side"])
    j = df.set_index(["pid", "side"]).join(ref[[f"{m}_{r}" for m in ("pd", "dess") for r in REGS]].add_suffix("_ref"), how="left")
    da = max(float(np.nanmax(np.abs(j[f"auto_{r}"] - j[f"pd_{r}_ref"]))) for r in REGS)
    dd = max(float(np.nanmax(np.abs(j[f"dess_{r}"] - j[f"dess_{r}_ref"]))) for r in REGS)
    L += ["## Same-pipeline check", "",
          f"- Regional values recomputed here against the 61-pair run (`r2_sdf_cs61_regional.csv`), largest absolute difference over "
          f"{len(df)} knees × 4 regions: automated PD/IW {da:.2e} mm, DESS label {dd:.2e} mm."]

    # ---- A. reference-matched regions
    for m in ("man", "auto", "dess"):
        df[f"{m}_MFTC"] = df[f"{m}_cMF"] + df[f"{m}_MT"]; df[f"{m}_LFTC"] = df[f"{m}_cLF"] + df[f"{m}_LT"]
    A = ["## A. Reference-matched regions of each knee", "",
         "| Region | DESS label | manual PD/IW | automated PD/IW | manual PD/IW − DESS | knees thinner | P | automated PD/IW − DESS | P | automated − manual PD/IW | P |",
         "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    rowsA = {}
    for r in ("MFTC", "cMF", "MT", "LFTC", "cLF", "LT"):
        s1, s2, s3 = pstat(df[f"man_{r}"] - df[f"dess_{r}"]), pstat(df[f"auto_{r}"] - df[f"dess_{r}"]), pstat(df[f"auto_{r}"] - df[f"man_{r}"])
        rowsA[r] = (s1, s2, s3)
        A.append(f"| {r} | {df[f'dess_{r}'].mean():.2f} ± {df[f'dess_{r}'].std(ddof=1):.2f} | {df[f'man_{r}'].mean():.2f} ± {df[f'man_{r}'].std(ddof=1):.2f} | "
                 f"{df[f'auto_{r}'].mean():.2f} ± {df[f'auto_{r}'].std(ddof=1):.2f} | {s1['mean']:+.2f} ± {s1['sd']:.2f} | {s1['neg']}/{s1['n']} | "
                 f"{fmt_p(s1['p_t'])} ({fmt_p(s1['p_w'])}) | {s2['mean']:+.2f} ± {s2['sd']:.2f} | {fmt_p(s2['p_t'])} ({fmt_p(s2['p_w'])}) | "
                 f"{s3['mean']:+.2f} ± {s3['sd']:.2f} | {fmt_p(s3['p_t'])} ({fmt_p(s3['p_w'])}) |")

    # ---- B. template regions
    lab = template_labels()
    per = {(m, r): [] for m in ("man", "auto", "dess") for r in TREGS}
    dess_repro, n_maps = [], 0
    for k in df.itertuples():
        for bone in ("femur", "tibia"):
            fm, fa = MAPS_MAN / f"{k.pid}_{k.side}_{bone}.npz", MAPS_AUTO / f"{k.pid}_{k.side}_{bone}.npz"
            if not (fm.exists() and fa.exists()):
                for r in lab[bone]:
                    for m in ("man", "auto", "dess"):
                        per[(m, r)].append(np.nan)
                continue
            zm, za = np.load(fm), np.load(fa); n_maps += 1
            man, dess, auto, dess_a = zm["pd"].astype(float), zm["dess"].astype(float), za["pd"].astype(float), za["dess"].astype(float)
            both = np.isfinite(dess) & np.isfinite(dess_a)
            dess_repro.append((float(np.abs(dess - dess_a)[both].max()) if both.any() else np.nan, bool(np.array_equal(np.isfinite(dess), np.isfinite(dess_a)))))
            ok = np.isfinite(man) & np.isfinite(auto) & np.isfinite(dess)       # the same vertices for the three sources
            for r, mask in lab[bone].items():
                kk = mask & ok
                for m, v in (("man", man), ("auto", auto), ("dess", dess)):
                    per[(m, r)].append(float(v[kk].mean()) if kk.sum() else np.nan)
    for (m, r), v in per.items():
        df[f"tpl_{m}_{r}"] = v
    if dess_repro:
        L.append(f"- DESS template thickness of the manual-label run against the 61-pair run ({n_maps} bone maps): largest absolute "
                 f"difference {np.nanmax([d for d, _ in dess_repro]):.2e} mm; identical set of valid vertices in {sum(e for _, e in dess_repro)} of {n_maps}.")
    L.append("")
    B = ["## B. Regions on the population template", "",
         "Per-knee regional means over the template vertices that carry a value from all three sources.", "",
         "| Region | DESS label | manual PD/IW | automated PD/IW | manual PD/IW − DESS | ratio | knees thinner | P | automated PD/IW − DESS | ratio | P | automated − manual PD/IW | P |",
         "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in TREGS:
        d, m_, a_ = df[f"tpl_dess_{r}"], df[f"tpl_man_{r}"], df[f"tpl_auto_{r}"]
        s1, s2, s3 = pstat(m_ - d), pstat(a_ - d), pstat(a_ - m_)
        B.append(f"| {r} | {d.mean():.2f} ± {d.std(ddof=1):.2f} | {m_.mean():.2f} ± {m_.std(ddof=1):.2f} | {a_.mean():.2f} ± {a_.std(ddof=1):.2f} | "
                 f"{s1['mean']:+.2f} ± {s1['sd']:.2f} | {m_.mean() / d.mean():.2f} | {s1['neg']}/{s1['n']} | {fmt_p(s1['p_t'])} ({fmt_p(s1['p_w'])}) | "
                 f"{s2['mean']:+.2f} ± {s2['sd']:.2f} | {a_.mean() / d.mean():.2f} | {fmt_p(s2['p_t'])} ({fmt_p(s2['p_w'])}) | "
                 f"{s3['mean']:+.2f} ± {s3['sd']:.2f} | {fmt_p(s3['p_t'])} ({fmt_p(s3['p_w'])}) |")
    text = "\n".join(L + A + [""] + B) + "\n"
    print(text)
    if a.dry_run:
        print("[dry_run] nothing written"); return
    (RES / "v9_7_manual_pd_pairs.md").write_text(text, encoding="utf-8")
    df.to_csv(OUT, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summary_only", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(OUT) if a.summary_only else run(a)
    if df is not None and len(df):
        summarize(df, a)


if __name__ == "__main__":
    main()
