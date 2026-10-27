"""v9.4 — the 61 same-visit PD/IW + DESS pairs (V06) under the SHORTEST-DISTANCE thickness (`mindist_3d`).

Two products per knee, from one pass (the RECON-densified PD masks are cached in memory between them):

 A. Regional (baseline grid, Chondrometrics first-crossing cMF75/cLF75, total subchondral bone area, denuded = 0),
    exactly the v9.4 primary method, for
      dess  in-house 11-class manual DESS label (the labels used to train depth-SR; 43 reviewed + 18 added)
      pd    automated PD/IW segmentation (nnU-Net + depth-SR), the study's measurement
    joined with the expert V06 reading (75 %-definition sagittal projects 66 / 22b / 09B).
    Questions: does the in-house DESS label agree with the expert once the thickness definition matches
    (v9.3 ray cast read it +0.39 cMF / +0.47 MT thicker); PD vs expert; PD vs DESS label (all knees).
 B. Template map: library `process_pair_shared_mesh` (DESS bone = canonical surface, articular rigid ICP of the PD
    bone onto it, IDW to the DESS verts, DESS→template anchor, one IDW remap for both) with the same thickness
    strategy. Per-knee per-template-vertex PD and DESS thickness saved to E:/ for the population difference map
    (`aggregate_cs61_maps_v9_4.py`).

Outputs: ../results/<tag>_cs61_regional.{csv,md};  E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps/<tag>/<pid>_<side>_<bone>.npz
Usage:   python cross_sectional_61_v9_4.py [--tag v9_4b] [--thickness mindist_3d] [--n_run N] [--dry_run] [--no_maps]
         Resumable: knees already in the CSV (and with both map files) are skipped.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PAIRS = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii")
OAI = Path(r"E:/KneeMR/Datasets/OAI/OAICompleteData_ASCII")
POOL = Path(r"E:/KneeMR/Datasets/segmentation_canonical/legacy/DESS_inhouse_110")
MAPS = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps")
REPO = r"../../morphometry"
REGS = ["cMF", "cLF", "MT", "LT"]
QCOL = {"cMF": "BMFMTH", "cLF": "BLFMTH", "MT": "WMTMTH", "LT": "WLTMTH"}


def expert_v06():
    d = pd.read_csv(OAI / "kmri_qcart_eckstein06.txt", sep="|", low_memory=False)
    d.columns = [c.upper() for c in d.columns]
    d["pid"] = d.ID.astype(int); d["side"] = np.where(d.SIDE.astype(str).str.contains("1"), "RIGHT", "LEFT")
    d["prj"] = d.READPRJ.astype(str).str.upper()
    for r, c in QCOL.items():
        d[r] = pd.to_numeric(d[f"V06{c}"], errors="coerce")
    p75 = d[d.prj.isin(["66", "22B", "09B"])].groupby(["pid", "side"])[REGS].mean().add_prefix("eck75_")
    p60 = d[d.prj == "09A"].groupby(["pid", "side"])[REGS].mean().add_prefix("eck60_")
    prj = d.groupby(["pid", "side"]).prj.apply(lambda s: "+".join(sorted(set(s)))).rename("eck_projects")
    return p75.join(p60, how="outer").join(prj, how="outer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v9_4b")
    ap.add_argument("--thickness", default="mindist_3d")
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_maps", action="store_true", help="regional only (skip the template projection)")
    a = ap.parse_args()
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm

    cfg = PipelineConfig()
    cfg.thickness_method = a.thickness
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True

    ex = expert_v06()
    pool = {int(re.search(r"(9\d{6})", str(f)).group(1)) for f in POOL.glob("*/segmentations_filtered/*.nii.gz")}
    cases = []
    for f in sorted((PAIRS / "DESS_label").glob("*_3D_DESS_*.nii.gz")):
        m = re.match(r"(\d{7})_3D_DESS_(RIGHT|LEFT)", f.name)
        pid, side = int(m.group(1)), m.group(2)
        pdf = PAIRS / "PD_inference" / f"{pid}_IW_TSE_{side}.nii.gz"
        if pdf.exists():
            cases.append((pid, side, f, pdf))
    cases.sort(key=lambda c: (c[:2] not in ex.index, c[0]))   # knees with an expert reading first
    if a.n_run:
        cases = cases[: a.n_run]
    out_csv = RES / f"{a.tag}_cs61_regional.csv"
    map_dir = MAPS / a.tag
    rows, done = [], set()
    if out_csv.exists() and not a.dry_run:
        prev = pd.read_csv(out_csv); rows = prev.to_dict("records"); done = set(zip(prev.pid, prev.side))
    print(f"[cs61 {a.tag}] {len(cases)} knees ({sum(c[:2] in ex.index for c in cases)} with an expert V06 reading); "
          f"thickness={a.thickness}; {len(done)} already done", flush=True)
    t0 = time.time()
    for i, (pid, side, dess, pdf) in enumerate(cases, 1):
        maps_ok = a.no_maps or all((map_dir / f"{pid}_{side}_{b}.npz").exists() for b in ("femur", "tibia"))
        if (pid, side) in done and maps_ok:
            continue
        rec = {"pid": pid, "side": side, "in_pool": pid in pool}
        try:
            if (pid, side) not in done:
                for mod, path in (("dess", dess), ("pd", pdf)):
                    for bone in ("femur", "tibia"):
                        ctx = sm._dess_labels_11class() if mod == "dess" else sm.contextlib.nullcontext()
                        with ctx:
                            r = sm.process_long_baseline_grid(path, path, side, bone, cfg, pd_is_dess_equivalent=(mod == "dess"))
                        for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                            rec[f"{mod}_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
                        si = r.get("symmetric_info", {})
                        rec[f"{mod}_{bone}_den00"] = si.get("n_den00", np.nan) / max(si.get("n_kept", 1) or 1, 1)
            if not a.no_maps:
                map_dir.mkdir(parents=True, exist_ok=True)
                for bone in ("femur", "tibia"):
                    f_out = map_dir / f"{pid}_{side}_{bone}.npz"
                    if f_out.exists():
                        continue
                    rm = sm.process_pair_shared_mesh(pdf, dess, side, bone, cfg, dess_is_11class=True)
                    q = rm["pair_quality"]
                    rec[f"map_{bone}_assd_mm"] = q["bone_assd_after_mm"]; rec[f"map_{bone}_rot_deg"] = q["pd2dess_rot_deg"]
                    if not a.dry_run:
                        np.savez_compressed(f_out, pd=rm["pd_template_thickness"].astype(np.float32),
                                            dess=rm["dess_template_thickness"].astype(np.float32),
                                            assd_after=q["bone_assd_after_mm"], rot_deg=q["pd2dess_rot_deg"],
                                            trans_mm=q["pd2dess_trans_mm"])
            _pipeline.clear_recon_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {pid}_{side}: {type(e).__name__}: {e}", flush=True); _pipeline.clear_recon_cache(); continue
        if (pid, side) in ex.index:
            rec.update(ex.loc[(pid, side)].to_dict())
        if (pid, side) in done:   # maps added to an existing regional row
            k = next(j for j, r_ in enumerate(rows) if (r_["pid"], r_["side"]) == (pid, side))
            rows[k].update({kk: vv for kk, vv in rec.items() if kk.startswith("map_")})
        else:
            rows.append(rec)
        print(f"  [{i}/{len(cases)}] {pid}_{side}: cMF dess {rec.get('dess_cMF', np.nan):.2f} pd {rec.get('pd_cMF', np.nan):.2f} "
              f"expert {rec.get('eck75_cMF', np.nan):.2f} | MT dess {rec.get('dess_MT', np.nan):.2f} pd {rec.get('pd_MT', np.nan):.2f} "
              f"expert {rec.get('eck75_MT', np.nan):.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if a.dry_run:
            print("[dry_run]", rec); return
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    summarize(pd.DataFrame(rows), a.tag, a.thickness)


def ba(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x, float)[m], np.asarray(y, float)[m]
    d = x - y
    if len(d) < 3:
        return None
    ccc = 2 * np.cov(x, y)[0, 1] / (x.var(ddof=1) + y.var(ddof=1) + (x.mean() - y.mean()) ** 2)
    return dict(n=len(d), a=x.mean(), b=y.mean(), bias=d.mean(), sd=d.std(ddof=1), r=np.corrcoef(x, y)[0, 1], ccc=ccc)


def summarize(df, tag, thickness):
    for mod in ("dess", "pd"):
        df[f"{mod}_MFTC"] = df[f"{mod}_cMF"] + df[f"{mod}_MT"]; df[f"{mod}_LFTC"] = df[f"{mod}_cLF"] + df[f"{mod}_LT"]
    for p in ("eck75", "eck60"):
        if f"{p}_cMF" in df:
            df[f"{p}_MFTC"] = df[f"{p}_cMF"] + df[f"{p}_MT"]; df[f"{p}_LFTC"] = df[f"{p}_cLF"] + df[f"{p}_LT"]
    L = [f"# {tag} — 61 cross-sectional pairs (V06), thickness `{thickness}`: in-house DESS labels and automated PD/IW vs the expert reference", "",
         f"{len(df)} knees measured with the v9.4 regional method (first-crossing cMF75/cLF75, total subchondral bone area, `{thickness}`). "
         f"Expert = 75 %-definition sagittal projects (66/22b/09B) at V06; available for {df.eck75_cMF.notna().sum()} knees. "
         f"{int(df.in_pool.sum())} knees are depth-SR training-pool participants. Values mm; bias = first − second.", ""]
    blocks = (("In-house DESS label vs expert", "dess", "eck75", None), ("Automated PD/IW vs expert", "pd", "eck75", None),
              ("Automated PD/IW vs in-house DESS label (all knees)", "pd", "dess", None),
              ("Automated PD/IW vs in-house DESS label (knees NOT in the depth-SR training pool)", "pd", "dess", ~df.in_pool))
    for title, a_, b_, sub in blocks:
        g = df if sub is None else df[sub]
        L += [f"## {title}", "", "| Region | n | first | second | bias ± SD | 95% LoA | r | CCC |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
        for reg in ("MFTC", "cMF", "MT", "LFTC", "cLF", "LT"):
            s = ba(g[f"{a_}_{reg}"], g[f"{b_}_{reg}"])
            if s:
                L.append(f"| {reg} | {s['n']} | {s['a']:.2f} | {s['b']:.2f} | {s['bias']:+.2f} ± {s['sd']:.2f} | "
                         f"{s['bias'] - 1.96 * s['sd']:+.2f}, {s['bias'] + 1.96 * s['sd']:+.2f} | {s['r']:.2f} | {s['ccc']:.2f} |")
        L.append("")
    for sub, lab in ((df.in_pool, "in depth-SR training pool"), (~df.in_pool, "not in pool")):
        g = df[sub]
        s1, s2 = ba(g.dess_cMF, g.eck75_cMF), ba(g.dess_MT, g.eck75_MT)
        if s1 and s2:
            L.append(f"- DESS label − expert, {lab}: cMF {s1['bias']:+.2f} (n={s1['n']}), MT {s2['bias']:+.2f}")
    # thickness dependence of the DESS-label and PD differences vs expert (tertiles of expert cMF)
    g = df[df.eck75_cMF.notna()]
    if len(g) >= 9:
        q1, q2 = g.eck75_cMF.quantile([1 / 3, 2 / 3])
        for mod in ("dess", "pd"):
            tb = [float((g[f"{mod}_cMF"] - g.eck75_cMF)[k].mean()) for k in (g.eck75_cMF <= q1, (g.eck75_cMF > q1) & (g.eck75_cMF <= q2), g.eck75_cMF > q2)]
            L.append(f"- {mod} − expert cMF by tertile of expert cMF: " + ", ".join(f"{t:+.2f}" for t in tb))
    L.append(f"- Median denuded fraction (DESS label / PD): femur {df.dess_femur_den00.median():.3f} / {df.pd_femur_den00.median():.3f}; "
             f"tibia {df.dess_tibia_den00.median():.3f} / {df.pd_tibia_den00.median():.3f}")
    if "map_femur_assd_mm" in df:
        L.append(f"- Template-map PD→DESS bone ICP: ASSD femur median {df.map_femur_assd_mm.median():.2f} mm, tibia {df.map_tibia_assd_mm.median():.2f} mm; "
                 f"rotation femur {df.map_femur_rot_deg.median():.1f}°, tibia {df.map_tibia_rot_deg.median():.1f}°")
    text = "\n".join(L) + "\n"
    print(text)
    (RES / f"{tag}_cs61_regional.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
