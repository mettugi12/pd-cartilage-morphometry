"""v9.3 — Public OAI-ZIB DESS masks as an independent mask-level reference (baseline, right knees).

The paper's reference (Chondrometrics, kMRI_QCart_Eckstein) is tabular: regional thickness only, no masks. The
in-house DESS labels read thicker than that reference (+0.39 mm cMF, +0.47 mm MT; cross_sectional_61_vs_expert_v9_3.py)
and were removed from the paper. OAI-ZIB (Ambellan et al. 2019; 507 baseline DESS volumes, femur/tibia bone and
cartilage, produced independently of this study) gives public DESS masks. This script measures them with the SAME
v9.3 regional method (baseline grid, first-crossing cMF75/cLF75, total subchondral bone area with denuded bone = 0):
  zib   OAI-ZIB published DESS mask (labels 1 femur, 2 femoral cartilage, 3 tibia, 4 tibial cartilage)
  pd    automated PD/IW segmentation of the same knee and visit (nnU-Net + depth-SR), when a prediction exists
and joins the expert V00 value (75 %-definition sagittal projects 66 / 22 / 22b / 09B).
Single visit: the same scan is passed as both visits, so the follow-up equals the baseline.

Comparisons: ZIB mask vs expert (same images, different segmentation + our thickness algorithm),
PD vs ZIB mask (same algorithm, different sequence + segmentation), PD vs expert.

PD source, in order: --pd_seg_dir/<case_id>.nii.gz (11-class prediction on the canonical PD_SAG grid), else the
baseline value already computed for the v9.3 longitudinal knees (results/v9_3_long_abs.csv, pd_*_00m).

Output: ../results/v9_3_zib_regional.csv, ../results/v9_3_zib_regional.md
Usage: python zib_mask_vs_expert_v9_3.py [--n_run N] [--dry_run] [--pd_seg_dir DIR] [--all_zib] [--summarize_only]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
CANON = Path(r"E:/KneeMR/Datasets/segmentation_canonical")
OAI = Path(r"E:/KneeMR/Datasets/OAI/OAICompleteData_ASCII")
POOL = CANON / "legacy" / "DESS_inhouse_110"
ZIBINFO = Path(r"E:/KneeMR/Datasets/OAIZIB-CM/info")
REPO = r"../../morphometry"
REGS = ["cMF", "cLF", "MT", "LT"]
QCOL = {"cMF": "BMFMTH", "cLF": "BLFMTH", "MT": "WMTMTH", "LT": "WLTMTH"}
OUT = "v9_3_zib_regional"


def expert_v00():
    d = pd.read_csv(OAI / "kMRI_QCart_Eckstein00.txt", sep="|", low_memory=False)
    d.columns = [c.upper() for c in d.columns]
    d["pid"] = d.ID.astype(int); d["side"] = np.where(d.SIDE.astype(str).str.contains("1"), "RIGHT", "LEFT")
    d["prj"] = d.READPRJ.astype(str).str.upper()
    for r, c in QCOL.items():
        d[r] = pd.to_numeric(d[f"V00{c}"], errors="coerce")
    p75 = d[d.prj.isin(["66", "22", "22B", "09B"])].groupby(["pid", "side"])[REGS].mean().add_prefix("eck75_")
    prj = d.groupby(["pid", "side"]).prj.apply(lambda s: "+".join(sorted(set(s)))).rename("eck_projects")
    return p75.join(prj, how="outer")


def zib_cases():
    """Canonical OAI-ZIB cases whose DESS mask sits on a baseline (OAI00Month) DESS grid."""
    m = pd.read_csv(CANON / "manifest.csv", low_memory=False)
    z = m[(m.dess_mask_provenance == "oai_zib_published") & m.has_DESS]
    seg_train = set(m[m.study_membership.fillna("").str.contains("dataset204") & (m.patient_source == "oai")].pid.astype(int))
    out = []
    for r in z.itertuples():
        d = CANON / "cases" / r.case_id
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if "OAI00Month" not in str(meta["files"].get("DESS", {}).get("nas_source", "")):
            continue
        pd_ok = "OAI00Month" in str(meta["files"].get("PD_SAG", {}).get("nas_source", ""))
        out.append(dict(case_id=r.case_id, pid=int(r.pid), side=r.side, dess_mask=d / "DESS_mask.nii.gz", pd_img_ok=pd_ok))
    return out, seg_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--pd_seg_dir", default=None, help="folder of 11-class PD/IW predictions named <case_id>.nii.gz")
    ap.add_argument("--all_zib", action="store_true", help="also measure ZIB knees without an expert V00 75 %% reading")
    ap.add_argument("--pd_cases_only", action="store_true",
                    help="only knees with a prediction in --pd_seg_dir; ZIB mask measured here only when the knee has no expert reading "
                         "(expert-read knees are measured by the default run)")
    ap.add_argument("--out_tag", default="", help="suffix of the per-knee CSV, so a second process can run alongside the default one")
    ap.add_argument("--summarize_only", action="store_true")
    a = ap.parse_args()
    out_csv = RES / f"{OUT}{a.out_tag}.csv"
    if a.summarize_only:
        summarize(load_all()); return
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm

    cfg = PipelineConfig()
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True

    ex = expert_v00()
    pool = {int(re.search(r"(9\d{6})", str(f)).group(1)) for f in POOL.glob("*/segmentations_filtered/*.nii.gz")}
    kl = pd.concat([pd.read_excel(ZIBINFO / f"subInfo_{s}.xlsx") for s in ("train", "test")]).set_index("SubjectID").KLGrade
    long_abs = pd.read_csv(RES / "v9_3_long_abs.csv").set_index(["pid", "side"])
    cases, seg_train = zib_cases()
    has_ex = lambda c: (c["pid"], c["side"]) in ex.index and np.isfinite(ex.loc[(c["pid"], c["side"]), "eck75_cMF"])  # noqa: E731
    pd_dir = Path(a.pd_seg_dir) if a.pd_seg_dir else None
    if a.pd_cases_only:
        cases = [c for c in cases if c["pd_img_ok"] and (pd_dir / f"{c['case_id']}.nii.gz").exists()]
    elif not a.all_zib:
        cases = [c for c in cases if has_ex(c)]
    # v9.3 longitudinal knees first (PD already measured), then by pid
    cases.sort(key=lambda c: ((c["pid"], c["side"]) not in long_abs.index, c["pid"]))
    if a.n_run:
        cases = cases[: a.n_run]
    rows, done = [], {}
    if out_csv.exists() and not a.dry_run:
        prev = pd.read_csv(out_csv); rows = prev.to_dict("records"); done = {r["case_id"]: r for r in rows}
    print(f"[zib] {len(cases)} knees ({sum(has_ex(c) for c in cases)} with an expert V00 75 % reading; "
          f"{sum((c['pid'], c['side']) in long_abs.index for c in cases)} in the v9.3 longitudinal set)")
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        pid, side, key = c["pid"], c["side"], (c["pid"], c["side"])
        rec = done.get(c["case_id"]) or {"case_id": c["case_id"], "pid": pid, "side": side}
        pdf = pd_dir / f"{c['case_id']}.nii.gz" if pd_dir else None
        todo = [("zib", c["dess_mask"])] if not np.isfinite(rec.get("zib_cMF", np.nan)) and not (a.pd_cases_only and has_ex(c)) else []
        if pdf is not None and pdf.exists() and c["pd_img_ok"] and not np.isfinite(rec.get("pd_cMF", np.nan)):
            todo.append(("pd", pdf))
        if not todo and c["case_id"] in done:
            continue
        rec.update(in_pool=pid in pool, in_seg_train=pid in seg_train, in_long=key in long_abs.index,
                   KL=kl.get(pid, np.nan))
        try:
            for mod, path in todo:
                for bone in ("femur", "tibia"):
                    # ZIB labels (1/2 femur, 3/4 tibia) are the library's default DESS scheme
                    with contextlib.nullcontext():
                        r = sm.process_long_baseline_grid(path, path, side, bone, cfg, pd_is_dess_equivalent=(mod == "zib"))
                    for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                        rec[f"{mod}_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
                    si = r.get("symmetric_info", {})
                    rec[f"{mod}_{bone}_den00"] = si.get("n_den00", np.nan) / max(si.get("n_kept", 1) or 1, 1)
                if mod == "pd":
                    rec["pd_source"] = "pd_seg_dir"
                    _pipeline.clear_recon_cache()
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {c['case_id']}: {type(e).__name__}: {e}"); continue
        if key in long_abs.index:  # baseline value from the v9.3 longitudinal run (same definitions)
            for reg in REGS:
                rec[f"pdlong_{reg}"] = long_abs.loc[key, f"pd_{reg}_00m"]
            rec["cohort"] = long_abs.loc[key, "cohort"]
        if key in ex.index:
            rec.update(ex.loc[key].to_dict())
        if c["case_id"] not in done:
            rows.append(rec)
        print(f"  [{i}/{len(cases)}] {c['case_id']}: cMF zib {rec.get('zib_cMF', np.nan):.2f} pd {rec.get('pd_cMF', np.nan):.2f} "
              f"expert {rec.get('eck75_cMF', np.nan):.2f} | MT zib {rec.get('zib_MT', np.nan):.2f} pd {rec.get('pd_MT', np.nan):.2f} "
              f"expert {rec.get('eck75_MT', np.nan):.2f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        if a.dry_run:
            print("[dry_run]", rec); return
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    summarize(load_all())


def load_all():
    """Combine the per-knee CSVs of all runs (default + --out_tag) into one row per knee; PD = prediction on the
    canonical PD_SAG series when measured, else the v9.3 longitudinal baseline value."""
    df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob(f"{OUT}*.csv"))], ignore_index=True)
    df = df.groupby("case_id", as_index=False).first()
    for reg in REGS:
        for c in (f"pd_{reg}", f"pdlong_{reg}"):
            if c not in df:
                df[c] = np.nan
        df[f"pdseg_{reg}"] = df[f"pd_{reg}"]
        df[f"pd_{reg}"] = df[f"pd_{reg}"].fillna(df[f"pdlong_{reg}"])
    return df


def ba(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    d = x - y
    if len(d) < 3:
        return None
    ccc = 2 * np.cov(x, y)[0, 1] / (x.var(ddof=1) + y.var(ddof=1) + (x.mean() - y.mean()) ** 2)
    return dict(n=len(d), a=x.mean(), b=y.mean(), bias=d.mean(), sd=d.std(ddof=1), r=np.corrcoef(x, y)[0, 1], ccc=ccc)


def _table(df, a_, b_):
    L = ["| Region | n | first | second | bias ± SD | 95% LoA | r | CCC |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for reg in ("MFTC", "cMF", "MT", "LFTC", "cLF", "LT"):
        if f"{a_}_{reg}" not in df or f"{b_}_{reg}" not in df:
            continue
        s = ba(df[f"{a_}_{reg}"], df[f"{b_}_{reg}"])
        if s:
            L.append(f"| {reg} | {s['n']} | {s['a']:.2f} | {s['b']:.2f} | {s['bias']:+.2f} ± {s['sd']:.2f} | "
                     f"{s['bias']-1.96*s['sd']:+.2f} to {s['bias']+1.96*s['sd']:+.2f} | {s['r']:.2f} | {s['ccc']:.2f} |")
    return L + [""]


def summarize(df):
    for mod in ("zib", "pd", "eck75"):
        if f"{mod}_cMF" in df:
            df[f"{mod}_MFTC"] = df[f"{mod}_cMF"] + df[f"{mod}_MT"]; df[f"{mod}_LFTC"] = df[f"{mod}_cLF"] + df[f"{mod}_LT"]
    has_pd = "pd_cMF" in df and df.pd_cMF.notna().any()
    clean = df[~df.in_pool & ~df.in_seg_train]
    L = ["# v9.3 — OAI-ZIB public DESS masks as an independent mask-level reference (baseline)", "",
         f"{len(df)} right knees measured with the v9.3 regional method (first-crossing cMF75/cLF75, total subchondral bone area). "
         f"Expert = Chondrometrics 75 %-definition sagittal projects (66/22/22b/09B) at V00, n={df.eck75_cMF.notna().sum()}. "
         f"Automated PD/IW available for {int(df.pd_cMF.notna().sum()) if has_pd else 0} knees. "
         f"Independent of all training (not in depth-SR pool, not in segmentation training): {len(clean)} knees. Values mm; bias = first − second.", ""]
    L += ["## ZIB DESS mask vs expert (all)", ""] + _table(df, "zib", "eck75")
    L += ["## ZIB DESS mask vs expert (independent of all training)", ""] + _table(clean, "zib", "eck75")
    if has_pd:
        L += ["## Automated PD/IW vs ZIB DESS mask (independent of all training)", ""] + _table(clean, "pd", "zib")
        L += ["## Automated PD/IW vs expert, same knees (independent of all training)", ""] + _table(clean[clean.zib_cMF.notna()], "pd", "eck75")
        L += ["## Automated PD/IW vs ZIB DESS mask (all)", ""] + _table(df, "pd", "zib")
    L += ["## ZIB DESS mask − expert by KL grade (MFTC / cMF / MT)", "", "| KL | n | MFTC | cMF | MT |", "|---|--:|--:|--:|--:|"]
    for k, g in df.groupby("KL"):
        s = [ba(g[f"zib_{r}"], g[f"eck75_{r}"]) for r in ("MFTC", "cMF", "MT")]
        if all(s):
            L.append(f"| {int(k)} | {s[0]['n']} | " + " | ".join(f"{x['bias']:+.2f} ± {x['sd']:.2f}" for x in s) + " |")
    both = df[df.pdseg_cMF.notna() & df.pdlong_cMF.notna()]
    if len(both) >= 3:
        s1, s2 = ba(both.pdseg_cMF, both.pdlong_cMF), ba(both.pdseg_MT, both.pdlong_MT)
        L += ["", f"- PD/IW prediction (April segmentation) vs v9.3 longitudinal baseline value, same knees (n={s1['n']}): "
                  f"cMF {s1['bias']:+.3f} ± {s1['sd']:.3f} (r {s1['r']:.3f}); MT {s2['bias']:+.3f} ± {s2['sd']:.3f} (r {s2['r']:.3f})"]
    L += ["", f"- Median denuded fraction, ZIB mask: femur {df.zib_femur_den00.median():.3f}; tibia {df.zib_tibia_den00.median():.3f}"]
    text = "\n".join(L) + "\n"
    print(text)
    (RES / f"{OUT}.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
