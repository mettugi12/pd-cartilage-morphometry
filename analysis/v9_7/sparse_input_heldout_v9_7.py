"""v9.7 — sparse-input experiment repeated in dense DESS labels that belong to no evaluation set.

The choice between shape-based interpolation and the network was made on the dense manual DESS labels of the
61 same-visit knees (v9.5/analysis/r2_dsr_input_experiment.py, r2_dsr_input_dice_fix.py). Those knees are also
an evaluation set of the paper. Here the same experiment is run in knees of participants who appear in NO
evaluation set (longitudinal processed 344, same-visit 61, thickness-definition 35, segmentation dataset):

  inhouse     in-house manual DESS labels (11 classes, same convention as the 61). Every one of them is a
              training or validation volume of the network, so this set favours the network.
  zib_unseen  OAI-ZIB DESS labels of participants outside the network's 590-volume pool: seen by neither
              method. Four classes only (no menisci, patella), which the fine-tuned network was not given
              in fine-tuning; read the network result of this set with that in mind.
  check       two of the 61 knees taken from the same store (one right, one mirrored left), to show that
              this script reproduces the earlier values (one pipeline, one machine).

Per knee, exactly the earlier procedure: the dense label is reduced to every fourth section, filled in by each method through the unchanged pipeline, and compared with the dense
label by Dice (through-plane offset found from bone Dice, as in r2_dsr_input_dice_fix.py) and by regional
thickness (cMF, cLF, MT, LT; reference-matched regions, shortest-distance thickness).

Outputs: ../results/v9_7_sparse_input_heldout.{csv,md};  sparse volumes in E:/KneeMR/Studies/PD-vs-DESS/v9.7/sparse_heldout/
A second reduction (four sections merged into a 2.8-mm slab by majority vote, cond slab4) was run on 49 knees
and abandoned on 2026-12-29: with four sections a 2-2 tie is frequent and the result depends on the tie rule
(slab_vote_bias_check_v9_7.py). Those rows are kept in ../results/v9_7_sparse_input_heldout_slab4_abandoned.csv
and are not reported.

cond slab5 replaces it: each kept section is replaced by the majority of the five sections centred on it
(3.5 mm, thicker than the 3-mm PD/IW section; spacing 2.8 mm as before). The vote is taken on two binary
shapes per bone, the bone and the bone with its cartilage, and cartilage is their difference; with an odd
number of sections there is no tie, so no tie rule. Slab centres are the kept sections of cond every4, so the
filled-in volume is aligned with the dense label and Dice is computed as for every4.

Usage:   python sparse_input_heldout_v9_7.py [--sets inhouse,zib_unseen,check] [--cond every4|slab5]
                                             [--list] [--n_run N] [--dry_run] [--summary_only]     (resumable)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
STUDY = HERE.parent.parent
REPO = str(STUDY.parent.parent / "Repos" / "cartilage-morphometry")
V95 = STUDY / "v9.5"
CANON = Path(r"E:/KneeMR/Datasets/segmentation_canonical")
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
LAE = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/LAE_training_data/LAE_training_data.zip")
SCRATCH = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.7/sparse_heldout")
OUT = RES / "v9_7_sparse_input_heldout.csv"
REGS = ["cMF", "cLF", "MT", "LT"]
ZIB_TO_11 = {1: 2, 2: 5, 3: 3, 4: 6, 5: 6}       # femur, femoral cartilage, tibia, tibial cartilage (medial, lateral)
MAXS = 4
FACTOR = 4
HALF = 2                                          # slab5: sections c-2 .. c+2
BONES = {"femur": (2, 5), "tibia": (3, 6)}        # bone id, cartilage id (11-class)
NAMES = {"sdf": "shape-based interpolation", "recon": "network"}


def recon_split(cases, val_split=0.2):
    cases = sorted(cases); np.random.seed(42); idx = np.random.permutation(len(cases))
    n_val = max(1, int(len(cases) * val_split))
    return {cases[i] for i in idx[n_val:]}, {cases[i] for i in idx[:n_val]}


def knee_of(case):
    return int(case.split("_")[0]), ("LEFT" if "LEFT" in case.upper() else "RIGHT")


def build_sets():
    m = pd.read_csv(CANON / "manifest.csv")
    d = m[m.has_DESS_mask == True].copy()                                    # noqa: E712
    d["pid"] = d.pid.astype(int)
    # participants of every evaluation set of the paper
    long = pd.read_csv(RES / "v9_7_long_abs.csv")
    c61 = pd.read_csv(V95 / "results" / "v9_4b_cs61_regional.csv")
    z35 = pd.read_csv(STUDY / "v9.3" / "results" / "v9_3_zib_mindist_pd.csv")
    segp = {int(f[:7]) for f in os.listdir(IW_GT) if re.match(r"\d{7}_IW", f)}
    evalp = set(long.pid.astype(int)) | set(c61.pid.astype(int)) | set(z35.pid.astype(int)) | segp
    # the network's pool: 590 volumes (pretraining); the in-house ones were also used for fine-tuning
    with zipfile.ZipFile(LAE) as z:
        pool = sorted({os.path.basename(n)[:-4] for n in z.namelist() if n.endswith(".npz")})
    poolp = {knee_of(c)[0] for c in pool}
    inh = [c for c in pool if "ZIB" not in c]
    tr, va = recon_split(inh)
    seen = {knee_of(c): "fine-tuning train" for c in tr}; seen.update({knee_of(c): "fine-tuning validation" for c in va})

    def rows(g, name):
        out = []
        for r in g.itertuples():
            out.append(dict(set=name, case_id=r.case_id, pid=r.pid, side=r.side, pipe_side="RIGHT" if r.side_flipped_to_RIGHT else r.side,
                            scheme=r.dess_mask_label_scheme,
                            network=seen.get((r.pid, r.side), "pretraining only" if r.pid in poolp else "never seen")))
        return out

    ih = d[d.dess_mask_label_scheme == "12class_snuh"]; zb = d[d.dess_mask_label_scheme == "5class_oaizib"]
    S = rows(ih[~ih.pid.isin(evalp)], "inhouse") + rows(zb[~zb.pid.isin(evalp) & ~zb.pid.isin(poolp)], "zib_unseen")
    k61 = set(zip(c61.pid.astype(int), c61.side))
    chk = ih[[(p, s) in k61 for p, s in zip(ih.pid, ih.side)]].sort_values("pid")
    S += rows(pd.concat([chk[chk.side == "RIGHT"].head(1), chk[chk.side == "LEFT"].head(1)]), "check")
    return pd.DataFrame(S), dict(n_eval_participants=len(evalp), n_pool=len(pool))


def dense_path(k):
    """In-house: the stored label itself. OAI-ZIB: a copy with the 11-class ids, so both arms use one code path."""
    src = CANON / "cases" / k.case_id / "DESS_mask.nii.gz"
    if k.scheme != "5class_oaizib":
        return src
    dst = SCRATCH / "dense" / f"{k.case_id}.nii.gz"
    if not dst.exists():
        nii = nib.load(str(src)); a = np.asarray(nii.dataobj).astype(np.int16); b = np.zeros_like(a)
        for s, t in ZIB_TO_11.items():
            b[a == s] = t
        dst.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(b, nii.affine), str(dst))
    return dst


def commit_free_gb():
    """Free commit charge (Windows). The machine is shared with other jobs; a knee is started only when there is room."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 30


def wait_for_memory(need_gb=6.0, step_s=120, max_h=12):
    t0 = time.time(); told = False
    while commit_free_gb() < need_gb and time.time() - t0 < max_h * 3600:
        if not told:
            print(f"  [wait] free commit {commit_free_gb():.1f} GB < {need_gb} GB; waiting for other jobs", flush=True); told = True
        time.sleep(step_s)


def make_slab5(dense: Path, out_path: Path):
    """Thick-section stand-in without a tie rule (see the module docstring). Other structures keep the label of the centre section."""
    if out_path.exists():
        return
    nii = nib.load(str(dense)); lab = np.asarray(nii.dataobj).astype(np.int16)
    D = lab.shape[2]; n = (D // FACTOR) * FACTOR
    cen = np.arange(0, n, FACTOR); lo = np.maximum(cen - HALF, 0); hi = np.minimum(cen + HALF, D - 1)
    navail = hi - lo + 1
    assert (navail % 2 == 1).all()
    sp = lab[:, :, cen].copy()
    sp[np.isin(sp, [v for pair in BONES.values() for v in pair])] = 0
    for bid, cid in BONES.values():
        def maj(mask):
            cs = np.concatenate([np.zeros(mask.shape[:2] + (1,), np.int16), np.cumsum(mask, axis=2, dtype=np.int16)], axis=2)
            return (cs[:, :, hi + 1] - cs[:, :, lo]) * 2 > navail
        b = maj(lab == bid); u = maj((lab == bid) | (lab == cid))
        sp[u & ~b] = cid; sp[b] = bid
    aff = nii.affine.copy(); aff[:3, 2] = aff[:3, 2] * FACTOR
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(sp, aff), str(out_path))


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float("nan")


def shifted(a, b, s):
    n = min(a.shape[2], b.shape[2]); a, b = a[:, :, :n], b[:, :, :n]
    return (a[:, :, s:], b[:, :, :n - s]) if s >= 0 else (a[:, :, :n + s], b[:, :, -s:])


def _libs():
    for q in (REPO, str(V95 / "analysis")):
        if q not in sys.path:
            sys.path.insert(0, q)
    import r2_dsr_input_experiment as X          # make_sparse (identical sparse volumes)
    import r2_interp_densify as I
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm
    return X, I, PipelineConfig, _pipeline, sm


def process_knee(k, cond, dense, sparse):
    """One knee, one condition: the dense label, then the reduced volume filled in by each method. Returns the result row.
    k needs set, case_id, pid, side, network, pipe_side. Used unchanged by the local run and by the Modal run."""
    X, I, PipelineConfig, _pipeline, sm = _libs()
    cfg = PipelineConfig()
    cfg.thickness_method = "mindist_3d"
    cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
    cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
    cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True
    recon = _pipeline.densify_pd_with_recon
    densify = {"recon": recon, "sdf": lambda seg, spacing, bone_name, cache_key=None: I.densify(seg, spacing, bone_name, "sdf")}
    rec = dict(set=k.set, case_id=k.case_id, pid=k.pid, side=k.side, network=k.network, cond=cond)
    try:
        make_slab5(dense, sparse) if cond == "slab5" else X.make_sparse(dense, cond, sparse)
        ref = {}
        for bone in ("femur", "tibia"):                                   # the dense label itself
            with sm._dess_labels_11class():
                r = sm.process_long_baseline_grid(dense, dense, k.pipe_side, bone, cfg, pd_is_dess_equivalent=True)
                ref[bone] = _pipeline.get_patient_masks(dense, k.pipe_side, "dess", bone, cfg)[:2]
            for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                rec[f"dense_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
        for method in ("sdf", "recon"):
            _pipeline.clear_recon_cache(); _pipeline.densify_pd_with_recon = densify[method]
            for bone in ("femur", "tibia"):
                r = sm.process_long_baseline_grid(sparse, sparse, k.pipe_side, bone, cfg)
                for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                    rec[f"{method}_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
                if cond in ("every4", "slab5"):
                    b1, c1, *_ = _pipeline.get_patient_masks(sparse, k.pipe_side, "pd", bone, cfg)
                    b0, c0 = ref[bone]
                    best = max(((dice(*shifted(b0, bb, s)), s, f) for f, bb in ((0, b1), (1, b1[:, :, ::-1])) for s in range(-MAXS, MAXS + 1)))
                    _, s, f = best
                    rec[f"{method}_dice_{bone}_bone"] = best[0]
                    rec[f"{method}_dice_{bone}_cart"] = dice(*shifted(c0, c1[:, :, ::-1] if f else c1, s))
                    rec[f"{method}_shift_{bone}"] = s
    finally:
        _pipeline.clear_recon_cache(); _pipeline.densify_pd_with_recon = recon
    return rec


def run(a, sets):
    rows, done = [], set()
    if OUT.exists() and not a.dry_run:
        prev = pd.read_csv(OUT); rows = prev.to_dict("records"); done = set(zip(prev.case_id, prev.cond))
    print(f"[sparse-heldout] cond={a.cond}: {len(sets)} knees ({sets.set.value_counts().to_dict()}), {len(done)} done", flush=True)
    t0 = time.time()
    for i, k in enumerate(sets.itertuples(), 1):
        if (k.case_id, a.cond) in done:
            continue
        wait_for_memory()
        try:
            rec = process_knee(k, a.cond, dense_path(k), SCRATCH / a.cond / f"{k.case_id}_seg.nii.gz")
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {k.case_id}: {type(e).__name__}: {e}", flush=True); continue
        rows.append(rec)
        msg = " ".join(f"{g}: d {rec[f'dense_{g}']:.2f} i {rec[f'sdf_{g}']:.2f} n {rec[f'recon_{g}']:.2f}" for g in ("cMF", "MT"))
        if a.cond in ("every4", "slab5"):
            msg += f" | FC dice i {rec['sdf_dice_femur_cart']:.3f} n {rec['recon_dice_femur_cart']:.3f} TC i {rec['sdf_dice_tibia_cart']:.3f} n {rec['recon_dice_tibia_cart']:.3f}"
        print(f"  [{i}/{len(sets)}] {k.set} {k.case_id} ({k.network}) {msg} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if a.dry_run:
            continue
        pd.DataFrame(rows).to_csv(OUT, index=False)
    return pd.DataFrame(rows)


def summarise(d, info, write=True):
    from scipy.stats import wilcoxon
    ms = lambda x: f"{np.mean(x):+.2f} ± {np.std(x, ddof=1):.2f}" if len(x) > 1 else f"{np.mean(x):+.2f}"
    md = lambda x: f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"
    L = ["# v9.7 — sparse-input experiment in dense DESS labels outside every evaluation set", "",
         f"Participants of the evaluation sets excluded: {info['n_eval_participants']}; network pool: {info['n_pool']} volumes.", ""]
    bad = sorted(set(d[d.dense_cMF.isna()].case_id))              # regions could not be placed on the dense label
    if bad:
        L += [f"Set aside ({len(bad)}): the central medial femur region is undefined in the dense label, so the regions could not be placed "
              f"(set {', '.join(sorted(set(d[d.case_id.isin(bad)].set)))}). The tables below leave these knees out.", ""]
        d = d[~d.case_id.isin(bad)]
    for cond, dc in d.groupby("cond"):
        L += [f"## {cond}", "", "Thickness of the filled-in volume minus thickness of the dense label (mm, mean ± SD).", "",
              "| Set | Method | n | cMF | cLF | MT | LT |", "|---|---|--:|--:|--:|--:|--:|"]
        for sname, g in dc.groupby("set", sort=False):
            for mth in ("sdf", "recon"):
                L.append(f"| {sname} | {NAMES[mth]} | {len(g)} | " + " | ".join(ms(g[f"{mth}_{r}"] - g[f"dense_{r}"]) for r in REGS) + " |")
        if "sdf_dice_femur_cart" in dc and dc.sdf_dice_femur_cart.notna().all():
            L += ["", "Dice against the dense label (mean ± SD).", "", "| Set | Method | n | femoral cartilage | tibial cartilage | femur | tibia |", "|---|---|--:|--:|--:|--:|--:|"]
            for sname, g in dc.groupby("set", sort=False):
                for mth in ("sdf", "recon"):
                    L.append(f"| {sname} | {NAMES[mth]} | {len(g)} | " + " | ".join(md(g[f"{mth}_dice_{c}"]) for c in ("femur_cart", "tibia_cart", "femur_bone", "tibia_bone")) + " |")
            L.append("")
            for sname, g in dc.groupby("set", sort=False):
                for c, nm in (("femur_cart", "femoral"), ("tibia_cart", "tibial")):
                    x, y = g[f"sdf_dice_{c}"], g[f"recon_dice_{c}"]
                    p = f"; Wilcoxon P = {wilcoxon(x, y).pvalue:.1e}" if len(g) >= 6 else ""
                    L.append(f"{sname}, {nm} cartilage: interpolation higher in {int((x > y).sum())} of {len(g)} knees; mean difference {np.mean(x - y):+.3f}{p}.")
        L += ["", "Network exposure of the knees: " + "; ".join(f"{s}: {g.network.value_counts().to_dict()}" for s, g in dc.groupby("set", sort=False)), ""]
    chk = d[(d.set == "check") & (d.cond == "every4")]
    if len(chk):                                   # same-pipeline check against the 61-knee run
        old = pd.read_csv(V95 / "results" / "r2_dsr_input_every4_sdf.csv").merge(
            pd.read_csv(V95 / "results" / "r2_sdf_cs61_regional.csv")[["pid", "side"] + [f"dess_{r}" for r in REGS]], on=["pid", "side"])
        j = chk.merge(old, on=["pid", "side"], suffixes=("", "_old"))
        L += ["## Same-pipeline check (two of the 61 knees, read from the store used here)", "",
              "| Knee | max abs difference, interpolation from every fourth section (mm) | max abs difference, dense label (mm) |", "|---|--:|--:|"]
        for r in j.itertuples():
            L.append(f"| {r.side.lower()} | {max(abs(getattr(r, f'sdf_{g}') - getattr(r, g)) for g in REGS):.4f} | {max(abs(getattr(r, f'dense_{g}') - getattr(r, f'dess_{g}')) for g in REGS):.4f} |")
        L += ["", "The dense label gives identical thickness in both knees, so the pipeline is the same. The left knee is stored mirrored in this",
              "store (160 sections), so keeping every fourth section from index 0 keeps a different set of sections than in the earlier run;",
              "the difference in the interpolated result is that of the kept sections, not of the code.", ""]
    txt = "\n".join(L) + "\n"
    print(txt)
    if write:
        (RES / "v9_7_sparse_input_heldout.md").write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="check,inhouse,zib_unseen")
    ap.add_argument("--cond", default="every4", choices=["every4", "slab5"])      # slab4 abandoned, see the module docstring
    ap.add_argument("--list", action="store_true", help="print the sets and stop")
    ap.add_argument("--n_run", type=int); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--summary_only", action="store_true")
    a = ap.parse_args()
    S, info = build_sets()
    order = {s: i for i, s in enumerate(a.sets.split(","))}
    S = S[S.set.isin(order)].assign(o=lambda x: x.set.map(order)).sort_values(["o", "pid"]).drop(columns="o")
    print(S.groupby(["set", "network"]).size().to_string(), flush=True)
    if a.list:
        return
    if a.n_run:
        S = S.head(a.n_run)
    if a.summary_only:
        d = pd.read_csv(OUT)
    else:
        d = run(a, S)
        if a.dry_run:
            print("[dry_run] nothing written"); summarise(d, info, write=False) if len(d) else None; return
        d = pd.read_csv(OUT)
    summarise(d, info)


if __name__ == "__main__":
    main()
