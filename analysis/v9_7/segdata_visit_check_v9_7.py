"""v9.7 — which OAI visit do the 61 manually labelled PD/IW scans of the segmentation dataset come from?

The label files (IW_GT/<pid>_IW_TSE_<SIDE>.nii.gz) carry no visit in their names. Each keeps the scanner
affine, which is unique to one acquisition, so the visit is identified by matching the affine (and grid)
against (a) the study's baseline and 48-month PD/IW segmentations of the same knee and (b) the 48-month
PD/IW images of the 61 same-visit pairs. Dice of the manual label against the matched automated
segmentation is printed as a second check.

Output: ../results/v9_7_segdata_visit_check.md     Usage: python segdata_visit_check_v9_7.py [--dry_run] [--n_run N]
"""
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
REPO = r"../../morphometry"
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
PAIRS = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii")


def same(a, b):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-2)


def dice_cart(a, b):
    x = np.isin(np.asarray(a.dataobj), (5, 6)); y = np.isin(np.asarray(b.dataobj), (5, 6))   # femoral + tibial cartilage labels
    return 2 * (x & y).sum() / max(1, x.sum() + y.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int)
    a = ap.parse_args()
    sys.path.insert(0, REPO)
    from cartilage_morphometry.validation.cohorts import load_v33_cohort
    cases = {(int(c.pid), str(c.side)): c for c in load_v33_cohort(progressor_only=False)}
    files = sorted(f for f in os.listdir(IW_GT) if re.match(r"\d{7}_IW_TSE_(LEFT|RIGHT)", f))
    if a.n_run:
        files = files[:a.n_run]
    L = ["# v9.7 — visit of the manually labelled OAI PD/IW scans (segmentation dataset)", "",
         "| Label file | Study knee | matches baseline | matches 48 months | cartilage Dice vs study seg (baseline / 48 m) | same-visit pair image (48 m) |", "|---|---|---|---|---|---|"]
    n = dict(b=0, f=0, pair=0, none=0)
    for f in files:
        m = re.match(r"(\d{7})_IW_TSE_(LEFT|RIGHT)", f); k = (int(m.group(1)), m.group(2))
        g = nib.load(IW_GT / f)
        mb = mf = db = df = "—"; inst = "no"
        if k in cases:
            inst = "yes"; c = cases[k]
            sb, sf = nib.load(c.seg_00m_path), nib.load(c.seg_48m_path)
            mb, mf = ("yes" if same(g, sb) else "no"), ("yes" if same(g, sf) else "no")
            db = f"{dice_cart(g, sb):.2f}" if g.shape == sb.shape else "grid differs"
            df = f"{dice_cart(g, sf):.2f}" if g.shape == sf.shape else "grid differs"
        pm = "—"
        cand = list((PAIRS / "PD_MR").glob(f"{k[0]}*{k[1]}*")) + list((PAIRS / "PD_inference").glob(f"{k[0]}_IW_TSE_{k[1]}*"))
        if cand:
            pm = "yes" if any(same(g, nib.load(x)) for x in cand) else "no"
        n["b"] += mb == "yes"; n["f"] += mf == "yes"; n["pair"] += pm == "yes"; n["none"] += (mb != "yes" and mf != "yes" and pm != "yes")
        L.append(f"| {f[:-7]} | {inst} | {mb} | {mf} | {db} / {df} | {pm} |")
    L += ["", f"{len(files)} label files: affine matches a study baseline scan in {n['b']}, a study 48-month scan in {n['f']}, "
              f"a 48-month same-visit pair image in {n['pair']}; not identified by either route: {n['none']}."]
    print("\n".join(L))
    if not a.dry_run:
        (RES / "v9_7_segdata_visit_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
