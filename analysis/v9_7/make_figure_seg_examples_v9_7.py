"""v9.7 — Supplementary Figure S2 (segmentation examples), restricted to the participant-independent test scans.

Scans: the OAI test knee of v9 ([OAI id] left) and the hospital scans at the median and the lowest femoral-cartilage
Dice among the 38 test scans whose participant has no scan in training or validation (rule of
seg_test_independent_v9_7.py). Hospital identifiers are not printed.

Layout (2026-12-29): three rows of three tiles of one size and one scale (same field of view in millimetres, centred
on the cartilage), a heading per row, the same tile titles in every row, a 20-mm scale bar in the last tile of a row (the tile without contours).
Column 1 manual contour, column 2 automated contour, column 3 no contour (row a: the DESS examination of the same knee,
from the 0.7-mm isotropic copy of the legacy Triple-GT folder). Images are shown with bicubic display interpolation.

Output: ../manuscript/figures/FigureS2_segmentation_examples.png (+ .tif)
Usage : python make_figure_seg_examples_v9_7.py [--dry_run] [--n_run N]     (--n_run N: first N rows only)
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
sys.path.insert(0, str(STUDY / "v9" / "analysis")); sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STUDY.parent.parent / "Repos" / "knee-mr-seg" / "training"))
import create_splits as cs                                        # noqa: E402
import make_figure_seg_qual_v9 as M                               # noqa: E402  (paths, loaders, contour colours)
from seg_test_independent_v9_7 import participant                 # noqa: E402

OUT = HERE.parent / "manuscript" / "figures" / "FigureS2_segmentation_examples.png"
plt.rcParams["font.family"] = "Arial"
TW, TH = 2.2, 1.9                      # tile size (in)
MARGIN_MM = 9.0


def bbox_mm(lab, i, zoom):
    """Centre (row, col in pixels) and half-extents (mm) of the cartilage on sagittal section i."""
    m = np.isin(lab[i], M.CART).T; r, c = np.where(m)
    return ((r.min() + r.max()) / 2, (c.min() + c.max()) / 2), ((c.max() - c.min()) * zoom[1] / 2, (r.max() - r.min()) * zoom[2] / 2)


def tile(ax, img, i, zoom, centre, half_w, contour=None, colour=None, style="-", title="", bar=False):
    sl = img[i].astype(float).T                                   # rows superior-inferior, columns posterior-anterior
    lo, hi = np.percentile(sl[sl > 0], [1, 99.5]) if (sl > 0).any() else (0, 1)
    ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=zoom[2] / zoom[1], interpolation="bicubic")
    if contour is not None:
        m = np.isin(contour[i], M.CART).T.astype(float)
        if m.any():
            ax.contour(m, levels=[0.5], colors=[colour], linewidths=0.9, linestyles=style)
    half_h = half_w * TH / TW
    ax.set_xlim(centre[1] + half_w / zoom[1], centre[1] - half_w / zoom[1])          # reversed: anterior on the left
    ax.set_ylim(centre[0] - half_h / zoom[2], centre[0] + half_h / zoom[2])
    ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7, pad=2.5)
    if bar:                                                       # 20 mm, lower right
        x1 = centre[1] - (half_w - 4) / zoom[1]; x0 = x1 + 20 / zoom[1]; y = centre[0] - (half_h - 5) / zoom[2]
        edge = [pe.withStroke(linewidth=1.6, foreground="black")]                 # keeps the bar and its label readable on bright tissue
        ax.plot([x0, x1], [y, y], color="white", lw=1.6, solid_capstyle="butt", path_effects=[pe.withStroke(linewidth=2.8, foreground="black")])
        ax.text((x0 + x1) / 2, y + 2.0 / zoom[2], "20 mm", color="white", fontsize=6.5, ha="center", va="bottom", path_effects=edge)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    si = cs.load_split_info(); dev = {participant(x) for x in si["train"] + si["val"]}
    d = pd.read_csv(M.EVAL / "dice_full.csv"); d = d[d["variant"] == "baseline"].copy()
    n_all = d.case.nunique(); d = d[~d.case.map(participant).isin(dev)]
    print(f"test scans {n_all}, participant-independent {d.case.nunique()}")
    assert (d.case == M.OAI_CASE).any(), "the OAI example is not participant-independent"
    hosp = d[~d["case"].str.startswith("90")].sort_values("dice_05_femur_cart")
    oai_all = d[d["case"].str.startswith("90")].sort_values("dice_05_femur_cart")
    lowest, median, oai = hosp.iloc[0], hosp.iloc[len(hosp) // 2], d[d["case"] == M.OAI_CASE].iloc[0]
    fc = "dice_05_femur_cart"
    print(f"OAI {M.OAI_CASE}: FC Dice {oai[fc]:.3f} (lowest of the {len(oai_all)} independent OAI scans: {oai_all.iloc[0][fc]:.3f})")
    print(f"hospital n={len(hosp)}: median FC Dice {median[fc]:.3f}, lowest {lowest[fc]:.3f}")
    oai_word = "lowest" if oai["case"] == oai_all.iloc[0]["case"] else None
    assert oai_word, "the OAI example is no longer the OAI scan with the lowest femoral-cartilage Dice: change the heading and the legend"
    rows = [("a", f"OAI test scan with the lowest femoral cartilage Dice coefficient ({oai[fc]:.2f})", oai, True),
            ("b", f"Hospital test scan at the median femoral cartilage Dice coefficient ({median[fc]:.2f})", median, False),
            ("c", f"Hospital test scan with the lowest femoral cartilage Dice coefficient ({lowest[fc]:.2f})", lowest, False)]
    if a.n_run:
        rows = rows[: a.n_run]
    if a.dry_run:
        for r in rows:
            print("[dry_run]", r[0], r[1])
        return
    # load everything first, so that one field of view serves all tiles
    data = []
    for letter, head, rec, is_oai in rows:
        c = rec["case"]
        img, z = M.load_canon(M.EVAL / "imagesTs" / f"{c}_0000.nii.gz"); gt, _ = M.load_canon(M.EVAL / "labelsTs" / f"{c}.nii.gz")
        pr, _ = M.load_canon(M.EVAL / "predsTs" / f"{c}_seg.nii.gz"); i = M.sag_slice_index(gt)
        cen, half = bbox_mm(gt, i, z); third = None
        if is_oai:
            # the DESS volume of this knee is stored in pipeline axis order (AP, SI, ML) with a diagonal header: reorder to
            # (ML, AP, SI) and flip AP and SI, so that the sagittal section has the orientation of the PD/IW volumes
            dimg = np.ascontiguousarray(np.transpose(np.asanyarray(nib.load(str(M.TRIPLE / "DESS.nii.gz")).dataobj), (2, 0, 1))[:, ::-1, ::-1])
            dlab = np.ascontiguousarray(np.transpose(np.asanyarray(nib.load(str(M.TRIPLE / "DESS_mask.nii.gz")).dataobj), (2, 0, 1))[:, ::-1, ::-1])
            dz = (0.7, 0.7, 0.7); j = M.sag_slice_index(dlab); dc, dh = bbox_mm(dlab, j, dz); third = (dimg, j, dz, dc, dh)
        data.append((letter, head, img, z, gt, pr, i, cen, half, third))
    need = [h for *_, h, t in data] + [t[4] for *_, t in data if t is not None]
    half_w = max(max(w, h * TW / TH) for w, h in need) + MARGIN_MM
    print(f"field of view of every tile: {2 * half_w:.0f} x {2 * half_w * TH / TW:.0f} mm")

    n = len(data); gap, head_h, row_gap = 0.075, 0.44, 0.16                   # heading band above a row; white space between rows
    FW = 3 * TW + 2 * gap; FH = n * (TH + head_h) + (n - 1) * row_gap + 0.02
    fig = plt.figure(figsize=(FW, FH), dpi=300)
    for k, (letter, head, img, z, gt, pr, i, cen, half, third) in enumerate(data):
        y_top = FH - k * (TH + head_h + row_gap)                   # top of this row's heading band
        fig.text(0.0, (y_top - 0.01) / FH, letter, fontsize=10, fontweight="bold", va="top", ha="left")
        fig.text(0.19 / FW, (y_top - 0.03) / FH, head, fontsize=8, va="top", ha="left")
        axs = [fig.add_axes([(c * (TW + gap)) / FW, (y_top - head_h - TH) / FH, TW / FW, TH / FH]) for c in range(3)]
        tile(axs[0], img, i, z, cen, half_w, gt, M.C_MAN, "-", "PD/IW, manual contour")
        tile(axs[1], img, i, z, cen, half_w, pr, M.C_AUTO, "--", "PD/IW, automated contour")
        if third is not None:
            dimg, j, dz, dc, dh = third; tile(axs[2], dimg, j, dz, dc, half_w, title="DESS of the same knee, no contour", bar=True)
        else:
            tile(axs[2], img, i, z, cen, half_w, title="PD/IW, no contour", bar=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white"); fig.savefig(OUT.with_suffix(".tif"), dpi=300, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig); print("wrote", OUT)


if __name__ == "__main__":
    main()
