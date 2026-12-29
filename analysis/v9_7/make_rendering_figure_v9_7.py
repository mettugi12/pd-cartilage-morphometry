"""v9.7 — Supplementary Figure S1: three-dimensional renderings of one same-visit knee.

Replaces the hand-made viewer screenshot of the submitted version, whose middle panel showed the output of the
between-section network. Three panels, same camera, no surface smoothing:
  a  in-house manual segmentation of the DESS examination (0.7-mm sections)
  b  automated PD/IW segmentation after shape-based interpolation (femur, tibia and their cartilage: the four
     structures the interpolation step produces; 0.75-mm sections)
  c  automated PD/IW segmentation on the acquired 3-mm sections
The three bones share one colour; the cruciate ligaments (hidden between the condyles in this view) are not drawn.
All panels have one scale, one camera and one anatomical centre (femur and tibia).
Knee: a same-visit pair whose participant is outside the segmentation dataset (default [OAI id] RIGHT, KL 3).

Output: ../manuscript/figures/FigureS1_renderings.png
Usage : python make_rendering_figure_v9_7.py [--knee [OAI id]_RIGHT] [--az 35] [--elev 10] [--dry_run] [--n_run N]
        (--n_run N renders only the first N panels, for a spot check)
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "v9.5" / "analysis"))
import r2_interp_densify as R                                     # noqa: E402
PAIRS = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii")
OUT = HERE.parent / "manuscript" / "figures" / "FigureS1_renderings.png"
# label ids of the 11-structure model (same in the DESS and PD/IW label volumes). The three bones share one colour and
# one key entry. The cruciate ligaments (ids 9, 10) lie between the condyles, hidden in this view, and are not drawn.
BONE = "#e2d6ba"
GROUPS = [("Bone", (1, 2, 3), BONE),
          ("Femoral cartilage", (5,), "#2c7fb8"), ("Tibial cartilage", (6,), "#41b6c4"), ("Patellar cartilage", (4,), "#9ad9c4"),
          ("Menisci", (7, 8), "#d95f02"), ("Patellar tendon", (11,), "#66a61e")]
WIN_W, WIN_H = 1200, 1560
plt.rcParams["font.family"] = "Arial"


def surface(mask, spacing):
    m = np.pad(mask.astype(np.uint8), 1)
    g = pv.ImageData(dimensions=m.shape, spacing=spacing, origin=tuple(-s for s in spacing))
    g.point_data["v"] = m.ravel(order="F")
    return g.contour([0.5], scalars="v")


def render(parts, d, up, centre, half):
    pl = pv.Plotter(off_screen=True, window_size=(WIN_W, WIN_H)); pl.set_background("white")
    for mesh, col in parts:
        if mesh.n_points:                                          # flat facets; enough ambient light for the key colours to match
            pl.add_mesh(mesh, color=col, smooth_shading=False, ambient=0.42, diffuse=0.62, specular=0.0)
    pl.enable_parallel_projection()
    pl.camera.focal_point = centre; pl.camera.position = centre - 600 * d; pl.camera.up = up
    pl.camera.parallel_scale = half                                # half of the height of the view, in mm
    img = pl.screenshot(return_img=True); pl.close()
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--knee", default="[OAI id]_RIGHT")
    ap.add_argument("--az", type=float, default=35.0, help="degrees the camera is turned from straight anterior toward medial")
    ap.add_argument("--elev", type=float, default=10.0, help="degrees the camera sits above the horizontal")
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    pid, side = a.knee.split("_")
    fd = sorted((PAIRS / "DESS_label").glob(f"{pid}_3D_DESS_{side}*.nii.gz"))[0]
    fp = PAIRS / "PD_inference" / f"{pid}_IW_TSE_{side}.nii.gz"
    vols = []
    for f in (fd, fp):
        im = nib.load(str(f)); ax = nib.aff2axcodes(im.affine)
        assert ax == ("P", "I", "R"), (f.name, ax)                 # x posterior, y inferior, z patient right
        vols.append((np.asanyarray(im.dataobj).astype(np.uint8), tuple(float(z) for z in im.header.get_zooms()[:3])))
    (dess, sd), (pdl, sp) = vols
    print(f"{a.knee}: DESS {dess.shape} {np.round(sd, 3)}; PD/IW {pdl.shape} {np.round(sp, 3)}")
    fb, fc, ns = R.densify(pdl, sp, "femur", "sdf"); tb, tc, _ = R.densify(pdl, sp, "tibia", "sdf")
    interp = np.zeros(fb.shape, np.uint8); interp[fb] = 2; interp[tb] = 3; interp[fc] = 5; interp[tc] = 6
    print(f"interpolated: {interp.shape} {np.round(ns, 3)}")
    panels = [("a", "DESS: in-house manual segmentation", dess, sd, GROUPS),
              ("b", "PD/IW: automated, after interpolation", interp, ns, GROUPS),
              ("c", "PD/IW: automated, acquired sections", pdl, sp, GROUPS)]
    if a.n_run:
        panels = panels[: a.n_run]
    med = 1.0 if side == "LEFT" else -1.0                          # medial along +z (patient right) in a left knee
    az, el = np.deg2rad(a.az), np.deg2rad(a.elev)
    off = np.array([-np.cos(az) * np.cos(el), -np.sin(el), med * np.sin(az) * np.cos(el)])   # camera offset: anterior, superior, medial
    d = -off / np.linalg.norm(off); up = np.array([0.0, -1.0, 0.0])
    if a.dry_run:
        print("[dry_run] view direction", np.round(d, 3), "; nothing rendered"); return
    right = np.cross(d, up); right /= np.linalg.norm(right); upv = np.cross(right, d)
    scenes, half = [], 0.0
    for letter, title, vol, sv, groups in panels:
        parts = [(surface(np.isin(vol, ids), sv), col) for _, ids, col in groups]
        P = np.vstack([m.points for m, _ in parts if m.n_points]); uv = np.c_[P @ right, P @ upv]
        fb_pts = surface(np.isin(vol, (2, 3)), sv).points; fuv = np.c_[fb_pts @ right, fb_pts @ upv]
        mid = (fuv.min(0) + fuv.max(0)) / 2                        # the same anatomical centre in the three panels
        centre = mid[0] * right + mid[1] * upv + (fb_pts @ d).mean() * d
        ext = np.abs(uv - mid).max(0)                              # half-extent of everything drawn, about that centre
        half = max(half, ext[1], ext[0] * WIN_H / WIN_W)
        scenes.append((letter, title, parts, centre)); print(f"panel {letter}: half-extent {ext[0]:.0f} x {ext[1]:.0f} mm", flush=True)
    half *= 1.03
    imgs = [(letter, title, render(parts, d, up, centre, half)) for letter, title, parts, centre in scenes]
    pw = 2.2; ph = pw * WIN_H / WIN_W; gap, head, key = 0.075, 0.24, 0.30
    FW = len(imgs) * pw + (len(imgs) - 1) * gap; FH = head + ph + key
    fig = plt.figure(figsize=(FW, FH), dpi=600)
    for k, (letter, title, img) in enumerate(imgs):
        x0 = k * (pw + gap)
        ax = fig.add_axes([x0 / FW, key / FH, pw / FW, ph / FH]); ax.imshow(img); ax.axis("off")
        fig.text(x0 / FW, (FH - 0.03) / FH, letter, fontsize=10, fontweight="bold", va="top", ha="left")
        fig.text((x0 + 0.18) / FW, (FH - 0.05) / FH, title, fontsize=7.5, va="top", ha="left")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#555", linewidth=0.3, label=n) for n, _, c in GROUPS], loc="lower center", ncol=len(GROUPS),
               fontsize=7, frameon=False, handlelength=1.3, handleheight=0.9, columnspacing=1.3, handletextpad=0.5, borderaxespad=0.1)
    OUT.parent.mkdir(exist_ok=True, parents=True); fig.savefig(OUT, dpi=600, facecolor="white"); plt.close(fig); print("wrote", OUT)


if __name__ == "__main__":
    main()
