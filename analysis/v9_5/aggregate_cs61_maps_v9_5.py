"""v9.4 — population thickness-difference map, automated PD/IW minus in-house manual DESS label, on the bone templates.

Input : per-knee template-vertex thickness from cross_sectional_61_v9_4.py
        (E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps/<tag>/<pid>_<side>_<bone>.npz: pd, dess at template vertices, NaN outside subch)
        ../results/<tag>_cs61_regional.csv (in_pool flag per knee)
Output: ../results/<tag>_cs61_maps.{md,json}          per-region means over the template (all knees / knees outside the depth-SR pool)
        ../manuscript/figures/Figure3_cs61_maps.png     femur (from below) and tibia (from above): mean PD, mean DESS, mean PD − DESS, mean PD ÷ mean DESS (2026-10-15: PD | DESS | PD − DESS; separate femur/tibia thickness bars; medial/anterior arrows. 2026-10-27: ratio column added, difference scale ±1.8 → ±1.2 mm with the clipped tail marked on the bar)
        E:/.../cs61_maps/<tag>/_population_<bone>.vtk   template with the population scalars, for the 3D viewer

Usage: python aggregate_cs61_maps_v9_4.py [--tag v9_4b] [--min_frac 0.5] [--dmax 1.2] [--dry_run] [--n_run N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
from matplotlib import cm, colors

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIG = HERE.parent / "manuscript" / "figures"
MAPS = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/cs61_maps")
TPL = Path(r"E:/KneeMR/Datasets/Bone-Atlas")
REPO = r"../../morphometry"
WIN = 1400
# Template axes (checked 2026-10-11 from region centroids): axis 0 = AP with +posterior, axis 1 = SI with +inferior,
# axis 2 = ML with +lateral (cMF/MT sit at small axis-2 values).
UP = (0.0, -1.0, 0.0)   # superior


def view_dir(az, elev, below):
    """Looking direction for a camera on the medial side, turned toward posterior by `az` degrees and sitting
    `elev` degrees below (femur) or above (tibia) the horizontal; returns the unit vector from camera to bone."""
    az, e = np.deg2rad(az), np.deg2rad(elev)
    offset = np.array([np.sin(az) * np.cos(e), np.sin(e) if below else -np.sin(e), -np.cos(az) * np.cos(e)])
    return -offset / np.linalg.norm(offset)


def render(mesh, scalars, cmap, clim, d, up=UP):
    """Parallel-projection screenshot of one mesh (NaN → light grey), looking along d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    up = np.asarray(up, float); up = up - (up @ d) * d; up /= np.linalg.norm(up)
    right = np.cross(d, up)
    P = np.asarray(mesh.points)
    uv = np.c_[P @ right, P @ up]
    mid = (uv.min(0) + uv.max(0)) / 2
    c = mid[0] * right + mid[1] * up + (P @ d).mean() * d
    half = 1.04 * (uv.max(0) - uv.min(0)).max() / 2
    m = mesh.copy(); m["v"] = scalars.astype(np.float32)
    pl = pv.Plotter(off_screen=True, window_size=(WIN, WIN))
    pl.set_background("white")
    # shaded surface (2026-12-29: an unshaded version was tried and withdrawn the same day; the shaded one reads better)
    pl.add_mesh(m, scalars="v", cmap=cmap, clim=clim, nan_color="#b4b4b4", smooth_shading=True, specular=0.05, ambient=0.35,
                show_scalar_bar=False)
    pl.enable_parallel_projection()
    pl.camera.focal_point = c; pl.camera.position = c - d * 600.0; pl.camera.up = up
    pl.camera.parallel_scale = half; pl.camera.clipping_range = (1.0, 2000.0)
    img = pl.screenshot(return_img=True); pl.close()
    return img


def crop(img, pad=20):
    nonwhite = np.any(img[:, :, :3] < 250, axis=2)
    ys, xs = np.where(nonwhite)
    return img[max(ys.min() - pad, 0): ys.max() + pad, max(xs.min() - pad, 0): xs.max() + pad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v9_4b")
    ap.add_argument("--min_frac", type=float, default=0.5, help="vertex kept if at least this fraction of knees has a value")
    ap.add_argument("--dmax", type=float, default=1.2, help="symmetric colour limit for the difference map (mm); 2026-10-27: 1.2 (clips 5.3 % of femoral, 0.4 % of tibial vertices; femur min −1.74) — 1.8 washed out the regional pattern")
    ap.add_argument("--subset", default="pool", choices=["pool", "segdata"], help="knees set apart: in the depth-SR pool (v9.5) or participants in the segmentation dataset (R2, v9.7)")
    ap.add_argument("--fig_free", action="store_true", help="draw the figure from the knees outside the subset (R2: the 49 outside the segmentation dataset) instead of all")
    ap.add_argument("--fig_dir", default=None, help="figure folder (default: this version's manuscript/figures)")
    ap.add_argument("--out_tag", default=None, help="name of the result files (default: --tag)")
    ap.add_argument("--legacy_colours", action="store_true", help="colour maps of the figure as first submitted (jet: red = thick; difference and ratio: blue = PD/IW thinner)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    global FIG
    FIG = Path(a.fig_dir) if a.fig_dir else FIG
    otag = a.out_tag or a.tag
    SUB = "the depth-SR pool" if a.subset == "pool" else "the segmentation dataset"
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from cartilage_morphometry.subregions import (LBL_AP_ANTERIOR, LBL_AP_CENTRAL, LBL_AP_POSTERIOR, LBL_CLF_REGION, LBL_CMF_REGION,
                                                  LBL_LAT, LBL_MED, LBL_NOTCH_PRE, LBL_PLF_REGION, LBL_PMF_REGION,
                                                  compute_femur_eckstein_apsplit_subregions, compute_tibia_template_subregions)

    reg_csv = pd.read_csv(RES / f"{a.tag}_cs61_regional.csv")
    pool = {(int(r.pid), r.side): bool(r.in_pool) for r in reg_csv.itertuples()}
    if a.subset == "segdata":
        import os, re
        seg = {int(m.group(1)) for f in os.listdir(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT") for m in [re.match(r"(\d{7})_IW_TSE_", f)] if m}
        pool = {k: k[0] in seg for k in pool}
    mdir = MAPS / a.tag
    out = {"tag": a.tag, "bones": {}}
    md = [f"# {a.tag} — PD/IW − in-house DESS label on the population template (61 same-visit pairs, V06)", "",
          "Per-template-vertex thickness from `process_pair_shared_mesh` (DESS bone = sampling surface, articular rigid ICP, shared IDW); "
          "values mm; vertices kept where at least "
          f"{int(100 * a.min_frac)} % of knees have a value. Regions on the template: femur = trochlea (anterior to the notch), cMF/pMF, cLF/pLF "
          "(first-crossing 75 % split); tibia = MT/LT with anterior/central/posterior thirds.", ""]
    panels = {}
    for bone, tplname in (("femur", "femur_template_full_with_subch.vtk"), ("tibia", "tibia_template_full_with_subch.vtk")):
        files = sorted(mdir.glob(f"*_{bone}.npz"))
        if a.n_run:
            files = files[: a.n_run]
        if not files:
            print(f"[{bone}] no maps yet"); continue
        tpl = pv.read(str(TPL / tplname))
        keys, PD, DE = [], [], []
        for f in files:
            pid, side = f.stem.split("_")[:2]
            z = np.load(f)
            keys.append((int(pid), side)); PD.append(z["pd"]); DE.append(z["dess"])
        PD, DE = np.array(PD, float), np.array(DE, float)
        leak_free = np.array([not pool.get(k, True) for k in keys])
        print(f"[{bone}] {len(files)} knees ({leak_free.sum()} outside {SUB}), {tpl.n_points} template vertices")

        def pop(sel):
            p, d = PD[sel], DE[sel]
            ok = np.isfinite(p) & np.isfinite(d)
            n = ok.sum(0)
            keep = n >= max(3, a.min_frac * sel.sum())
            mp = np.where(keep, np.nanmean(np.where(ok, p, np.nan), 0), np.nan)
            mdz = np.where(keep, np.nanmean(np.where(ok, d, np.nan), 0), np.nan)
            diff = np.where(ok, p - d, np.nan)
            mdiff = np.where(keep, np.nanmean(diff, 0), np.nan)
            sdiff = np.where(keep, np.nanstd(diff, 0, ddof=1), np.nan)
            frac_thinner = np.where(keep, np.nanmean(np.where(ok, (p - d) < 0, np.nan), 0), np.nan)
            return dict(n=n, pd=mp, dess=mdz, diff=mdiff, sd=sdiff, frac_thinner=frac_thinner, ratio=mp / mdz)

        allk = pop(np.ones(len(keys), bool)); lf = pop(leak_free) if leak_free.sum() >= 5 else None

        # region labels on the template
        if bone == "femur":
            S = compute_femur_eckstein_apsplit_subregions(tpl, fraction=0.75)
            labels = {"trochlea": S.region == LBL_NOTCH_PRE, "cMF": S.region == LBL_CMF_REGION, "pMF": S.region == LBL_PMF_REGION,
                      "cLF": S.region == LBL_CLF_REGION, "pLF": S.region == LBL_PLF_REGION}
        else:
            S = compute_tibia_template_subregions(tpl)
            labels = {"MT": S.region == LBL_MED, "aMT": (S.region == LBL_MED) & (S.ap_third == LBL_AP_ANTERIOR),
                      "cMT": (S.region == LBL_MED) & (S.ap_third == LBL_AP_CENTRAL), "pMT": (S.region == LBL_MED) & (S.ap_third == LBL_AP_POSTERIOR),
                      "LT": S.region == LBL_LAT, "aLT": (S.region == LBL_LAT) & (S.ap_third == LBL_AP_ANTERIOR),
                      "cLT": (S.region == LBL_LAT) & (S.ap_third == LBL_AP_CENTRAL), "pLT": (S.region == LBL_LAT) & (S.ap_third == LBL_AP_POSTERIOR)}
        rows = []
        md += [f"## {bone.capitalize()} ({len(files)} knees; {int(leak_free.sum())} outside {SUB})", "",
               "| Region | vertices | DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner | Outside the subset: DESS label (mm) | PD/IW (mm) | PD − DESS (mm) | ratio | % knees PD thinner |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for name, mask in labels.items():
            k = mask & np.isfinite(allk["diff"])
            if k.sum() == 0:
                continue
            # per-knee regional means over the template vertices, then across knees (so each knee weighs equally)
            pk = np.nanmean(np.where(np.isfinite(PD[:, k]) & np.isfinite(DE[:, k]), PD[:, k], np.nan), 1)
            dk = np.nanmean(np.where(np.isfinite(PD[:, k]) & np.isfinite(DE[:, k]), DE[:, k], np.nan), 1)
            good = np.isfinite(pk) & np.isfinite(dk)
            r = dict(region=name, n_vert=int(k.sum()), dess=float(dk[good].mean()), pd=float(pk[good].mean()),
                     diff=float((pk - dk)[good].mean()), diff_sd=float((pk - dk)[good].std(ddof=1)), ratio=float(pk[good].mean() / dk[good].mean()),
                     pct_thinner=float(100 * ((pk - dk)[good] < 0).mean()), n_knees=int(good.sum()),
                     diff_poolfree=float((pk - dk)[good & leak_free].mean()) if (good & leak_free).sum() >= 3 else np.nan,
                     n_poolfree=int((good & leak_free).sum()))
            g2 = good & leak_free
            if g2.sum() >= 3:
                r.update(free_dess=float(dk[g2].mean()), free_pd=float(pk[g2].mean()), free_sd=float((pk - dk)[g2].std(ddof=1)),
                         free_ratio=float(pk[g2].mean() / dk[g2].mean()), free_pct_thinner=float(100 * ((pk - dk)[g2] < 0).mean()))
            rows.append(r)
            md.append(f"| {name} | {r['n_vert']} | {r['dess']:.2f} | {r['pd']:.2f} | {r['diff']:+.2f} ± {r['diff_sd']:.2f} | {r['ratio']:.2f} | "
                      f"{r['pct_thinner']:.0f} | " + (f"{r['free_dess']:.2f} | {r['free_pd']:.2f} | {r['diff_poolfree']:+.2f} ± {r['free_sd']:.2f} (n={r['n_poolfree']}) | {r['free_ratio']:.2f} | {r['free_pct_thinner']:.0f} |" if 'free_dess' in r else "| | | | |"))
        md.append("")
        out["bones"][bone] = {"n_knees": len(files), "n_poolfree": int(leak_free.sum()), "regions": rows,
                              "vertex_summary": {"mean_diff_over_kept_vertices": float(np.nanmean(allk["diff"])),
                                                 "p10_p90_diff": [float(np.nanpercentile(allk["diff"], 10)), float(np.nanpercentile(allk["diff"], 90))]}}
        panels[bone] = (tpl, allk, lf, labels)
        if not a.dry_run:
            m = tpl.copy()
            for k_, v in allk.items():
                m[f"all_{k_}"] = np.asarray(v, np.float32)
            if lf:
                for k_, v in lf.items():
                    m[f"poolfree_{k_}"] = np.asarray(v, np.float32)
            m.save(str(mdir / f"_population_{bone}.vtk"))

    text = "\n".join(md) + "\n"
    print(text)
    if a.dry_run:
        print("[dry_run] nothing written"); return
    (RES / f"{otag}_cs61_maps.md").write_text(text, encoding="utf-8")
    (RES / f"{otag}_cs61_maps.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    # ---- figure: rows = femur (from below), tibia (from above); cols = PD, DESS, PD − DESS  (2026-10-15 layout)
    if not panels:
        return
    if a.fig_free:
        panels = {b: (t, l_, l_, lab) for b, (t, _, l_, lab) in panels.items() if l_}
    tmax = {"femur": 4.0, "tibia": 3.0}
    dmax_obs = max(float(np.nanmax(np.abs(pn[1]["diff"]))) for pn in panels.values())
    tmax_obs = {b: float(np.nanmax(np.r_[pn[1]["pd"], pn[1]["dess"]])) for b, pn in panels.items()}
    print(f"largest |PD − DESS| on the displayed vertices {dmax_obs:.2f} mm (scale ±{a.dmax}); largest thickness " +
          ", ".join(f"{b} {v:.2f} (scale 0–{tmax[b]:g})" for b, v in tmax_obs.items()))
    dmin_obs = min(float(np.nanmin(pn[1]["diff"])) for pn in panels.values())
    clip = {b: float(100 * np.mean(np.abs(pn[1]["diff"][np.isfinite(pn[1]["diff"])]) > a.dmax)) for b, pn in panels.items()}
    if a.dmax < dmax_obs:
        print(f"[note] --dmax {a.dmax} clips the difference map: " + ", ".join(f"{b} {v:.1f} % of vertices" for b, v in clip.items()))
    rmax = 1.0   # ratio scale 0–1, sequential colour with white at 1 (equal thickness); 2026-10-27b: was 0–2 RdBu_r, which left LT ~0.75 looking white. ~1 % of vertices > 1 shown white (bar marked)
    # 2026-12-28: lab convention (cartilage-morphometry 07873bb): thickness blue = thick, red = thin / bare;
    # difference and ratio red = PD/IW thinner than DESS. --legacy_colours gives the maps of the first submission.
    C_T, C_D, C_R = ("jet", "RdBu_r", "Blues_r") if a.legacy_colours else ("jet_r", "RdBu", "Reds_r")
    fig, axes = plt.subplots(2, 4, figsize=(6.75, 4.3), dpi=600)
    for i, bone in enumerate(("femur", "tibia")):
        if bone not in panels:
            continue
        tpl, allk, _, labels = panels[bone]
        d = view_dir(10, 80, True) if bone == "femur" else view_dir(10, 80, False)   # near-inferior / near-superior views: condyles + trochlea, both plateaus
        for j, (key, cmap, clim, title) in enumerate((("pd", C_T, (0, tmax[bone]), "Automated PD/IW"),
                                                      ("dess", C_T, (0, tmax[bone]), "In-house manual DESS"),
                                                      ("diff", C_D, (-a.dmax, a.dmax), "PD/IW − DESS"),
                                                      ("ratio", C_R, (0, rmax), "PD/IW ÷ DESS"))):
            img = crop(render(tpl, np.clip(allk[key], *clim), cmap, clim, d))
            ax = axes[i, j]; ax.imshow(img); ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=7)
            ax.text(-0.02, 1.02, "abcdefgh"[i * 4 + j], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
        orientation_triad(axes[i, 0], tpl, labels, bone, d)
    fig.text(0.01, 0.74, "Distal femur\n(from below)", fontsize=6.5, rotation=90, va="center")
    fig.text(0.01, 0.34, "Proximal tibia\n(from above)", fontsize=6.5, rotation=90, va="center")
    fig.subplots_adjust(left=0.115, right=0.99, top=0.94, bottom=0.17, wspace=0.04, hspace=0.08)   # the left margin holds the row names and the direction arrows
    ext = "min" if dmin_obs < -a.dmax else "neither"
    bars = ((0.06, C_T, (0, tmax["femur"]), "Thickness, femur (mm; a, b)", None, "neither"),
            (0.30, C_T, (0, tmax["tibia"]), "Thickness, tibia (mm; e, f)", None, "neither"),
            (0.54, C_D, (-a.dmax, a.dmax), "PD/IW − DESS (mm; c, g)", np.linspace(-a.dmax, a.dmax, 5), ext),
            (0.78, C_R, (0, rmax), "PD/IW ÷ DESS (d, h)", np.linspace(0, rmax, 5), "max"))
    for x0, cmap, clim, lab, ticks, extend in bars:
        cax = fig.add_axes([x0, 0.085, 0.19, 0.018])
        cb = fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(*clim), cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks,
                          extend=extend, extendfrac=0.06)
        cb.set_label(lab, fontsize=6.5); cb.ax.tick_params(labelsize=6)
    FIG.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIG / "Figure3_cs61_maps.png", dpi=600); plt.close(fig)
    print("wrote", FIG / "Figure3_cs61_maps.png")


def orientation_triad(ax, tpl, labels, bone, d, up=UP):
    """Medial and anterior arrows in the figure margin left of a panel, at the foot of the row: the template ML and AP
    axes projected onto the screen. The sign of each axis is checked against region centroids (cMF vs cLF / MT vs LT for
    medial, trochlea vs posterior condyles / anterior vs posterior thirds for anterior), so the arrows are anatomically
    right whatever the template axis convention. 2026-12-29: moved out of the panel, where the bone fills the frame and
    a word lay over the cartilage."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    up = np.asarray(up, float); up = up - (up @ d) * d; up /= np.linalg.norm(up)
    right = np.cross(d, up)
    P = np.asarray(tpl.points)
    if bone == "femur":
        med, lat, ant, post = labels["cMF"], labels["cLF"], labels["trochlea"], labels["pMF"] | labels["pLF"]
    else:
        med, lat, ant, post = labels["MT"], labels["LT"], labels["aMT"] | labels["aLT"], labels["pMT"] | labels["pLT"]
    ml_axis, ap_axis = np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0])      # +medial, +anterior (axis 2 = +lateral, axis 0 = +posterior)
    assert (P[med].mean(0) - P[lat].mean(0)) @ ml_axis > 0 and (P[ant].mean(0) - P[post].mean(0)) @ ap_axis > 0, "template axis convention changed"
    sc = lambda v: np.array([v @ right, v @ up])
    arms = [(name, v / np.linalg.norm(v)) for name, v in (("medial", sc(ml_axis)), ("anterior", sc(ap_axis)))]
    L = 0.12
    lowest = min(t[1] for _, t in arms); leftmost = min(t[0] for _, t in arms); rightmost = max(t[0] for _, t in arms)
    # origin in axes fractions: left of the panel (x < 0), low in the row; shifted so that no arrow or word reaches the panel
    o = np.array([-0.07 - max(rightmost, 0) * (L + 0.2), 0.05 + max(-lowest, 0) * (L + 0.02) + (0.07 if lowest < -0.35 else 0.0)])
    for name, t in arms:
        tip = o + L * t
        ax.annotate("", xy=tip, xytext=o, xycoords="axes fraction", textcoords="axes fraction", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.2", shrinkA=0, shrinkB=0))
        ha = "left" if t[0] > 0.35 else "right" if t[0] < -0.35 else "center"
        va = "bottom" if t[1] > 0.35 else "top" if t[1] < -0.35 else "center"
        ax.text(*(tip + 0.02 * t), name, transform=ax.transAxes, fontsize=5.5, color="0.2", ha=ha, va=va, clip_on=False)
    print(f"{bone}: direction arrows at axes fraction ({o[0]:.2f}, {o[1]:.2f}); " + ", ".join(f"{n} ({t[0]:+.2f}, {t[1]:+.2f})" for n, t in arms))


if __name__ == "__main__":
    main()
