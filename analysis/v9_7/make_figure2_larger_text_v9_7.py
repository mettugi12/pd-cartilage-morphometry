"""v9.7 — Figure 2 with larger lettering (2026-12-29).

Figure 2 is the hand-chosen view saved from the three.js region viewer and submitted with v9.5.8; its lettering printed
at about 2.6 pt (key, orientation triads, scale bars) and 4 pt (region tags). The rendering is kept pixel for pixel.
Only the lettering is redrawn, at 7 pt (region tags 5.5 pt bold) for the printed width of 6.3 in:
  - the two orientation triads are redrawn (arrow directions measured from the original arrows, twice the length);
  - the key of the three planes is redrawn in Arial with the colours of the original swatches;
  - the two scale bars keep their length in pixels and get a larger "10 mm";
  - the four region tags (cMF, cLF, MT, LT) are redrawn about their centres, in the tint of the original tag.
The canvas gains a white band at the top and at the bottom to make room.

Input : ../../v9.5/manuscript/SciRep_submission_v9_5_8/Figures/Figure2.png (5870 x 2496)
Output: ../manuscript/figures/Figure2_regions.png
Usage : python make_figure2_larger_text_v9_7.py [--pt 7] [--tag_pt 5.5] [--dry_run] [--n_run N]   (--n_run is accepted and ignored: one image)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "v9.5" / "manuscript" / "SciRep_submission_v9_5_8" / "Figures" / "Figure2.png"
OUT = HERE.parent / "manuscript" / "figures" / "Figure2_regions.png"
ARIAL, ARIAL_BOLD = r"C:/Windows/Fonts/arial.ttf", r"C:/Windows/Fonts/arialbd.ttf"
PRINT_W_IN = 6.3
TOP, BOTTOM = 170, 330                     # white bands added (px)
PANE = 2880                                # width of the left pane (px)
TRIADS = [(2380, 20, 2880, 300), (5330, 20, 5870, 380)]          # original boxes of the two triads (x0, y0, x1, y1)
TRIAD_WORDS = [{"superior": (229, 44, 352, 75), "medial": (350, 92, 446, 116), "anterior": (54, 135, 172, 168)},
               {"superior": (159, 46, 282, 77), "medial": (353, 235, 449, 259), "anterior": (58, 285, 173, 309)}]   # word boxes inside each triad box
KEY_BOX = (30, 2310, 600, 2475)
BARS = [(2600, 2360, 2880, 2470), (5440, 2360, 5760, 2470)]      # boxes that hold a scale bar with its label
KEY_TEXT = ["Trochlear-notch plane", "75% dividing plane", "Posterior end of the condyle"]
GREY = "#333333"


def triad_geometry(dark, words):
    """Origin and the three arrow tips (superior, anterior, medial) of one triad, from its dark pixels."""
    m = dark.copy()
    for x0, y0, x1, y1 in words.values():
        m[max(y0 - 3, 0): y1 + 4, max(x0 - 3, 0): x1 + 4] = False
    lab, n = ndi.label(m); m = lab == (np.bincount(lab[lab > 0]).argmax())         # the arrows are one connected piece
    dt = ndi.distance_transform_edt(m); cut = 0.55 * dt.max()                       # shafts are thin, arrowheads thick
    raw, k = ndi.label(dt > cut); size = np.bincount(raw.ravel())[1:]              # the junction of the shafts is thick too, but small
    assert k >= 3, f"expected three arrowheads, found {k} (thickest part {dt.max():.1f} px)"
    keep = np.argsort(size)[::-1][:3] + 1; print("  arrowhead cores (px):", sorted(size.tolist(), reverse=True))
    heads = np.zeros_like(raw)
    for i, kk in enumerate(keep, 1):
        heads[raw == kk] = i
    cen = np.array(ndi.center_of_mass(heads > 0, heads, range(1, 4)))[:, ::-1]     # (x, y)
    wide = ndi.binary_dilation(m, iterations=2); ys, xs = np.where(m); best, origin = -1.0, None
    t = np.linspace(0, 1, 40)
    for x, y in zip(xs[::3], ys[::3]):                                              # junction: sees all three heads along the mask
        cover = 0.0
        for cx, cy in cen:
            px = np.round(x + t * (cx - x)).astype(int); py = np.round(y + t * (cy - y)).astype(int)
            cover += wide[py, px].mean()
        cover += 1e-4 * min(np.hypot(cx - x, cy - y) for cx, cy in cen)             # ties: the far end of the shafts
        if cover > best:
            best, origin = cover, np.array([x, y], float)
    tips = []
    for i in range(3):
        u = cen[i] - origin; u /= np.linalg.norm(u)
        hy, hx = np.where(heads == i + 1)
        tips.append(origin + u * (((hx - origin[0]) * u[0] + (hy - origin[1]) * u[1]).max() + cut))   # the cut removed that much from the tip
    tips = np.array(tips); out = {}
    for name, (x0, y0, x1, y1) in words.items():                                    # a word names the nearest tip
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); out[name] = tips[np.argmin(np.linalg.norm(tips - c, axis=1))] - origin
    assert len({tuple(v) for v in out.values()}) == 3
    return out


def draw_triad(dn, origin, arms, font, lw, head, gap):
    boxes = []
    for name, v in arms.items():
        tip = origin + v; u = v / np.linalg.norm(v); nrm = np.array([-u[1], u[0]])
        base = tip - u * head
        dn.line([tuple(origin), tuple(base)], fill=GREY, width=lw)
        dn.polygon([tuple(tip), tuple(base + nrm * head * 0.36), tuple(base - nrm * head * 0.36)], fill=GREY)
        if abs(u[0]) > 0.5:                                                         # word beside the tip
            anchor = "lm" if u[0] > 0 else "rm"; pos = (tip[0] + np.sign(u[0]) * gap, tip[1])
        else:                                                                       # word above or below the tip
            anchor = "ms" if u[1] < 0 else "mt"; pos = (tip[0], tip[1] + np.sign(u[1]) * gap)
        dn.text(pos, name, font=font, fill=GREY, anchor=anchor); boxes.append(dn.textbbox(pos, name, font=font, anchor=anchor))
    r = lw // 2 + 1; dn.ellipse([origin[0] - r, origin[1] - r, origin[0] + r, origin[1] + r], fill=GREY)
    return boxes


def triad_extent(arms, font, head, gap):
    """Bounding box of a triad drawn at the origin (0, 0)."""
    dn = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    bx = draw_triad(dn, np.zeros(2), arms, font, 1, head, gap)
    pts = np.array([[0, 0]] + [list(v) for v in arms.values()] + [[b[0], b[1]] for b in bx] + [[b[2], b[3]] for b in bx])
    return pts.min(0), pts.max(0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pt", type=float, default=7.0); ap.add_argument("--tag_pt", type=float, default=5.5)
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int)
    a = ap.parse_args()
    Image.MAX_IMAGE_PIXELS = None
    src = Image.open(SRC).convert("RGB"); W, H = src.size; A = np.asarray(src).astype(int)
    px_pt = W / PRINT_W_IN / 72                                    # pixels per point at the printed width
    fpx = int(round(a.pt * px_pt)); font = ImageFont.truetype(ARIAL, fpx); tpx = int(round(a.tag_pt * px_pt)); bold = ImageFont.truetype(ARIAL_BOLD, tpx)
    h_old = TRIAD_WORDS[0]["medial"][3] - TRIAD_WORDS[0]["medial"][1] + 1
    print(f"source {W}x{H}; {px_pt:.1f} px per pt; original lettering about {h_old / 0.716 / px_pt:.1f} pt; new lettering {a.pt} pt = {fpx} px")
    work = src.copy(); dw = ImageDraw.Draw(work)

    # ---- measure before erasing: triads, scale bars, swatch colours, region tags
    arms = []
    for bx, words in zip(TRIADS, TRIAD_WORDS):
        g = triad_geometry(A[bx[1]:bx[3], bx[0]:bx[2]].max(2) < 150, words); arms.append(g)
        print("triad arms (px, x right, y down):", {k: tuple(np.round(v, 1)) for k, v in g.items()})
    bars = []
    for bx in BARS:
        black = A[bx[1]:bx[3], bx[0]:bx[2]].max(2) < 60
        runs = black.sum(1); rows = np.where(runs > 0.5 * runs.max())[0]; cols = np.where(black[rows].all(0))[0]
        bars.append((bx[0] + cols.min(), bx[0] + cols.max() + 1, len(rows)))
        print(f"scale bar: x {bars[-1][0]}-{bars[-1][1]} ({bars[-1][1] - bars[-1][0]} px), {bars[-1][2]} px thick")
    sw, sw_edge = [], []
    for i in range(3):
        sw.append(tuple(int(v) for v in A[2338 + 55 * i, 70]))
        s = A[2322 + 55 * i: 2356 + 55 * i, 40:104].reshape(-1, 3); sw_edge.append(tuple(int(v) for v in s[np.argmax(s.max(1) - s.min(1))]))
    print("swatch fill", sw, "edge", sw_edge)
    black = A.max(2) < 70; lab, _ = ndi.label(ndi.binary_dilation(black, iterations=8)); tags = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 60 <= w <= 130 and 45 <= h <= 60 and 400 < sl[0].start and sl[0].stop < 2300:
            sub = A[sl].reshape(-1, 3); tint = np.median(sub[sub.max(1) > 150], 0)
            if tint.min() > 200:                                   # a tag is a light box; an outline fragment is not
                tags.append(dict(cx=(sl[1].start + sl[1].stop) // 2, cy=(sl[0].start + sl[0].stop) // 2, w=w, tint=tuple(int(v) for v in tint)))
    assert len(tags) == 4, f"expected four region tags, found {len(tags)}"
    for pane, (wide_name, narrow_name) in ((0, ("cMF", "cLF")), (1, ("MT", "LT"))):   # in each pane the tag with the M is the wider one
        tp = sorted([t for t in tags if (t["cx"] >= PANE) == bool(pane)], key=lambda t: -t["w"]); assert len(tp) == 2
        tp[0]["name"], tp[1]["name"] = wide_name, narrow_name

    # ---- erase the small lettering, redraw the tags
    for bx in TRIADS + [KEY_BOX] + BARS:
        dw.rectangle(bx, fill="white")
    for t in tags:
        l, tt, r, b = dw.textbbox((t["cx"], t["cy"]), t["name"], font=bold, anchor="mm")
        px_, py_ = int(0.26 * tpx), int(0.22 * tpx)
        dw.rectangle([l - px_, tt - py_, r + px_, b + py_], fill=t["tint"]); dw.text((t["cx"], t["cy"]), t["name"], font=bold, fill="black", anchor="mm")
        print(f"tag {t['name']} at ({t['cx']}, {t['cy']}), tint {t['tint']}, box {r - l + 2 * px_}x{b - tt + 2 * py_} px")

    # ---- new canvas
    new = Image.new("RGB", (W, H + TOP + BOTTOM), "white"); new.paste(work, (0, TOP)); dn = ImageDraw.Draw(new)
    ink = np.asarray(new).min(2) < 250
    head, gap, lw, k_arrow = int(0.55 * fpx), int(0.22 * fpx), max(int(round(0.075 * fpx)), 5), 2.0
    for g, right in zip(arms, (PANE - 20, W - 20)):
        g2 = {k: v * k_arrow for k, v in g.items()}; lo, hi = triad_extent(g2, font, head, gap)
        origin = np.array([right - hi[0], 14 - lo[1]])
        x0, y0, x1, y1 = [int(v) for v in (origin[0] + lo[0], origin[1] + lo[1], origin[0] + hi[0] + 1, origin[1] + hi[1] + 1)]
        over = int(ink[y0:y1, x0:x1].sum())
        print(f"triad box ({x0}, {y0})-({x1}, {y1}); pixels of the rendering inside the box: {over}")
        assert over == 0, "the triad would cover part of the rendering: raise TOP"
        draw_triad(dn, origin, g2, font, lw, head, gap)
    pitch, sx, sy = int(fpx * 1.32), 40, TOP + 2420                                  # key: three rows at the lower left
    for i, t in enumerate(KEY_TEXT):
        y = sy + i * pitch; sw_w, sw_h = int(1.5 * fpx), int(0.86 * fpx)
        dn.rectangle([sx, y, sx + sw_w, y + sw_h], fill=sw[i], outline=sw_edge[i], width=5)
        dn.text((sx + sw_w + int(0.45 * fpx), y + sw_h // 2), t, font=font, fill=GREY, anchor="lm")
    key_right = max(dn.textbbox((sx + int(1.95 * fpx), 0), t, font=font, anchor="lm")[2] for t in KEY_TEXT)
    over = int(ink[sy - 10: sy + 3 * pitch, sx: key_right + 10].sum())
    print(f"key box x {sx}-{key_right}, y {sy}-{sy + 3 * pitch}; pixels of the rendering inside: {over}")
    assert over == 0 and sy + 3 * pitch < H + TOP + BOTTOM, "key overlaps the rendering or runs off the canvas"
    by = TOP + H + BOTTOM - 50                                                       # scale bars with a larger label
    for xa, xb, th in bars:
        dn.rectangle([xa, by - th, xb - 1, by - 1], fill="black")
        dn.text(((xa + xb) // 2, by - th - int(0.22 * fpx)), "10 mm", font=font, fill="black", anchor="ms")
    print(f"new canvas {new.size}; printed height at {PRINT_W_IN} in wide: {new.size[1] / new.size[0] * PRINT_W_IN:.2f} in")
    if a.dry_run:
        print("[dry_run] not saved"); return
    OUT.parent.mkdir(parents=True, exist_ok=True); new.save(OUT, dpi=(W / PRINT_W_IN, W / PRINT_W_IN)); print("wrote", OUT)


if __name__ == "__main__":
    main()
