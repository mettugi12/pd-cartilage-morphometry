"""v9.5 — Figure 2 repair (2026-10-15): the word "medial" of the tibial orientation triad was clipped at the right edge of
the hand-chosen view saved from the three.js viewer (v9.3/manuscript/figures/Figure2_regions_viewer.html, 2026-10-04).
The view itself is kept; the canvas is widened on the right and the clipped word is painted over and redrawn in the
viewer's font (Arial, 11.5 CSS px × export scale, colour #444, left edge at the original glyph position).

Input : ../manuscript/SciRep_submission_v9_5/Figures/Figure2.png (5760 × 2496, two 2880-px panes)
Output: ../manuscript/figures/Figure2_regions_fixed.png
Usage : python fix_figure2_medial_label_v9_5.py [--pad 110] [--dry_run]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "manuscript" / "SciRep_submission_v9_5" / "Figures" / "Figure2.png"
OUT = HERE.parent / "manuscript" / "figures" / "Figure2_regions_fixed.png"
FONT = r"C:/Windows/Fonts/arial.ttf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=int, default=110, help="white columns added on the right (px)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    im = Image.open(SRC).convert("RGB"); W, H = im.size
    g = np.asarray(im.convert("L"))
    # the triad sits in the top-right 7 % × 12 % of the right pane; its text is grey (#444), the bone is lighter
    x0, y0 = int(0.93 * W), 0
    reg = g[y0:int(0.12 * H), x0:] < 160
    # components touching the right border = the clipped letters; they fix the text rows
    cols_touch = reg[:, -1]
    rows = np.where(cols_touch)[0]
    assert rows.size, "no dark pixel touches the right edge: nothing is clipped"
    r0, r1 = rows.min(), rows.max()
    band = reg[max(r0 - 3, 0): r1 + 4]
    # column runs inside the text rows: the last run (ending at the border) is the text, the run before it the arrowhead
    occ = band.any(0)
    runs, start = [], None
    for i, v in enumerate(occ):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, len(occ) - 1))
    # letters of one word are separated by small gaps; merge runs closer than 12 px, then take the last merged run
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 12:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    tx0 = x0 + merged[-1][0]
    # full height of the word (ascenders of 'd', 'l' and the dot of 'i'): every dark pixel right of the word's left edge,
    # limited to rows near the clipped letters so the arrow shafts higher up are not counted
    text_rows = np.where(reg[max(r0 - 40, 0): r1 + 12, merged[-1][0]:].any(1))[0] + max(r0 - 40, 0)
    ty0, ty1 = int(text_rows.min()), int(text_rows.max())
    h_glyph = ty1 - ty0 + 1                      # 'd', 'l' ascender height ≈ 0.72 × font size for Arial
    size = int(round(h_glyph / 0.72))
    print(f"clipped word: left edge x={tx0}, rows {ty0}–{ty1} (glyph height {h_glyph} px) → Arial {size} px; canvas {W}×{H} → {W + a.pad}×{H}")
    font = ImageFont.truetype(FONT, size)
    new = Image.new("RGB", (W + a.pad, H), "white"); new.paste(im, (0, 0))
    dr = ImageDraw.Draw(new)
    dr.rectangle([tx0 - 2, ty0 - 6, W + a.pad, ty1 + 8], fill="white")      # erase the clipped letters
    dr.text((tx0, ty1 + 1), "medial", font=font, fill="#444444", anchor="ls")
    bbox = dr.textbbox((tx0, ty1 + 1), "medial", font=font, anchor="ls")
    assert bbox[2] < W + a.pad - 4, f"word still clipped: bbox {bbox}, raise --pad"
    print(f"redrawn 'medial' bbox {bbox}")
    if a.dry_run:
        print("[dry_run] not saved"); return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new.save(OUT, dpi=(600, 600)); print("wrote", OUT)


if __name__ == "__main__":
    main()
