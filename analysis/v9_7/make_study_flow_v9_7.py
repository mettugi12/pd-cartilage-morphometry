"""v9.7 — Figure 1 (study design and analysis sets), requested by Reviewer 1 (point 7).

Four panels: (a) segmentation dataset, (b) longitudinal set, (c) same-visit pairs, (d) public manual DESS
segmentations (thickness-definition check and validation of the interpolation). Every count is computed from the data: cohort file,
results/v9_7_qc_flags.csv, results/v9_7_{prog,nonprog}_{qcpass,primary}.csv, the segmentation split
(knee-mr-seg/training/create_splits.py + IW_GT), v9.5/results/v9_4b_cs61_regional.csv,
v9.3/results/v9_3_zib_mindist_pd.csv and results/v9_7_sparse_input_heldout.csv.

2026-12-30: panel b starts at the knees of the cohort file (180 per arm) and shows the eight per arm without a
required MRI visit; panel d has two branches and names the 35-knee thickness-definition check.

Drawn as a plain flow diagram at final print size (180 mm wide, Arial 7 pt, black lines, no fill colours): boxes
are sized to their text, exclusions leave the main column to the right.

Output: ../manuscript/figures/Figure1_study_flow.{png,pdf}      Usage: python make_study_flow_v9_7.py [--dry_run] [--n_run N]
"""
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIG = HERE.parent / "manuscript" / "figures"
STUDY = HERE.parent.parent
COHORT = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v3.2/cohort/cohort_v33_combined.csv")
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
sys.path.insert(0, str(STUDY.parent.parent / "Repos" / "knee-mr-seg" / "training"))


def counts():
    import create_splits as cs
    si = cs.load_split_info()
    oai_dev = sum(1 for x in si["train"] + si["val"] if re.match(r"9\d{6}_", x)); dev = len(si["train"]) + len(si["val"])
    seg_k = {(int(m.group(1)), m.group(2)) for f in os.listdir(IW_GT) for m in [re.match(r"(\d{7})_IW_TSE_(LEFT|RIGHT)", f)] if m}
    segp = {k[0] for k in seg_k}
    t = pd.read_csv(STUDY / "v9" / "results" / "v9_1_seg_test_percase.csv").drop_duplicates("case")
    part = lambda c: c.split("_")[0] if re.fullmatch(r"9\d{6}", c.split("_")[0]) else c.split("_")[1]
    devp = {part(x) for x in si["train"] + si["val"]}
    t["indep"] = ~t.case.map(part).isin(devp)
    out = {"seg": dict(dev=dev, dev_oai=oai_dev, dev_hosp=dev - oai_dev, test=len(t), test_oai=int((t.source == "OAI").sum()),
                       test_hosp=int((t.source == "hospital").sum()), indep=int(t.indep.sum()),
                       indep_oai=int((t.indep & (t.source == "OAI")).sum()), indep_hosp=int((t.indep & (t.source == "hospital")).sum()),
                       oai_scans=len(seg_k), oai_part=len(segp))}
    coh = pd.read_csv(COHORT); fl = pd.read_csv(RES / "v9_7_qc_flags.csv")
    prim_keys = set()
    for arm, cohort, tag in (("progressor", "progressor", "prog"), ("stable", "nonprogressor", "nonprog")):
        a = fl[fl.arm == arm]; q = pd.read_csv(RES / f"v9_7_{tag}_qcpass.csv"); p = pd.read_csv(RES / f"v9_7_{tag}_primary.csv")
        out[arm] = dict(defined=int((coh.cohort == cohort).sum()), processed=len(a), fail=int(a.icp_fail.sum()), qc_pass=int(a.qc_pass_primary.sum()),
                        one=len(q), seg=len(q) - len(p), primary=len(p))
        assert set(q[q.pid.isin(segp)].pid) == set(q.pid) - set(p.pid)
        prim_keys |= set(zip(p.pid, p.side))
    out["primary_participants"] = len({k[0] for k in prim_keys})
    c = pd.read_csv(STUDY / "v9.5" / "results" / "v9_4b_cs61_regional.csv"); ck = set(zip(c.pid, c.side))
    out["pairs"] = dict(n=len(c), expert=int(c[[x for x in c if x.startswith("eck75_")]].notna().any(axis=1).sum()),
                        in_seg=len(ck & seg_k), clean=len(ck - seg_k), overlap=len(ck & prim_keys))
    e4 = pd.read_csv(RES / "v9_7_sparse_input_heldout.csv"); e4 = e4[(e4.cond == "every4") & (e4.set == "zib_unseen")]
    z35 = pd.read_csv(STUDY / "v9.3" / "results" / "v9_3_zib_mindist_pd.csv"); assert not z35.duplicated(["pid", "side"]).any()
    out["public"] = dict(eligible=len(e4), aside=int(e4.dense_cMF.isna().sum()), used=int(e4.dense_cMF.notna().sum()), check=len(z35))
    return out


FS = 7.0                    # pt, at final size
LW = 0.6
PAD = 0.055                 # inch, text to box edge
LH = FS * 1.28 / 72         # line height, inch


RULE = "#8c8c8c"                          # the rules that part the panels


class Flow:
    """Boxes sized to their wrapped text, in inch coordinates (origin bottom left)."""

    def __init__(self, W, H):
        plt.rcParams.update({"font.family": "Arial", "font.size": FS, "pdf.fonttype": 42})
        self.fig = plt.figure(figsize=(W, H)); self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, H); self.ax.axis("off"); self.r = self.fig.canvas.get_renderer()

    def _w(self, s, bold=False):
        t = self.ax.text(0, 0, s, fontsize=FS, fontweight="bold" if bold else "normal")
        w = t.get_window_extent(self.r).width / self.fig.dpi; t.remove(); return w

    def wrap(self, text, width, bold_first=False):
        lines = []
        for k, para in enumerate(text.split("\n")):
            cur = ""
            for word in para.split(" "):
                cand = (cur + " " + word).strip()
                if cur and self._w(cand, bold_first and k == 0) > width:
                    lines.append((cur, bold_first and k == 0)); cur = word
                else:
                    cur = cand
            lines.append((cur, bold_first and k == 0))
        return lines

    def box(self, x, top, w, text, bold_first=False):
        for a, b in ((" mm", "\u00a0mm"), ("> ", ">\u00a0"), ("n = ", "n\u00a0=\u00a0"), ("Fig. ", "Fig.\u00a0"), ("Table S", "Table\u00a0S"), ("Tables 2 and 3", "Tables\u00a02\u00a0and\u00a03")):
            text = text.replace(a, b)           # keep these on one line
        lines = self.wrap(text, w - 2 * PAD, bold_first); h = len(lines) * LH + 2 * PAD
        self.ax.add_patch(Rectangle((x, top - h), w, h, fc="white", ec="black", lw=LW))
        for i, (s, b) in enumerate(lines):
            self.ax.text(x + PAD, top - PAD - (i + 0.5) * LH, s, ha="left", va="center", fontsize=FS, fontweight="bold" if b else "normal")
        return dict(x=x, top=top, w=w, h=h, bottom=top - h, cx=x + w / 2, cy=top - h / 2, right=x + w)

    def line(self, xs, ys, head=False):
        if head:
            self.ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                             arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.16", color="black", lw=LW, shrinkA=0, shrinkB=0))
            xs, ys = xs[:-1], ys[:-1]
        if len(xs) > 1:
            self.ax.plot(xs, ys, color="black", lw=LW, solid_capstyle="butt")

    def down(self, a, b, x=None):
        x = a["cx"] if x is None else x; self.line([x, x], [a["bottom"], b["top"]], head=True)

    def aside(self, a, b, side_box, x=None):
        """Exclusion: a horizontal arrow leaves the line between a and b at the height of the side box."""
        x = a["cx"] if x is None else x; self.line([x, side_box["x"]], [side_box["cy"], side_box["cy"]], head=True)

    def letter(self, x, y, s):
        self.ax.text(x, y, s, fontsize=9, fontweight="bold", ha="left", va="bottom")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int)
    a = ap.parse_args()
    c = counts(); print(c)
    s, p, pr, st, pub = c["seg"], c["pairs"], c["progressor"], c["stable"], c["public"]
    # the flow starts at the knees of the cohort file (180 + 180); 8 knees per arm lacked a required MRI visit in the archive
    W, H = 7.09, 7.35                       # 180 mm wide
    f = Flow(W, H); G = 0.20                # vertical gap between boxes
    XL, XR, CW = 0.04, 3.70, 3.35           # left and right cell, cell width (0.31 in between them for the rule)
    MW, SW = 1.74, 1.50                     # main column and side (exclusion) box widths
    top = H - 0.24

    # ---- a: segmentation dataset
    f.letter(XL, top + 0.03, "a")
    b0 = f.box(XL, top - 0.02, CW, f"Segmentation dataset\nSagittal PD/IW fat-suppressed scans with manual labels (n = {s['dev'] + s['test']})", True)
    hw = (CW - 0.18) / 2
    y1 = b0["bottom"] - G - 0.08
    b1 = f.box(XL, y1, hw, f"Training and validation (n = {s['dev']})\n{s['dev_oai']} OAI, {s['dev_hosp']} hospital")
    b2 = f.box(XL + CW - hw, y1, hw, f"Held-out test (n = {s['test']})\n{s['test_oai']} OAI, {s['test_hosp']} hospital")
    ym = b0["bottom"] - (G + 0.08) / 2
    f.line([b0["cx"], b0["cx"]], [b0["bottom"], ym]); f.line([b1["cx"], b2["cx"]], [ym, ym])
    f.line([b1["cx"], b1["cx"]], [ym, b1["top"]], head=True); f.line([b2["cx"], b2["cx"]], [ym, b2["top"]], head=True)
    e = f.box(XL, b2["bottom"] - G, hw, f"Excluded (n = {s['test'] - s['indep']})\nParticipant has another scan in training or validation")
    b3 = f.box(XL + CW - hw, e["cy"] - G, hw, f"Participant-independent test (n = {s['indep']})\n{s['indep_oai']} OAI, {s['indep_hosp']} hospital\nSegmentation accuracy (Supplementary Table S1)")
    f.down(b2, b3); f.line([b2["cx"], e["right"]], [e["cy"], e["cy"]], head=True)
    bottom_a = b3["bottom"]

    # ---- b: longitudinal set
    f.letter(XR, top + 0.03, "b")
    q0 = f.box(XR, top - 0.02, CW, f"Longitudinal set\nOAI knees with expert manual DESS measurements at baseline and 48 months\n{pr['defined']} radiographic progressors, {st['defined']} radiographically stable knees", True)
    xm = XR + MW / 2                        # the flow runs down the left column
    xs = XR + CW - SW                       # side boxes end at the right edge of the full-width boxes
    e0 = f.box(xs, q0["bottom"] - 0.05, SW, f"Excluded: PD/IW examination of one or both visits not in the archive\n{pr['defined'] - pr['processed']} progressors, {st['defined'] - st['processed']} stable")
    qp = f.box(XR, e0["bottom"] - 0.05, MW, f"Processed\n{pr['processed']} progressors, {st['processed']} stable")
    e1 = f.box(xs, qp["bottom"] - 0.05, SW, f"Excluded by registration quality control (surface distance > 2 mm or translation > 30 mm)\n{pr['fail']} progressors, {st['fail']} stable")
    q1 = f.box(XR, e1["bottom"] - 0.05, MW, f"Passed quality control\n{pr['qc_pass']} progressors, {st['qc_pass']} stable")
    e2 = f.box(xs, q1["bottom"] - 0.05, SW, f"Excluded: second knee of a participant within an arm\n{pr['qc_pass'] - pr['one']} progressors, {st['qc_pass'] - st['one']} stable")
    q2 = f.box(XR, e2["bottom"] - 0.05, MW, f"One knee per participant in each arm\n{pr['one']} progressors, {st['one']} stable")
    e3 = f.box(xs, q2["bottom"] - 0.05, SW, f"Excluded: participant in the segmentation dataset\n{pr['seg']} progressors, {st['seg']} stable")
    n = pr["primary"] + st["primary"]
    q3 = f.box(XR, e3["bottom"] - 0.05, CW, f"Primary longitudinal set\n{pr['primary']} progressors, {st['primary']} stable ({n} knees of {c['primary_participants']} participants)\nRegional thickness at both visits (Fig. 3) and 48-month change (Tables 2 and 3, Fig. 4)", True)
    for u, v, ex in ((q0, qp, e0), (qp, q1, e1), (q1, q2, e2), (q2, q3, e3)):
        f.down(u, v, x=xm); f.line([xm, ex["x"]], [ex["cy"], ex["cy"]], head=True)
    bottom_b = q3["bottom"]

    # ---- c: same-visit pairs
    y_rule = min(bottom_a, bottom_b) - 0.16
    top2 = y_rule - 0.34
    f.letter(XL, top2 + 0.03, "c")
    r0 = f.box(XL, top2 - 0.02, CW, f"Same-visit pairs\nOAI knees with PD/IW and DESS examinations at the 48-month visit and an in-house manual DESS segmentation, one knee per participant (n = {p['n']})", True)
    y1 = r0["bottom"] - G - 0.08
    r1 = f.box(XL, y1, hw, f"PD/IW scan outside the segmentation dataset (n = {p['clean']})\nThickness maps: automated PD/IW against in-house manual DESS (Fig. 5)")
    r2 = f.box(XL + CW - hw, y1, hw, f"PD/IW scan in the segmentation dataset, with a manual PD/IW label (n = {p['in_seg']})\nManual PD/IW against manual DESS thickness (Supplementary Table S8)")
    ym = r0["bottom"] - (G + 0.08) / 2
    f.line([r0["cx"], r0["cx"]], [r0["bottom"], ym]); f.line([r1["cx"], r2["cx"]], [ym, ym])
    f.line([r1["cx"], r1["cx"]], [ym, r1["top"]], head=True); f.line([r2["cx"], r2["cx"]], [ym, r2["top"]], head=True)

    # ---- d: public manual DESS segmentations: thickness-definition check and validation of the interpolation
    f.letter(XR, top2 + 0.03, "d")
    d0 = f.box(XR, top2 - 0.02, CW, "Public manual DESS segmentations\nOAI DESS examinations segmented manually in a public dataset", True)
    y1 = d0["bottom"] - G - 0.08
    d1 = f.box(XR, y1, hw, f"Thickness-definition check (n = {pub['check']})\nBaseline knees with an expert reading: thickness of the public segmentation against the expert reference (Supplementary Methods)")
    d3 = f.box(XR + CW - hw, y1, hw, f"Validation of the interpolation (n = {pub['used']})\n{pub['eligible']} segmentations not used in pipeline development, from participants in no other set; {pub['aside']} excluded, region not defined (Supplementary Table S9)")
    ym = d0["bottom"] - (G + 0.08) / 2
    f.line([d0["cx"], d0["cx"]], [d0["bottom"], ym]); f.line([d1["cx"], d3["cx"]], [ym, ym])
    f.line([d1["cx"], d1["cx"]], [ym, d1["top"]], head=True); f.line([d3["cx"], d3["cx"]], [ym, d3["top"]], head=True)
    lowest = min(r1["bottom"], r2["bottom"], d1["bottom"], d3["bottom"])
    # partition between the four panels: one vertical and one horizontal rule
    xr = (XL + CW + XR) / 2
    f.ax.plot([xr, xr], [lowest - 0.02, H - 0.06], color=RULE, lw=0.5, solid_capstyle="butt", zorder=0)
    f.ax.plot([XL, XR + CW], [y_rule, y_rule], color=RULE, lw=0.5, solid_capstyle="butt", zorder=0)
    print(f"panel bottoms a {bottom_a:.2f}, b {bottom_b:.2f}; lowest box bottom {lowest:.2f} in (figure height {H} in)")
    assert 0.03 < lowest < 0.25, f"set the figure height H to about {H - lowest + 0.08:.2f} in"
    out = FIG / "Figure1_study_flow.png"
    if a.dry_run:
        print("[dry_run] not saved:", out); return
    FIG.mkdir(parents=True, exist_ok=True)
    f.fig.savefig(out, dpi=600, facecolor="white"); f.fig.savefig(out.with_suffix(".pdf"), facecolor="white"); plt.close(f.fig); print(f"[ok] {out}")


if __name__ == "__main__":
    main()
