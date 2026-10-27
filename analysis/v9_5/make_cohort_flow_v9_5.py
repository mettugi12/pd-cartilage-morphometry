"""v9.5 cohort-flow figure (Supplementary Figure S1) — the two longitudinal arms (unchanged from v9.3) plus a separate
branch for the 61 same-visit PD/IW + DESS pairs that feed Figure 3 and Table S5 (v9.5.4: was Tables S9–S10). Footer: primary set → Tables 1–3,
Figures 4–5 (was "Figures 3–5" in the v9.3 figure, outdated since v9.5 made the map Figure 3).

Counts are computed from the data, never typed in:
  longitudinal arms  E:/ cohort file (knees defined per arm), ../../v9/results/v9_qc_flags.csv (processed / ICP flags),
                     ../../v9/results/v9_{prog,nonprog}_qcpass.csv (one knee per subject),
                     ../../v9.4/results/v9_4b_{prog,nonprog}_leakfree.csv (primary set)
  same-visit pairs   ../results/v9_4b_cs61_regional.csv (n, expert reading = any eck75_* value, depth-SR pool flag),
                     overlap with the primary set from the leak-free CSVs
Output: ../manuscript/figures/FigureS1_cohort_flow.png
Usage: python make_cohort_flow_v9_5.py [--dry_run]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIGDIR = HERE.parent / "manuscript" / "figures"
STUDY = HERE.parent.parent
V9RES = STUDY / "v9" / "results"
V94RES = STUDY / "v9.4" / "results"
COHORT = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v3.2/cohort/cohort_v33_combined.csv")
N_REVIEWED, N_ADDED = 43, 18          # Methods: 43 radiologist-reviewed pairs + 18 added for KL 0–1 and 4 (checked against in_pool below)


def counts():
    coh = pd.read_csv(COHORT)
    defined = {"progressor": int((coh.cohort == "progressor").sum()), "stable": int((coh.cohort == "nonprogressor").sum())}
    flags = list(csv.DictReader(open(V9RES / "v9_qc_flags.csv", encoding="utf-8")))
    out = {}
    for arm, tag in (("progressor", "prog"), ("stable", "nonprog")):
        a = [f for f in flags if f["arm"] == arm]
        prim = pd.read_csv(V94RES / f"v9_4b_{tag}_leakfree.csv")
        out[arm] = {"defined": defined[arm], "processed": len(a), "icp_fail": sum(f["icp_fail"] == "True" for f in a),
                    "qc_pass": sum(f["qc_pass_primary"] == "True" for f in a),
                    "final": len(list(csv.DictReader(open(V9RES / f"v9_{tag}_qcpass.csv", encoding="utf-8")))),
                    "primary": len(prim), "primary_keys": set(zip(prim.pid, prim.side))}
    cs = pd.read_csv(RESULTS / "v9_4b_cs61_regional.csv")
    keys = set(zip(cs.pid, cs.side))
    out["pairs"] = {"n": len(cs), "expert": int(cs[[c for c in cs if c.startswith("eck75_")]].notna().any(axis=1).sum()),
                    "in_pool": int(cs.in_pool.sum()), "pool_free": int((~cs.in_pool).sum()),
                    "overlap": len(keys & (out["progressor"]["primary_keys"] | out["stable"]["primary_keys"]))}
    assert out["pairs"]["in_pool"] == N_REVIEWED and out["pairs"]["pool_free"] == N_ADDED, out["pairs"]
    return out


def box(ax, x, y, w, h, text, fc="#f4f6f9", ec="#444", fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); a = ap.parse_args()
    c = counts()
    print({k: {kk: vv for kk, vv in v.items() if kk != "primary_keys"} for k, v in c.items()})
    fig, ax = plt.subplots(figsize=(16.2, 7.0))
    ax.set_xlim(0, 16.2); ax.set_ylim(1.25, 8.2); ax.axis("off")

    # longitudinal arms (left two columns)
    box(ax, 0.3, 7.3, 9.8, 0.7,
        "Longitudinal arms: OAI knees with 48-month follow-up\n"
        "sagittal intermediate-weighted (PD/IW) fat-suppressed TSE at 00m and 48m\n"
        "expert manual DESS (Chondrometrics) readings available for all knees", fc="#e8eef7", bold=True, fs=9)
    cols = {"progressor": 0.3, "stable": 5.4}
    titles = {"progressor": "Radiographic medial-JSW progressors", "stable": "JSW-stable knees"}
    w = 4.7
    for arm, x in cols.items():
        k = c[arm]
        box(ax, x, 6.15, w, 0.65, f"{titles[arm]}\ncohort file: n = {k['defined']}", fc="#e8eef7", bold=True, fs=8.5)
        arrow(ax, x + w / 2, 6.15, 5.75)
        box(ax, x, 5.0, w, 0.7, f"both timepoints in archive & segmented\nn = {k['processed']}  ({k['defined'] - k['processed']} missing series)", fs=8.5)
        arrow(ax, x + w / 2, 5.0, 4.6)
        box(ax, x, 3.6, w, 1.0, f"outcome-independent QC: registration\nnon-convergence (ASSD > 2 mm or\n|t| > 30 mm): excluded {k['icp_fail']}  →  n = {k['qc_pass']}",
            fc="#fff4e6", fs=8.5)
        arrow(ax, x + w / 2, 3.6, 3.15)
        box(ax, x, 2.25, w, 0.9,
            f"one knee per subject (seed 42): n = {k['final']}\nexcl. depth-network training-pool participants (−{k['final'] - k['primary']})\n"
            f"PRIMARY analysis set: n = {k['primary']}", fc="#e9f5ec", bold=True, fs=8.5)

    # same-visit pairs (right column)
    p = c["pairs"]; x, w2 = 10.5, 5.5
    ax.plot([10.3, 10.3], [2.2, 8.05], color="#999", lw=0.8, ls=(0, (4, 4)))
    box(ax, x, 6.85, w2, 1.2,
        "Same-visit PD/IW + DESS pairs (48-month visit)\nwith in-house manual 11-structure DESS segmentation,\nall reviewed slice by slice\n"
        f"n = {p['n']} ({N_REVIEWED} from the depth-network development pool\n+ {N_ADDED} added outside it for KL 0–1 and 4)", fc="#e8eef7", bold=True, fs=8.5)
    # two parallel branches: label check (33) | thickness-map comparison (61)
    wb = (w2 - 0.3) / 2
    for xb in (x + wb / 2, x + w2 - wb / 2):
        ax.annotate("", xy=(xb, 5.35), xytext=(x + w2 / 2, 6.85), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
    box(ax, x, 4.2, wb, 1.15,
        f"in-house DESS segmentation\nvs expert reference values\nat the same visit\nn = {p['expert']}", fs=8.5)
    box(ax, x + w2 - wb, 4.2, wb, 1.15,
        f"thickness-map comparison\nautomated PD/IW vs in-house\nDESS segmentation\nn = {p['n']}  (Figure 3, Table S5)", fc="#e9f5ec", bold=True, fs=8.5)
    box(ax, x, 2.9, w2, 1.0,
        f"{p['in_pool']} knees in / {p['pool_free']} outside the depth-network\ndevelopment pool, reported separately;\n"
        f"{p['overlap']} knee also in the primary set; no longitudinal data from this set", fc="white", ec="#999", fs=8)

    ax.text(8.1, 1.5, f"Primary analysis set (n = {c['progressor']['primary'] + c['stable']['primary']}) feeds Tables 1–3 and Figures 4–5; "
            f"the {p['n']} same-visit pairs feed Figure 3 and Table S5.", ha="center", fontsize=8.5, color="gray")

    out = FIGDIR / "FigureS1_cohort_flow.png"
    if a.dry_run:
        print("[dry_run] not saved:", out); return
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
