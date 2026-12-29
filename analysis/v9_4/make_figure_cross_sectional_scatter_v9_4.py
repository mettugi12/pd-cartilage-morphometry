"""Candidate Figure 3 (v9.4): automated PD/IW regional thickness against the expert manual
DESS reference, pooled visits, 260 primary-set knees (520 points).

Top row (a–c): scatter with identity line and Passing–Bablok fit (no error-ratio
assumption). Bottom row (d–f): Bland–Altman with regression-based bias and 95% limits
(difference regressed on the mean; limits = fit ± 1.96 × residual SD; Bland & Altman 1999).
Progressors blue, stable knees grey. OLS slope and constant limits are kept in the JSON.

Manuscript Figure 3 since 2026-10-09 (the constant-limits Bland–Altman became Supplementary Fig. S5).

Inputs : ../results/<source>_long_abs.csv ; v9/results QC-pass lists ; pool folder
Outputs: ../manuscript/figures/Figure3_regional_abs_scatter.png (+ .json stats)

Usage: python make_figure_cross_sectional_scatter_v9_4.py [--source v9_4b] [--dry_run] [--n_run N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cross_sectional_abs_v9_4 import RES, FIG, V9RES, pool_pids, ccc

PANELS = [("MFTC", "Medial femorotibial compartment"), ("cMF", "Central medial femur"), ("MT", "Medial tibia")]
BLUE, GREY = "#1f77b4", "#7f7f7f"


def passing_bablok(x, y):
    """Passing–Bablok regression (1983): median of pairwise slopes with sign correction."""
    n = len(x)
    i, j = np.triu_indices(n, 1)
    dx, dy = x[j] - x[i], y[j] - y[i]
    keep = dx != 0
    s = dy[keep] / dx[keep]
    s = s[s != -1]
    s.sort()
    K = int((s < -1).sum())
    N = len(s)
    if N % 2:
        b = s[(N + 1) // 2 + K - 1]
    else:
        b = 0.5 * (s[N // 2 + K - 1] + s[N // 2 + K])
    a = float(np.median(y - b * x))
    return float(b), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="v9_4b")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()

    d = pd.read_csv(RES / f"{a.source}_long_abs.csv")
    d["pid"] = d.pid.astype(int)
    keep = pd.concat([pd.read_csv(V9RES / "v9_prog_qcpass.csv")[["pid", "side"]],
                      pd.read_csv(V9RES / "v9_nonprog_qcpass.csv")[["pid", "side"]]])
    d = d.merge(keep, on=["pid", "side"], how="inner")
    d = d[~d.pid.isin(pool_pids())].reset_index(drop=True)
    if a.n_run:
        d = d.head(a.n_run)
    n_knee = len(d)

    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.9), dpi=600)
    stats = {"n_knees": n_knee}
    for k, (reg, title) in enumerate(PANELS):
        x = np.r_[d[f"eck_{reg}_00m"], d[f"eck_{reg}_48m"]].astype(float)
        y = np.r_[d[f"pd_{reg}_00m"], d[f"pd_{reg}_48m"]].astype(float)
        arm = np.r_[d.cohort.to_numpy(), d.cohort.to_numpy()]
        m = np.isfinite(x) & np.isfinite(y)
        x, y, arm = x[m], y[m], arm[m]
        prog = arm == "progressor"
        sl, ic = np.polyfit(x, y, 1)
        pb_b, pb_a = passing_bablok(x, y)
        r = float(np.corrcoef(x, y)[0, 1])
        diff, mean = y - x, (x + y) / 2
        bias, sd = float(diff.mean()), float(diff.std(ddof=1))
        # Bland–Altman 1999: regression of the difference on the mean, limits = fit ± 1.96 × residual SD
        b1, b0 = np.polyfit(mean, diff, 1)
        resid_sd = float((diff - (b0 + b1 * mean)).std(ddof=2))
        r_dm = float(np.corrcoef(mean, diff)[0, 1])
        stats[reg] = dict(n_points=int(m.sum()), r=r, ccc=float(ccc(y, x)), ols_slope=float(sl), ols_intercept=float(ic),
                          pb_slope=pb_b, pb_intercept=pb_a, bias=bias, loa_lo=bias - 1.96 * sd, loa_hi=bias + 1.96 * sd,
                          ratio_means=float(y.mean() / x.mean()),
                          ba_slope=float(b1), ba_intercept=float(b0), ba_r=r_dm, ba_resid_sd=resid_sd, ba_reg_loa_halfwidth=1.96 * resid_sd)

        # ---- top: scatter + Passing–Bablok
        ax = axes[0, k]
        lo, hi = 0.0, float(np.ceil(max(x.max(), y.max()) * 2) / 2)
        ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=0.7, ls=":", zorder=1, label="Identity")
        ax.scatter(x[~prog], y[~prog], s=5, c=GREY, alpha=0.55, linewidths=0, zorder=2, label="Stable")
        ax.scatter(x[prog], y[prog], s=5, c=BLUE, alpha=0.55, linewidths=0, zorder=3, label="Progressor")
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, pb_a + pb_b * xx, color="k", lw=1.0, zorder=4, label="Regression fit (a–c Passing–Bablok; d–f difference on mean)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("Expert manual DESS (mm)", fontsize=7)
        if k == 0:
            ax.set_ylabel("Automated PD/IW (mm)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.text(0.03, 0.97, f"r = {r:.2f}\nslope {pb_b:.2f}", transform=ax.transAxes, fontsize=6, va="top", ha="left")

        # ---- bottom: Bland–Altman with regression-based bias and limits
        ax = axes[1, k]
        ax.axhline(0, color="#bbbbbb", lw=0.5, zorder=1)
        ax.scatter(mean[~prog], diff[~prog], s=5, c=GREY, alpha=0.55, linewidths=0, zorder=2)
        ax.scatter(mean[prog], diff[prog], s=5, c=BLUE, alpha=0.55, linewidths=0, zorder=3)
        mm = np.array([mean.min(), mean.max()])
        fit = b0 + b1 * mm
        ax.plot(mm, fit, color="k", lw=1.0, zorder=4)
        ax.plot(mm, fit + 1.96 * resid_sd, color="k", lw=0.7, ls="--", zorder=4, label="95% limits of agreement")
        ax.plot(mm, fit - 1.96 * resid_sd, color="k", lw=0.7, ls="--", zorder=4)
        ax.set_xlabel("Mean of methods (mm)", fontsize=7)
        if k == 0:
            ax.set_ylabel("Automated PD/IW − expert DESS (mm)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.text(0.03, 0.04, f"mean diff {bias:+.2f} mm\nslope {b1:+.2f} mm/mm".replace("-", "−"), transform=ax.transAxes, fontsize=6, va="bottom", ha="left")
    for k, ax in enumerate(axes.ravel()):
        ax.text(-0.16, 1.05, "abcdef"[k], transform=ax.transAxes, fontsize=10, fontweight="bold")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    hl = dict(zip(l0 + l1, h0 + h1))
    order = ["Progressor", "Stable", "Identity", "Regression fit (a–c Passing–Bablok; d–f difference on mean)", "95% limits of agreement"]
    leg = fig.legend([hl[o] for o in order], order, loc="lower center", ncol=5, fontsize=6, frameon=False,
                     bbox_to_anchor=(0.5, -0.005), markerscale=2.2, handlelength=2.2, columnspacing=1.2)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout(w_pad=0.6, h_pad=1.0, rect=(0, 0.035, 1, 1))

    print(json.dumps(stats, indent=1))
    if a.dry_run:
        print("[dry_run] nothing written"); return
    FIG.mkdir(exist_ok=True)
    out = FIG / "Figure3_regional_abs_scatter.png"
    fig.savefig(out, dpi=600); plt.close(fig)
    (FIG / "Figure3_regional_abs_scatter.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
