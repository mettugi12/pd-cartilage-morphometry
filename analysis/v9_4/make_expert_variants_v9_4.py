"""v9.4 — reference-side variants of the v9_4b table (no pipeline rerun).

Automated (pd_*) columns come from ../results/v9_4b_long_abs.csv; the expert (eck_*) columns are taken from the
v9.3 variant tables, which differ only in which OAI reading projects supply the reference:

  v9_4b_allprj   expert = all reading projects averaged          (v9.3/results/v9_3_allprj_long_abs.csv)
  v9_4bex22      expert = projects 66 and 09B only (22/22b out)  (v9.3/results/v9_3ex22_long_abs.csv; knees without
                                                                   such a reading are dropped)

Output: ../results/<tag>_long_abs.csv, then run make_frames_v9_4.py / endpoints_v9_4.py / cross_sectional_abs_v9_4.py
with --source <tag>.

Usage: python make_expert_variants_v9_4.py [--dry_run] [--n_run N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V93 = HERE.parent.parent / "v9.3" / "results"
VARIANTS = {"v9_4b_allprj": "v9_3_allprj_long_abs.csv", "v9_4bex22": "v9_3ex22_long_abs.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    pdt = pd.read_csv(RES / "v9_4b_long_abs.csv")
    if a.n_run:
        pdt = pdt.head(a.n_run)
    eck_cols = [c for c in pdt.columns if c.startswith("eck_")]
    for tag, src in VARIANTS.items():
        ex = pd.read_csv(V93 / src)[["pid", "side"] + eck_cols]
        out = pdt.drop(columns=eck_cols).merge(ex, on=["pid", "side"], how="inner")[list(pdt.columns)]
        print(f"{tag}: {len(out)} knees (automated from v9_4b, expert from {src}); "
              f"mean expert cMF change {out.eck_cMF_d.mean() * 1000:.0f} um")
        if a.dry_run:
            print(out.head(3).to_string()); continue
        out.to_csv(RES / f"{tag}_long_abs.csv", index=False)
        print("wrote", RES / f"{tag}_long_abs.csv")


if __name__ == "__main__":
    main()
