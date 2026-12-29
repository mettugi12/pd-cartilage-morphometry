"""v9.7 — sensitivity: primary set without participants who have a manually labelled PD/IW scan in the
segmentation dataset (training, validation or test of the nnU-Net).

Found 2026-12-24: 5 participants (6 knees) of the 151 / 149 primary set are among the 55 OAI participants
of the segmentation dataset (E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT; split from
knee-mr-seg/training/create_splits.py). Writes results/v9_7_endpoints_nosegdev.{json,md} and the frames.

Usage: python segdev_sensitivity_v9_7.py [--n_boot 2000] [--dry_run] [--n_run N]
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE.parent.parent / "v9.4" / "analysis"))
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    import endpoints_v9_4 as ep
    seg = {int(m.group(1)) for f in os.listdir(IW_GT) for m in [re.match(r"(\d{7})_IW_TSE_", f)] if m}
    p = pd.read_csv(RES / "v9_7_prog_primary.csv"); s = pd.read_csv(RES / "v9_7_nonprog_primary.csv")
    drop = pd.concat([p[p.pid.isin(seg)], s[s.pid.isin(seg)]])[["pid", "side", "cohort"]]
    print(f"segmentation-dataset participants: {len(seg)}; primary-set knees dropped: {len(drop)}\n{drop.to_string(index=False)}")
    p = p[~p.pid.isin(seg)].reset_index(drop=True); s = s[~s.pid.isin(seg)].reset_index(drop=True)
    if a.n_run:
        p, s = p.head(a.n_run), s.head(a.n_run)
    E = ep.compute(p, s, a.n_boot)
    md = "# v9.7 endpoints" + ep.digest(E, "nosegdev").split("endpoints", 1)[1]
    print(md[:2500])
    if a.dry_run:
        print("[dry_run] nothing written"); return
    p.to_csv(RES / "v9_7_prog_nosegdev.csv", index=False); s.to_csv(RES / "v9_7_nonprog_nosegdev.csv", index=False)
    (RES / "v9_7_endpoints_nosegdev.json").write_text(json.dumps(E, indent=1, default=float), encoding="utf-8")
    (RES / "v9_7_endpoints_nosegdev.md").write_text(md, encoding="utf-8")
    print("[ok] wrote v9_7_endpoints_nosegdev.{json,md}")


if __name__ == "__main__":
    main()
