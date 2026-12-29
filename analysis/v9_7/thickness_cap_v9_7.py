"""R2 (Sci Rep revision), v9.7 — how often the 6-mm thickness limit is reached (Reviewer 1, point 12),
on the shape-based interpolation pipeline and the v9.7 primary set (146 / 148).

In `mindist_3d` the per-vertex thickness is limited with `min(thickness, 6 mm)`: values are capped,
not excluded. This script counts, on a seeded random sample of primary-set knees (both visits,
femur and tibia), the bone-surface vertices under cartilage and those at the limit, and reports
the upper tail of the per-vertex distribution.

No trained between-section model is involved. Output: ../results/v9_7_thickness_cap.{csv,md}
Usage: python thickness_cap_v9_7.py [--n_knees 40] [--n_run N] [--dry_run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V95A = HERE.parent.parent / "v9.5" / "analysis"
REPO = r"../../morphometry"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_knees", type=int, default=40)
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, REPO); sys.path.insert(0, str(V95A))
    from cartilage_morphometry import PipelineConfig
    from cartilage_morphometry import pipeline as _pipeline
    from cartilage_morphometry.validation import shared_mesh as sm
    from cartilage_morphometry.validation.api import _patch_disk_cache_path_unique
    from cartilage_morphometry.validation.cohorts import DEFAULT_RECON_CACHE_DIR, load_v33_cohort
    _pipeline.set_recon_disk_cache_dir(DEFAULT_RECON_CACHE_DIR)
    _patch_disk_cache_path_unique()
    cfg = PipelineConfig()
    import r2_interp_densify; r2_interp_densify.install("sdf")
    cfg.thickness_method = "mindist_3d"
    cap = float(cfg.max_thickness_mm)

    prim = pd.concat([pd.read_csv(RES / f"v9_7_{arm}_primary.csv")[["pid", "side"]] for arm in ("prog", "nonprog")])
    prim = prim.sample(n=min(a.n_knees, len(prim)), random_state=42)
    if a.n_run:
        prim = prim.head(a.n_run)
    keep = {(int(r.pid), str(r.side)) for r in prim.itertuples()}
    cases = [c for c in load_v33_cohort(progressor_only=False) if (int(c.pid), str(c.side)) in keep]
    rows = []
    for i, c in enumerate(cases, 1):
        for visit, path in (("00m", c.seg_00m_path), ("48m", c.seg_48m_path)):
            for bone in ("femur", "tibia"):
                try:
                    _, _, _, _, th = sm._build_thickness(path, c.side, "pd", bone, cfg)
                except Exception as e:  # noqa: BLE001
                    print(f"  [skip] {c.pid}_{c.side} {visit} {bone}: {type(e).__name__}: {e}", flush=True); continue
                t = np.asarray(th); t = t[t > 0]
                rows.append(dict(pid=int(c.pid), side=c.side, visit=visit, bone=bone, n_vertices=int(len(t)),
                                 n_at_cap=int((t >= cap - 1e-3).sum()), n_over_5mm=int((t > 5.0).sum()), n_over_4mm=int((t > 4.0).sum()),
                                 p999=float(np.percentile(t, 99.9)) if len(t) else np.nan, vmax=float(t.max()) if len(t) else np.nan))
            _pipeline.clear_recon_cache()
        import gc; gc.collect()
        if not a.dry_run:   # written after every knee: a stopped run keeps what it has
            pd.DataFrame(rows).to_csv(RES / "v9_7_thickness_cap.csv", index=False)
        print(f"  [{i}/{len(cases)}] {c.pid}_{c.side}", flush=True)
    d = pd.DataFrame(rows)
    L = ["# v9.7 — the 6-mm thickness limit (shape-based interpolation)", "",
         "Implementation: `thickness = min(thickness, 6.0 mm)` per bone-surface vertex (capped, not excluded).", "",
         f"Sample: {d[['pid', 'side']].drop_duplicates().shape[0]} primary-set knees (seed 42), baseline and 48 months.", "",
         "| Bone | surfaces | vertices under cartilage | at the 6-mm limit | > 5 mm | > 4 mm | surfaces with any vertex at the limit | largest value (mm) | median 99.9th percentile (mm) |",
         "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    kk = d.groupby(["pid", "side"]).n_at_cap.sum()
    L.insert(5, f"Knees with any vertex at the limit: {int((kk > 0).sum())} of {len(kk)}."); L.insert(6, "")
    for bone, g in list(d.groupby("bone")) + [("both", d)]:
        n = g.n_vertices.sum()
        L.append(f"| {bone} | {len(g)} | {n} | {g.n_at_cap.sum()} ({100 * g.n_at_cap.sum() / n:.4f}%) | {g.n_over_5mm.sum()} ({100 * g.n_over_5mm.sum() / n:.4f}%) | "
                 f"{g.n_over_4mm.sum()} ({100 * g.n_over_4mm.sum() / n:.3f}%) | {int((g.n_at_cap > 0).sum())} | {g.vmax.max():.2f} | {g.p999.median():.2f} |")
    print("\n".join(L))
    if a.dry_run:
        print("[dry_run] nothing written"); return
    d.to_csv(RES / "v9_7_thickness_cap.csv", index=False)
    (RES / "v9_7_thickness_cap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", RES / "v9_7_thickness_cap.md")


if __name__ == "__main__":
    main()
