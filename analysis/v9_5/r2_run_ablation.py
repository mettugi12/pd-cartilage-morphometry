"""R2 (Sci Rep revision) — ablation A3: the primary pipeline with the depth super-resolution network
replaced by conventional through-plane interpolation (r2_interp_densify.py).

Runs the unchanged v9.4 / v9.5 drivers with one function patched, so cohort, segmentations,
thickness definition, regions, registration and follow-up handling are identical to the paper:
  --set long : v9.4/analysis/run_long_abs_v9_4.py  (344 longitudinal knees, baseline + 48 months)
  --set cs61 : v9.5/analysis/cross_sectional_61_v9_5.py --no_maps  (61 same-visit pairs, regional)
  --set cs61pd : the PD/IW side of the 61 pairs only (regional), written to r2_<method>_cs61_pd.csv;
                 the DESS side is unchanged by the ablation and is taken from v9_4b_cs61_regional.csv
Outputs go to v9.5/results with tag r2_<method> (shards `_r2_<method>_pd_shard<i>of<n>.csv`,
`r2_<method>_long_abs.csv`, `r2_<method>_cs61_regional.csv`). Resumable like the drivers.

Usage:
  python r2_run_ablation.py --set long --method sdf [--shard i/n] [--n_run N] [--dry_run]
  python r2_run_ablation.py --set long --method sdf --finalize      # merge shards onto the v9_4b table
  python r2_run_ablation.py --set cs61 --method sdf [--n_run N] [--dry_run] [--maps]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V94 = HERE.parent.parent / "v9.4"
REPO = r"../../morphometry"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["long", "cs61", "cs61pd"])
    ap.add_argument("--method", default="sdf", choices=["sdf", "nn", "w_deployed", "w_all", "w_oof"],
                    help="sdf / nn: network replaced by interpolation. w_*: cs61pd only, network kept but weights swapped "
                         "(deployed; retrained on all in-house labels; retrained out-of-fold, see r2_oof_modal.py)")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--maps", action="store_true", help="cs61: also write the template maps (slow)")
    a = ap.parse_args()
    tag = f"r2_{a.method}"
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    sys.path.insert(0, str(HERE))
    import r2_interp_densify

    extra = (["--n_run", str(a.n_run)] if a.n_run else []) + (["--dry_run"] if a.dry_run else [])
    if a.set == "long":
        sys.path.insert(0, str(V94 / "analysis"))
        import run_long_abs_v9_4 as drv
        drv.RES = RES
        drv.V93 = V94 / "results" / "v9_4b_long_abs.csv"     # table completed at --finalize (expert columns, knee list)
        if a.finalize:
            drv.finalize(tag, None); return
        r2_interp_densify.install(a.method)
        sys.argv = ["run_long_abs_v9_4.py", "--tag", tag, "--shard", a.shard] + extra
        drv.main()
    elif a.set == "cs61pd":
        import time
        import pandas as pd
        weights_for = None
        if a.method.startswith("w_"):
            import json
            from cartilage_morphometry import pipeline as _pl
            OOF = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/r2/oof")
            deployed = _pl.RECON_WEIGHTS
            fold_of = json.load(open(OOF / "data" / "folds.json"))["fold_of_participant"]

            def weights_for(pid):          # (name, checkpoint) used for this participant
                if a.method == "w_deployed":
                    return "deployed", deployed
                name = f"f{fold_of[str(pid)]}" if (a.method == "w_oof" and str(pid) in fold_of) else "all"
                return name, OOF / "weights" / name / "best.pt"
        else:
            r2_interp_densify.install(a.method)
        from cartilage_morphometry import PipelineConfig
        from cartilage_morphometry.validation import shared_mesh as sm
        cfg = PipelineConfig()
        cfg.thickness_method = "mindist_3d"
        cfg.region_projection = "baseline_grid"; cfg.femur_unwrap = "per_slice"
        cfg.long_followup_handling = "symmetric"; cfg.long_idw_radius_mm = 2.0; cfg.long_denuded_dist_mm = 1.5
        cfg.long_femur_region = "eckstein75"; cfg.long_total_bone_area = True
        pairs = Path(r"E:/Others/KneeMR/Datasets/PD-DESS-Pairs/PD_DESS_pairs/Orig_nii/PD_inference")
        ref = pd.read_csv(RES / "v9_4b_cs61_regional.csv")[["pid", "side"]]
        if a.n_run:
            ref = ref.head(a.n_run)
        out_csv = RES / f"{tag}_cs61_pd.csv"
        rows, done = [], set()
        if out_csv.exists() and not a.dry_run:
            prev = pd.read_csv(out_csv); rows = prev.to_dict("records"); done = set(zip(prev.pid, prev.side))
        t0 = time.time()
        for i, k in enumerate(ref.itertuples(), 1):
            if (k.pid, k.side) in done:
                continue
            f = pairs / f"{k.pid}_IW_TSE_{k.side}.nii.gz"
            rec = {"pid": k.pid, "side": k.side}
            try:
                if weights_for is not None:
                    rec["weights"], ck = weights_for(k.pid)
                    if not Path(ck).exists():
                        raise FileNotFoundError(ck)
                    _pl.RECON_WEIGHTS = Path(ck)
                    _pl.clear_recon_cache()
                    _pl.set_recon_disk_cache_dir(OOF / "recon_cache" / rec["weights"])   # one cache per set of weights
                for bone in ("femur", "tibia"):
                    r = sm.process_long_baseline_grid(f, f, k.side, bone, cfg)
                    for reg in (("cMF", "cLF") if bone == "femur" else ("MT", "LT")):
                        rec[f"pd_{reg}"] = r["baseline_grid_regions"][reg]["00m"]
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {k.pid}_{k.side}: {type(e).__name__}: {e}", flush=True); continue
            rows.append(rec)
            print(f"  [{i}/{len(ref)}] {k.pid}_{k.side} " + " ".join(f"{q}={v:.2f}" for q, v in rec.items() if q.startswith("pd_"))
                  + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if a.dry_run:
                print("[dry_run]", rec); return
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[ok] {out_csv} ({len(rows)} knees)", flush=True)
    else:
        import cross_sectional_61_v9_5 as drv
        r2_interp_densify.install(a.method)
        sys.argv = ["cross_sectional_61_v9_5.py", "--tag", tag] + ([] if a.maps else ["--no_maps"]) + extra
        drv.main()


if __name__ == "__main__":
    main()
