"""v9.7 — the sparse-input experiment of sparse_input_heldout_v9_7.py on Modal (one container per knee).

The per-knee work is `sparse_input_heldout_v9_7.process_knee`, imported unchanged; only the locations of the bone
templates, the network weights and the dense labels differ. Results of this route are written to their own file,
`../results/v9_7_sparse_input_heldout_modal.csv`, and are never mixed with the rows of the local run. Before a
condition is reported from this route, run `--cond every4 --spread 8 --compare`: it repeats eight knees of the
local every4 run here and prints the largest difference from the local values.

Volume `pdvdess-sparse-heldout`:  /dense/<case_id>.nii.gz   /atlas/*.vtk   /weights/11class_RECON_best.pt
(dense manual DESS label volumes of OAI knees; no images, no hospital data)

Usage (from this folder):
    PYTHONIOENCODING=utf-8 python -m modal run modal_sparse_input_heldout_v9_7.py --upload --dry-run --n-run 1
    PYTHONIOENCODING=utf-8 python -m modal run modal_sparse_input_heldout_v9_7.py --cond every4 --spread 8 --compare
    PYTHONIOENCODING=utf-8 python -m modal run modal_sparse_input_heldout_v9_7.py --cond slab5
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("pdvdess-sparse-heldout")
vol = modal.Volume.from_name("pdvdess-sparse-heldout", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1", "libxrender1", "libglib2.0-0", "libxext6", "libsm6")
    .pip_install("torch==2.5.1", "numpy==1.26.4", "scipy==1.15.3", "scikit-image==0.25.2", "scikit-learn==1.7.2", "nibabel==5.3.2",
                 "pyvista==0.47.1", "vtk==9.5.2", "pandas==2.3.3", "matplotlib", "tqdm")
)
if modal.is_local():
    REPOS = HERE.parents[3] / "Repos"
    image = (image
             .add_local_dir(str(REPOS / "cartilage-morphometry" / "cartilage_morphometry"), "/root/cartilage_morphometry", ignore=["**/__pycache__"])
             .add_local_dir(str(REPOS / "knee-mr-seg" / "knee_mr_seg"), "/root/knee_mr_seg", ignore=["**/__pycache__"])
             .add_local_file(str(HERE / "sparse_input_heldout_v9_7.py"), "/root/analysis/sparse_input_heldout_v9_7.py")
             .add_local_file(str(HERE.parents[1] / "v9.5" / "analysis" / "r2_dsr_input_experiment.py"), "/root/analysis/r2_dsr_input_experiment.py")
             .add_local_file(str(HERE.parents[1] / "v9.5" / "analysis" / "r2_interp_densify.py"), "/root/analysis/r2_interp_densify.py"))


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=3600, volumes={"/data": vol}, max_containers=20)
def process(job: dict) -> dict:
    import sys
    import traceback
    from types import SimpleNamespace
    t0 = time.time()
    sys.path.insert(0, "/root/analysis"); sys.path.insert(0, "/root")
    import sparse_input_heldout_v9_7 as H
    from cartilage_morphometry import pipeline as P
    for bone in ("femur", "tibia"):
        P.TEMPLATE_PATHS[bone] = Path(f"/data/atlas/{bone}_template_full_with_subch.vtk")
    P.RECON_WEIGHTS = Path("/data/weights/11class_RECON_best.pt")
    k = SimpleNamespace(**{q: job[q] for q in ("set", "case_id", "pid", "side", "network", "pipe_side")})
    try:
        rec = H.process_knee(k, job["cond"], Path(f"/data/dense/{k.case_id}.nii.gz"), Path(f"/tmp/{job['cond']}/{k.case_id}_seg.nii.gz"))
        rec = {q: (v.item() if hasattr(v, "item") else v) for q, v in rec.items()}
    except Exception as e:  # noqa: BLE001
        rec = dict(case_id=k.case_id, cond=job["cond"], error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


@app.local_entrypoint()
def main(cond: str = "slab5", n_run: int = 0, spread: int = 0, dry_run: bool = False, upload: bool = False, compare: bool = False):
    import sys
    import pandas as pd
    sys.path.insert(0, str(HERE))
    import sparse_input_heldout_v9_7 as H
    S, _ = H.build_sets()
    S = S[S.set.isin(["inhouse", "zib_unseen"])].sort_values(["set", "pid"])
    if spread:
        S = pd.concat([S[S.set == "inhouse"].head(spread // 2), S[S.set == "zib_unseen"].head(spread - spread // 2)])
    if n_run:
        S = S.head(n_run)
    out = H.RES / "v9_7_sparse_input_heldout_modal.csv"
    prev = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["case_id", "cond"])
    done = set(zip(prev.case_id, prev.cond))
    todo = S[[(c, cond) not in done for c in S.case_id]] if not dry_run else S
    print(f"[modal] cond={cond}: {len(S)} knees, {len(S) - len(todo)} already in {out.name}, {len(todo)} to run", flush=True)
    if upload:
        P = H._libs()[3]                                   # local paths of the templates and the weights
        with vol.batch_upload(force=True) as b:
            for bone in ("femur", "tibia"):
                b.put_file(str(P.TEMPLATE_PATHS[bone]), f"/atlas/{bone}_template_full_with_subch.vtk")
            b.put_file(str(P.RECON_WEIGHTS), "/weights/11class_RECON_best.pt")
            allS, _ = H.build_sets()
            for k in allS[allS.set.isin(["inhouse", "zib_unseen"])].itertuples():
                b.put_file(str(H.dense_path(k)), f"/dense/{k.case_id}.nii.gz")
        print("[modal] uploaded templates, weights and dense labels", flush=True)
    if not len(todo):
        return
    jobs = [dict(set=k.set, case_id=k.case_id, pid=int(k.pid), side=k.side, network=k.network, pipe_side=k.pipe_side, cond=cond) for k in todo.itertuples()]
    t0 = time.time(); rows, bad, secs = [], [], 0.0
    for i, r in enumerate(process.map(jobs, order_outputs=False), 1):
        secs += r.pop("seconds", 0.0)
        if "error" in r:
            bad.append(r); print(f"  [skip] knee {i}: {r['error']}\n{r['trace']}", flush=True); continue
        rows.append(r)
        print(f"  [{i}/{len(jobs)}] {r['set']} cMF d {r['dense_cMF']:.2f} i {r['sdf_cMF']:.2f} n {r['recon_cMF']:.2f} | MT d {r['dense_MT']:.2f} i {r['sdf_MT']:.2f} n {r['recon_MT']:.2f}"
              f" | FC dice i {r['sdf_dice_femur_cart']:.3f} n {r['recon_dice_femur_cart']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"[modal] {len(rows)} done, {len(bad)} skipped; wall {(time.time() - t0) / 60:.1f} min; container time {secs / 3600:.2f} h "
          f"(~${secs / 3600 * 0.95:.2f} at T4 + 4 cores + 16 GiB)", flush=True)
    d = pd.DataFrame(rows)
    if compare and len(d):
        loc = pd.read_csv(H.OUT); j = d.merge(loc[loc.cond == cond], on=["case_id", "cond"], suffixes=("", "_local"))
        cols = [c for c in d.columns if c.startswith(("dense_", "sdf_", "recon_")) and "shift" not in c]
        print(f"[compare] {len(j)} knees also in the local run; largest absolute difference Modal - local:")
        for grp in ("dense_", "sdf_", "recon_"):
            for kind, sel in (("thickness (mm)", lambda c: "dice" not in c), ("Dice", lambda c: "dice" in c)):
                cc = [c for c in cols if c.startswith(grp) and sel(c)]
                if cc:
                    print(f"  {grp[:-1]:5s} {kind:15s} {max((j[c] - j[c + '_local']).abs().max() for c in cc):.4f}")
    if dry_run:
        print(d.drop(columns=["case_id"], errors="ignore").round(3).to_string()); return
    pd.concat([prev, d], ignore_index=True).to_csv(out, index=False)
    print(f"[modal] wrote {out}", flush=True)
