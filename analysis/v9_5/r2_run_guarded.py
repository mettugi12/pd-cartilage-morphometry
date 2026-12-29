"""R2 — memory-guarded queue for the ablation reruns (same idea as v9.4/analysis/run_guarded_v9_4.py).

A worker starts only while at least --min_free_gb of memory is available and fewer than --max_jobs
are running. Every longitudinal shard is queued twice (the second pass refills knees skipped in the
first), then the table is finalized. Logs: ../results/run_r2_<method>_<set>_<shard>.log

Queue (per --methods): cs61 regional for each method, then the longitudinal shards.
Usage: python r2_run_guarded.py [--methods sdf,nn] [--long_methods sdf] [--shards 6] [--max_jobs 2]
                                [--min_free_gb 2.5] [--dry_run] [--n_run N]
  --dry_run prints the queue; --n_run N keeps only the first N queued commands.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="sdf,nn", help="methods for the 61 pairs")
    ap.add_argument("--long_methods", default="sdf", help="methods for the 344 longitudinal knees")
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--max_jobs", type=int, default=2)
    ap.add_argument("--min_free_gb", type=float, default=2.5)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    q = []
    for m in [x for x in a.methods.split(",") if x]:
        q.append(([PY, "r2_run_ablation.py", "--set", "cs61", "--method", m], RES / f"run_r2_{m}_cs61.log"))
    lm = [x for x in a.long_methods.split(",") if x]
    for m in lm:
        for _ in (1, 2):
            for i in range(1, a.shards + 1):
                q.append(([PY, "r2_run_ablation.py", "--set", "long", "--method", m, "--shard", f"{i}/{a.shards}"],
                          RES / f"run_r2_{m}_long_shard{i}of{a.shards}.log"))
    q = q[: a.n_run]
    if a.dry_run:
        for cmd, log in q:
            print(" ".join(cmd[1:]), "->", log.name)
        print(f"[dry_run] {len(q)} commands; memory now {psutil.virtual_memory().percent:.0f} %"); return
    running, t0, peak = [], time.time(), 0.0
    while q or running:
        running = [(p, n) for p, n in running if p.poll() is None]
        vm = psutil.virtual_memory(); peak = max(peak, vm.percent)
        if q and len(running) < a.max_jobs and vm.available / 2**30 >= a.min_free_gb:
            cmd, log = q.pop(0)
            p = subprocess.Popen(cmd, cwd=HERE, stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT)
            running.append((p, log.name))
            print(f"[{(time.time() - t0) / 60:6.1f} min] start {log.name} (mem {vm.percent:.0f} %, {len(running)} running, {len(q)} queued)", flush=True)
            time.sleep(60)          # let the worker reach its working set before the next start decision
            continue
        time.sleep(15)
    print(f"[done] {(time.time() - t0) / 60:.1f} min, peak memory {peak:.0f} %", flush=True)
    if a.n_run is None:
        for m in lm:
            r = subprocess.run([PY, "r2_run_ablation.py", "--set", "long", "--method", m, "--finalize"], cwd=HERE,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print((r.stdout + r.stderr).strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
