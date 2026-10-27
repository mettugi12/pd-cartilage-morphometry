"""v9.4 — memory-guarded driver for the reruns that feed Supplementary Tables S7 and S9.

On 2026-10-05 sixteen parallel workers exhausted the 15-GB machine and most knees were skipped with MemoryError.
This driver runs the same resumable shard commands as a queue: a new worker starts only while system memory use
is below --start_below percent and fewer than --max_jobs workers are running, so total use stays under ~70 %.
Every shard is queued twice (the second pass fills in knees skipped in the first), then the tables are finalized.

Queue: 1. same-knee thickness-definition test on public DESS masks (v9.3/analysis/zib_thickness_definition_v9_3.py --pd)
       2. v9_4b_gridband  (grid femoral band, femur only)
       3. v9_4b_covered   (cartilage-covered means)

Usage: python run_guarded_v9_4.py [--dry_run] [--n_run N] [--max_jobs 2] [--min_free_gb 2] [--skip_zib]
       --dry_run prints the queue; --n_run N keeps the first N queued commands; --skip_zib omits item 1
       (2026-10-06: the ZIB test was run on its own with --shard 1/1).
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
V93 = HERE.parent.parent / "v9.3"
PY = sys.executable
N = 12      # shards of the longitudinal variants (existing shard files are keyed to 12)
NZ = 4      # shards of the ZIB test


def queue(skip_zib=False):
    q = []
    for _ in ((), (1, 2))[not skip_zib]:
        for i in range(1, NZ + 1):
            q.append((V93 / "analysis", [PY, "zib_thickness_definition_v9_3.py", "--pd", "--n_run", "40", "--shard", f"{i}/{NZ}"],
                      V93 / "results" / f"run_zib_mindist_pd_s{i}.log"))
    for tag, extra in (("v9_4b_gridband", ["--femur_region", "grid", "--bones", "femur"]), ("v9_4b_covered", ["--covered_area"])):
        for _ in (1, 2):
            for i in range(1, N + 1):
                q.append((HERE, [PY, "run_long_abs_v9_4.py", "--tag", tag, "--shard", f"{i}/{N}"] + extra, RES / f"run_{tag}_shard{i}of{N}.log"))
    return q


def finalize(a_skip_zib=False):
    steps = [] if a_skip_zib else [(V93 / "analysis", [PY, "zib_thickness_definition_v9_3.py", "--pd", "--summarize_only"])]
    for tag in ("v9_4b_gridband", "v9_4b_covered"):
        steps += [(HERE, [PY, "run_long_abs_v9_4.py", "--finalize", "--tag", tag, "--base", "v9_4b"]),
                  (HERE, [PY, "make_frames_v9_4.py", "--source", tag]),
                  (HERE, [PY, "endpoints_v9_4.py", "--source", tag, "--frame", "leakfree"])]
    for cwd, cmd in steps:
        print("[finalize]", " ".join(cmd[1:]), flush=True)
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join((r.stdout + r.stderr).strip().splitlines()[-4:]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--max_jobs", type=int, default=2)
    ap.add_argument("--min_free_gb", type=float, default=2.0, help="start a worker only while at least this much memory is free")
    ap.add_argument("--skip_zib", action="store_true")
    a = ap.parse_args()
    q = queue(a.skip_zib)[: a.n_run]
    if a.dry_run:
        for cwd, cmd, log in q:
            print(cwd.name, " ".join(cmd[1:]), "->", log.name)
        print(f"[dry_run] {len(q)} commands; memory now {psutil.virtual_memory().percent:.0f} %"); return
    running, t0, peak = [], time.time(), 0.0
    while q or running:
        running = [(p, name) for p, name in running if p.poll() is None]
        vm = psutil.virtual_memory(); mem = vm.percent; peak = max(peak, mem)
        if q and len(running) < a.max_jobs and vm.available / 2**30 >= a.min_free_gb:
            cwd, cmd, log = q.pop(0)
            p = subprocess.Popen(cmd, cwd=cwd, stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT)
            running.append((p, log.name))
            print(f"[{(time.time() - t0) / 60:6.1f} min] start {log.name} (mem {mem:.0f} %, {len(running)} running, {len(q)} queued)", flush=True)
            time.sleep(45)      # let the worker reach its working size before the next memory check
            continue
        time.sleep(15)
    print(f"[done] queue finished in {(time.time() - t0) / 60:.0f} min; peak memory {peak:.0f} %", flush=True)
    finalize(a.skip_zib)


if __name__ == "__main__":
    import os
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
