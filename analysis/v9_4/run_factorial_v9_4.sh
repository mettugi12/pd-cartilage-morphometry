#!/bin/bash
# 2026-10-05 — one-factor-removed variants of the v9_4b specification (shortest-distance thickness) for Supplementary Table S7.
# Pipeline-level variants need a rerun; expert-side variants are built by make_expert_variants_v9_4.py.
# 12 resumable shards per variant, at most $JOBS at a time: with 16 processes on a 15-GB machine most knees were
# skipped with MemoryError (2026-10-05), so concurrency is capped and every variant gets a second pass that fills in skipped knees.
export PYTHONIOENCODING=utf-8
PY=~/miniconda3/envs/colab/python.exe
cd "$(dirname "$0")"
N=12
JOBS=${JOBS:-4}
run () {
  tag=$1; shift
  echo "=== $tag $(date)"
  for pass in 1 2; do
    seq 1 $N | xargs -P $JOBS -I{} sh -c "$PY run_long_abs_v9_4.py --tag $tag --shard {}/$N $* >> ../results/run_${tag}_shard{}of${N}.log 2>&1"
  done
  $PY run_long_abs_v9_4.py --finalize --tag $tag --base v9_4b \
    && $PY make_frames_v9_4.py --source $tag \
    && $PY endpoints_v9_4.py --source $tag --frame leakfree
  echo "=== done $tag $(date)"
}
run v9_4b_gridband --femur_region grid --bones femur
run v9_4b_covered --covered_area
