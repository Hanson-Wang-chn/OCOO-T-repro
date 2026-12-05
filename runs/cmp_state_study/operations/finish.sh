#!/usr/bin/env bash
set -eu
ops=runs/cmp_state_study/operations
export TZ=Asia/Shanghai OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=8
until awk -F '\t' 'END {exit !($2 == "test" && $3 == "0")}' "$ops/phases.tsv"; do
    sleep 20
done
.venv/bin/python "$ops/publish_results.py"
date -Is > "$ops/report_complete"
