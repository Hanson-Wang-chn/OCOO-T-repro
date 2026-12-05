#!/usr/bin/env bash
set -u
cd /home/dataset-assist-0/whs/ocoo-t || exit 1
export TZ=Asia/Shanghai
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 POLARS_MAX_THREADS=8 PYTHONUNBUFFERED=1
ops=runs/cmp_state_study/operations
attempt=$(date '+%Y%m%dT%H%M%S%z')
for stage in "$@"; do
    args=()
    if [[ "$stage" == train ]]; then args+=(--workers 4); fi
    logfile="$ops/$attempt-$stage.log"
    printf '%s\t%s\tstart\t%s\n' "$(date -Is)" "$stage" "$logfile" >> "$ops/phases.tsv"
    .venv/bin/python scripts/cmp_state_study.py "$stage" "${args[@]}" > "$logfile" 2>&1
    status=$?
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$stage" "$status" "$logfile" >> "$ops/phases.tsv"
    if (( status != 0 )); then exit "$status"; fi
done
