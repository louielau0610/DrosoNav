#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=runs/drosonav_v2_2_perfect
mkdir -p "$root/logs"
exec 9>"$root/evaluation.lock"
flock -n 9
.venv/bin/python -u -m workstation.perfect_go2w >>"$root/logs/go2w.log" 2>&1
.venv/bin/python -u -m workstation.perfect_phase1 >>"$root/logs/phase1.log" 2>&1
