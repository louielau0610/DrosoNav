#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
root=runs/drosonav_v2_2_perfect
out="$root/bc_ppo_ft"
mkdir -p "$out"
exec 9<"$root/evaluation.lock"
flock -x 9
py=.venv/bin/python
if [[ ! -s "$out/endpoints.json" ]]; then
    "$py" -m pytest -q -p no:cacheprovider tests/test_perfect_supplement.py::test_bc_ppo_ft_actor_schedule_and_fixed_budget >>"$out/test_schedule.log" 2>&1
    "$py" -u -m workstation.perfect_bc_ft train
fi
if [[ ! -s "$out/metrics.json" ]]; then
    "$py" -u -m workstation.perfect_bc_ft evaluate
fi
"$py" -m pytest -q -p no:cacheprovider >>"$out/pytest_final.log" 2>&1
"$py" -u -m workstation.perfect_bc_ft finish
