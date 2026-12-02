#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
root=runs/drosonav_v2_2_perfect
mkdir -p "$root/logs"
exec 9>"$root/evaluation.lock"
flock -x 9
py=.venv/bin/python
run() {
    local stage="$1"
    shift
    echo "$(date -Is) start $stage"
    "$@" >>"$root/logs/$stage.log" 2>&1
    echo "$(date -Is) finished $stage"
}
archive="$root/DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz"
if [[ -s $archive ]]; then exit 0; fi
if [[ ! -s "$root/t1_go2w_sensitivity_v2.json" ]]; then run go2w "$py" -u -m workstation.perfect_go2w; fi
if [[ ! -s "$root/t1_mechanism_cases_v2.json" ]]; then run phase1 "$py" -u -m workstation.perfect_phase1; fi
if [[ ! -s "$root/t2_endpoints.json" ]]; then run phase2 "$py" -u -m workstation.perfect_tier2 phase2; fi
if [[ ! -s "$root/t2_supplementary_blind300.json" ]]; then run phase3 "$py" -u -m workstation.perfect_tier2 phase3; fi
if [[ ! -s "$root/t1_compute_v2.json" ]]; then
    run pilot_inputs "$py" -u -m workstation.perfect_compute capture
    run phase4 "$py" -u -m workstation.perfect_idle
fi
run phase5 "$py" -u -m workstation.perfect_finish
