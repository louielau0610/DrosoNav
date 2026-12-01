#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
run=${1:?Usage: bash phase1_static.sh NEW_SESSION_DIRECTORY SECONDS}
seconds=${2:?Specify the acquisition window in seconds including alignment}
field_args=()
if [[ $# -eq 3 ]]; then
    field_args=(--field-site "$(realpath -e -- "$3")")
elif [[ $# -gt 3 ]]; then
    echo "Usage: bash phase1_static.sh NEW_SESSION_DIRECTORY SECONDS [MEASURED_SITE_JSON]" >&2
    exit 2
fi
test "${ROS_DISTRO:-}" = foxy || { echo "Source the onboard ROS 2 Foxy sensor environment first." >&2; exit 2; }
mkdir -p -- "$(dirname "$run")"
mkdir -- "$run"
run=$(cd "$run" && pwd)
cd "$root"
export ROS_DOMAIN_ID=37 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$root/xt16.fastdds.xml"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Four online CPUs in 15 W mode. Pin the two application processes to disjoint sets.
PYTHONPATH="$root/kiss38:$root${PYTHONPATH:+:$PYTHONPATH}" taskset -c 1,2 python3.8 xt16_odometry.py \
    --static-capture "$run" --seconds "$seconds" --policy-ready "$run/policy_ready" \
    --capture-fd 3 "${field_args[@]}" 3>&1 >"$run/sensor.log" 2>&1 |
    tee -p "$run/capture.jsonl" |
    PYTHONPATH="$root/policy39:$root" taskset -c 3 python3.9 -m channel_competition.go2w_shadow \
        --profile field-flynav-core --checkpoint channel_competition/models/flynav_core/flynav_core_v2_s101.pt \
        --runtime "$root/flynav_core_v2_s101.ts" --backend torchscript \
        --warmup-sample "$root/sample_mid360.jsonl" --ready-file "$run/policy_ready" \
        --intent-seed 0 --live-clock --input - --output "$run/proposals.jsonl" 2>"$run/shadow.log"
