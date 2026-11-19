#!/usr/bin/env bash
# Field release layout: this launcher is installed beside the common package.
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
  verify)
    export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
    exec /usr/bin/python3 -m channel_competition.go2w_static_verify static_four_walls_98302.npz
    ;;
  inputs)
    if [[ ${ROS_VERSION:-} != 2 ]]; then
      source /opt/ros/foxy/setup.bash
    fi
    if [[ ${ROS_DISTRO:-} == foxy ]]; then
      export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
    fi
    exec /usr/bin/python3 -m common.go2w_capture --site "${2:-common/go2w_orin_mid360.json}" --check-inputs
    ;;
  site)
    if [[ ${ROS_DISTRO:-foxy} == foxy ]]; then
      export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
    fi
    exec /usr/bin/python3 -m common.go2w_capture --site "${2:-common/go2w_orin_mid360.json}" --check-site
    ;;
  shadow)
    if [[ $# -ne 3 ]]; then
      echo 'Usage: bash run_static.sh shadow SITE.json NEW_PROPOSALS.jsonl' >&2
      exit 2
    fi
    source /opt/ros/foxy/setup.bash
    export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
    /usr/bin/python3 -m common.go2w_capture --site "$2" --output - |
      /usr/bin/python3 -m channel_competition.go2w_shadow --input - --output "$3" --profile static-v21 --intent-seed 0
    ;;
  *)
    echo 'Usage: bash run_static.sh verify | inputs [SITE.json] | site [SITE.json] | shadow SITE.json NEW_PROPOSALS.jsonl' >&2
    exit 2
    ;;
esac
