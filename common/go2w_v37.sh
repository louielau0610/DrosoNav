#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runtime="${GO2W_RUNTIME:-$HOME/go2w_static_v21_01/runtime}"
case "${1:-}" in
  verify)
    export PYTHONPATH="$root:$runtime${PYTHONPATH:+:$PYTHONPATH}"
    exec /usr/bin/python3 -m channel_competition.go2w_field_verify "$root/first_trial"
    ;;
  infer)
    if [[ $# != 2 ]]; then echo 'Usage: bash run_v37.sh infer NEW_PROPOSALS < FRAMES' >&2; exit 2; fi
    export PYTHONPATH="$root:$runtime${PYTHONPATH:+:$PYTHONPATH}"
    exec /usr/bin/python3.8 -m channel_competition.go2w_shadow --input - --output "$2" --profile field-v37 --intent-seed 0
    ;;
  shadow|drive)
    if [[ $# != 3 ]]; then
      echo 'Usage: bash run_v37.sh shadow SITE NEW_PROPOSALS | drive LIVE_PROPOSALS NEW_LOG' >&2
      exit 2
    fi
    if [[ -z "${ROS_DISTRO:-}" ]]; then source /opt/ros/foxy/setup.bash; fi
    if [[ "$1" == shadow ]]; then
      # Host capture and inference. Container capture may be piped separately to host infer.
      export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
      if [[ "$ROS_DISTRO" == foxy ]]; then export PYTHONPATH="$root:$runtime:$PYTHONPATH"; fi
      /usr/bin/python3 -m common.go2w_capture --site "$2" --output - |
        PYTHONPATH="$root:$runtime" /usr/bin/python3.8 -m channel_competition.go2w_shadow \
          --input - --output "$3" --profile field-v37 --intent-seed 0
    else
      export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
      exec /usr/bin/python3 -m common.go2w_route_drive "$2" "$3"
    fi
    ;;
  *)
    echo 'Usage: bash run_v37.sh verify | infer NEW_PROPOSALS | shadow SITE NEW_PROPOSALS | drive LIVE_PROPOSALS NEW_LOG' >&2
    exit 2
    ;;
esac
