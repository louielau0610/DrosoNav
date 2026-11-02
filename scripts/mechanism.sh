#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /opt/ros/jazzy/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$1" == check ]]; then
    exec .venv/bin/python analysis/mechanism_check.py
fi
exec .venv/bin/python -m fusion.gazebo_acceptance --manifest "profiles/experiments/nav_mechanism_v1/$1.json" --out "results/nav_mechanism_v1/$1_20261026" "${@:2}"
