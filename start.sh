#!/usr/bin/env bash
set -eo pipefail
FUSION_SERVICE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$FUSION_SERVICE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
FUSION_PYTHON="$FUSION_SERVICE_ROOT/.venv/bin/python"
if [[ ! -x "$FUSION_PYTHON" ]]; then echo 'Run ./bootstrap.sh first.' >&2; exit 2; fi
exec "$FUSION_PYTHON" -m fusion.launch "$@"
