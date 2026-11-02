#!/usr/bin/env bash
set -eo pipefail
FUSION_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
cd "$FUSION_BUILD_ROOT"
/usr/bin/python3 -m venv --system-site-packages .venv
export PYTHONNOUSERSITE=1 PIP_QUIET=1
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
cmake --fresh -S gazebo/command_watchdog -B gazebo/command_watchdog/build
cmake --build gazebo/command_watchdog/build -j2
cmake --fresh -S gazebo/contact_audit -B gazebo/contact_audit/build
cmake --build gazebo/contact_audit/build -j2
cp gazebo/contact_audit/build/libcontact_audit.so experiments/frozen_v9/assets/libcontact_audit.so
g++ -O3 -shared -fPIC neural/lif_kernel.cc -o neural/_lif_kernel.so
g++ -O3 -shared -fPIC -ffp-contract=off support/rate_kernel.cc -o support/_rate_kernel.so
.venv/bin/python -m fusion.doctor
