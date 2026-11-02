#!/usr/bin/env bash
# Headless Gazebo Harmonic smoke test + WSLg display check.
# NOTE: no `set -u` here, ROS 2 setup.bash uses unbound variables.
set -o pipefail
source /opt/ros/jazzy/setup.bash

echo "DISPLAY=[${DISPLAY:-unset}]"
echo "WAYLAND_DISPLAY=[${WAYLAND_DISPLAY:-unset}]"
echo "XDG_RUNTIME_DIR=[${XDG_RUNTIME_DIR:-unset}]"

WORLD=/opt/ros/jazzy/opt/gz_sim_vendor/share/gz/gz-sim8/worlds/empty.sdf
echo "world=$WORLD"
timeout 240 gz sim -s -r --iterations 100 "$WORLD" > /tmp/gz_smoke.log 2>&1
echo "gz sim exit=$?"
tail -n 8 /tmp/gz_smoke.log

echo "== graphics (WSLg) =="
if command -v glxinfo >/dev/null 2>&1; then
  timeout 30 glxinfo -B 2>&1 | head -n 6
else
  echo "glxinfo not installed"
fi
