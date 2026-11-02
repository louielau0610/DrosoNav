#!/usr/bin/env bash
# Verify Python 3.12, ROS 2 Jazzy and Gazebo Harmonic inside the WSL distro.
set -uo pipefail

echo "== OS =="
grep PRETTY_NAME /etc/os-release

echo "== Python =="
/usr/bin/python3 --version

echo "== ROS 2 =="
if [ -f /opt/ros/jazzy/setup.bash ]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
  set -u
  echo "ROS_DISTRO=${ROS_DISTRO:-unset}"
  if command -v ros2 >/dev/null 2>&1; then
    echo "ros2 packages: $(ros2 pkg list 2>/dev/null | wc -l)"
  else
    echo "ros2 CLI missing"
  fi
  /usr/bin/python3 -c "import rclpy, sys; print('rclpy import ok, python', sys.version.split()[0])" || echo "rclpy import FAILED"
  echo "ros_gz_sim: $(ros2 pkg prefix ros_gz_sim 2>/dev/null || echo missing)"
  echo "ros_gz_bridge: $(ros2 pkg prefix ros_gz_bridge 2>/dev/null || echo missing)"
else
  echo "no /opt/ros/jazzy"
fi

echo "== Gazebo =="
if command -v gz >/dev/null 2>&1; then
  gz sim --version
else
  echo "gz not on PATH (source /opt/ros/jazzy/setup.bash)"
fi

echo "== Gazebo headless smoke test =="
WORLD=/usr/share/gz/gz-sim8/worlds/empty.sdf
if [ -f "$WORLD" ]; then
  timeout 120 gz sim -s -r --iterations 50 "$WORLD" >/tmp/gz_smoke.log 2>&1
  echo "exit=$?"
  tail -n 5 /tmp/gz_smoke.log
else
  echo "world file not found: $WORLD"
fi

echo "== user =="
id ubuntu
