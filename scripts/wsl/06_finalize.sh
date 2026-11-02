#!/usr/bin/env bash
# Finalize the ubuntu user environment and print a summary.
set -o pipefail

BASHRC="$HOME/.bashrc"
if ! grep -q '/opt/ros/jazzy/setup.bash' "$BASHRC" 2>/dev/null; then
  cat >> "$BASHRC" <<'EOF'

# ROS 2 Jazzy
if [ -f /opt/ros/jazzy/setup.bash ]; then
  . /opt/ros/jazzy/setup.bash
fi
EOF
  echo "added ROS 2 setup to ~/.bashrc"
else
  echo "~/.bashrc already sources ROS 2"
fi

source /opt/ros/jazzy/setup.bash
echo "== summary =="
echo "user=$(id -un) home=$HOME"
echo "python=$(python3 --version 2>&1)"
echo "ROS_DISTRO=$ROS_DISTRO packages=$(ros2 pkg list 2>/dev/null | wc -l)"
echo "gz=$(gz sim --version 2>&1 | head -n 1)"
echo "ros_gz_bridge=$(ros2 pkg prefix ros_gz_bridge 2>/dev/null || echo missing)"
echo "== disk =="
df -h / | tail -n 1
echo "== workspace mount =="
ls -ld /mnt/c/Users/86138/Desktop/MaleCNS
