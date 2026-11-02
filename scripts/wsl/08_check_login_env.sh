#!/usr/bin/env bash
# Check that a login shell (what `wsl -d Ubuntu-24.04` starts) gets the ROS 2 environment.
set -o pipefail

echo "user=$(id -un) shell=$(getent passwd "$(id -un)" | cut -d: -f7)"
ls -l "$HOME/.profile" "$HOME/.bashrc" 2>&1

if grep -q 'bashrc' "$HOME/.profile" 2>/dev/null; then
  echo ".profile sources .bashrc: yes"
else
  echo ".profile sources .bashrc: NO -> adding it"
  cat >> "$HOME/.profile" <<'EOF'

# Load .bashrc for interactive-style environments (ROS 2 setup, GPU backend)
if [ -n "$BASH_VERSION" ] && [ -f "$HOME/.bashrc" ]; then
  . "$HOME/.bashrc"
fi
EOF
fi

echo "== login shell check =="
bash -lc 'echo "ROS_DISTRO=${ROS_DISTRO:-unset}"; command -v ros2 || echo "ros2: missing"; command -v gz || echo "gz: missing"; echo "MESA=${MESA_LOADER_DRIVER_OVERRIDE:-unset}"; ros2 pkg list 2>/dev/null | wc -l'
