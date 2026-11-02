#!/usr/bin/env bash
# Step 2/2: switch apt to TUNA mirrors, add ROS 2 Jazzy repo, install ROS + Gazebo Harmonic.
# Run as root inside the Ubuntu-24.04 distribution.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

TUNA_UBUNTU="http://mirrors.tuna.tsinghua.edu.cn/ubuntu/"
TUNA_ROS="http://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu/"

echo "==> point ubuntu.sources at TUNA"
sed -i -E "s#^URIs: http://archive\.ubuntu\.com/ubuntu/#URIs: ${TUNA_UBUNTU}#" /etc/apt/sources.list.d/ubuntu.sources
sed -i -E "s#^URIs: http://security\.ubuntu\.com/ubuntu/#URIs: ${TUNA_UBUNTU}#" /etc/apt/sources.list.d/ubuntu.sources
sed -i -E "s#^URIs: https://mirrors\.tuna\.tsinghua\.edu\.cn/ubuntu/#URIs: ${TUNA_UBUNTU}#" /etc/apt/sources.list.d/ubuntu.sources
grep -E '^(Types|URIs|Suites|Components)' /etc/apt/sources.list.d/ubuntu.sources

echo "==> ROS 2 signing key"
if [ ! -s /usr/share/keyrings/ros-archive-keyring.gpg ]; then
  curl -fsSL --retry 3 --retry-delay 2 http://packages.ros.org/ros.key \
    | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg
fi
chmod 0644 /usr/share/keyrings/ros-archive-keyring.gpg

echo "==> ROS 2 Jazzy apt source (TUNA mirror)"
cat > /etc/apt/sources.list.d/ros2.list <<EOF
deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] ${TUNA_ROS} noble main
EOF
cat /etc/apt/sources.list.d/ros2.list

echo "==> apt update"
apt-get update

echo "==> install ROS 2 Jazzy desktop + Gazebo (ros_gz -> gz-harmonic)"
apt-get install -y --no-install-recommends ros-jazzy-desktop ros-jazzy-ros-gz ros-dev-tools

echo "==> versions"
/usr/bin/python3 --version
ls -d /opt/ros/* 2>/dev/null || true
/usr/bin/gz sim --version 2>/dev/null || echo "gz not found yet"
echo "==> done"
