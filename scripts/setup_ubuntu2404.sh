#!/usr/bin/env bash
# Provision only the new Ubuntu 24.04 WSL distribution selected for P0.
set -eo pipefail
source /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
  echo 'Run this script in the selected Ubuntu 24.04 distribution.' >&2
  exit 1
fi
export DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl software-properties-common \
  build-essential cmake pkg-config python3-dev python3-venv python3-pip \
  libgl1-mesa-dri
add-apt-repository -y universe
ros_source_version=$(curl --fail --silent --show-error --location \
  https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')
curl --fail --show-error --location -o /tmp/malecns-ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ros_source_version}/ros2-apt-source_${ros_source_version}.noble_all.deb"
dpkg -i /tmp/malecns-ros2-apt-source.deb
apt-get update
apt-get install -y --no-install-recommends ros-jazzy-ros-base ros-jazzy-ros-gz
printf 'P0 system dependencies installed in Ubuntu %s.\n' "$VERSION_ID"
