#!/usr/bin/env bash
# Step 1/2: base tooling, Python 3.12, non-root user, /etc/wsl.conf.
# Run as root inside the Ubuntu-24.04 distribution.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "==> apt update"
apt-get update

echo "==> base packages (incl. Python 3.12)"
apt-get install -y --no-install-recommends \
  ca-certificates curl wget gnupg lsb-release \
  sudo adduser locales tzdata \
  build-essential cmake pkg-config \
  python3 python3-dev python3-venv python3-pip python3-full \
  git unzip zip less nano vim tmux htop tree jq \
  libgl1-mesa-dri mesa-utils libegl1 libglu1-mesa libx11-6 \
  dbus dbus-x11

echo "==> locale en_US.UTF-8"
sed -i 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen
locale-gen
update-locale LANG=en_US.UTF-8

echo "==> user 'ubuntu' with passwordless sudo"
if ! id -u ubuntu >/dev/null 2>&1; then
  adduser --disabled-password --gecos "" ubuntu
  usermod -aG sudo ubuntu
fi
printf 'ubuntu ALL=(ALL) NOPASSWD:ALL\n' > /etc/sudoers.d/90-ubuntu-nopasswd
chmod 0440 /etc/sudoers.d/90-ubuntu-nopasswd

echo "==> /etc/wsl.conf"
cat > /etc/wsl.conf <<'EOF'
[user]
default=ubuntu

[interop]
appendWindowsPath=false

[automount]
enabled=true
options="metadata,umask=22,fmask=11"
EOF

echo "==> python"
/usr/bin/python3 --version
echo "==> done"
