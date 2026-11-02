#!/usr/bin/env bash
# Inspect the minimal Ubuntu 24.04 WSL rootfs before provisioning.
echo "=== os-release ==="
head -3 /etc/os-release
echo "=== tools ==="
for c in sudo adduser useradd systemctl apt-get apt curl wget gpg lsb_release locale-gen git python3 dpkg unminimize; do
  if command -v "$c" >/dev/null 2>&1; then
    printf '%-12s %s\n' "$c" "$(command -v "$c")"
  else
    printf '%-12s MISSING\n' "$c"
  fi
done
echo "=== apt sources ==="
ls -1 /etc/apt/sources.list.d/ 2>/dev/null
grep -v '^#' /etc/apt/sources.list 2>/dev/null | grep -v '^$'
for f in /etc/apt/sources.list.d/*.sources /etc/apt/sources.list.d/*.list; do
  [ -e "$f" ] || continue
  echo "--- $f"
  cat "$f"
done
echo "=== init process ==="
ps -p 1 -o comm=
echo "=== locale ==="
locale 2>&1 | head -3
echo "=== packages installed ==="
dpkg -l 2>/dev/null | grep -c '^ii'
