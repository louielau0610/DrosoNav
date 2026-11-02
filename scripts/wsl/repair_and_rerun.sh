#!/usr/bin/env bash
# Stop the failed provisioning attempt, repair dpkg, then rerun bootstrap with http mirrors.
SRC=/mnt/c/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav/scripts/wsl

echo "==> stop provisioning"
pkill -f '^bash /root/run_all\.sh$' || true
pkill -f '^bash /root/01_base\.sh$' || true
pkill -x apt-get || true
sleep 3
pkill -x dpkg || true
sleep 1

echo "==> dpkg repair"
dpkg --configure -a >/root/dpkg_fix2.log 2>&1 || true
tail -n 3 /root/dpkg_fix2.log

echo "==> rerun bootstrap (http mirrors)"
tr -d '\r' < "$SRC/bootstrap.sh" | bash
