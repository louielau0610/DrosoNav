#!/usr/bin/env bash
# Bootstrap: stop the slow archive.ubuntu.com install, switch to TUNA, restart provisioning in background.
SRC=/mnt/c/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav/scripts/wsl

echo "==> stop running apt-get"
pkill -x apt-get || true
sleep 3
pkill -x dpkg || true
sleep 1

echo "==> repair any interrupted dpkg state"
dpkg --configure -a >/root/dpkg_fix.log 2>&1 || true

echo "==> switch ubuntu.sources to TUNA (http: no CA certs yet)"
sed -i -E 's#^URIs: (http|https)://(archive|security)\.ubuntu\.com/ubuntu/#URIs: http://mirrors.tuna.tsinghua.edu.cn/ubuntu/#' /etc/apt/sources.list.d/ubuntu.sources
sed -i -E 's#^URIs: https://mirrors\.tuna\.tsinghua\.edu\.cn/ubuntu/#URIs: http://mirrors.tuna.tsinghua.edu.cn/ubuntu/#' /etc/apt/sources.list.d/ubuntu.sources
grep -E '^URIs' /etc/apt/sources.list.d/ubuntu.sources

echo "==> copy provisioning scripts"
for f in 01_base.sh 02_ros_jazzy.sh run_all.sh; do
  tr -d '\r' < "$SRC/$f" > "/root/$f"
done
chmod +x /root/*.sh
ls -l /root/01_base.sh /root/02_ros_jazzy.sh /root/run_all.sh

echo "==> start provisioning in background"
nohup bash /root/run_all.sh > /root/run_all.out 2>&1 &
sleep 2
echo "status: $(cat /root/provision.status 2>/dev/null || echo pending)"
