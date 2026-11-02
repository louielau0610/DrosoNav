#!/usr/bin/env bash
# Orchestrates base + ROS provisioning with logs, so the caller can poll progress.
set -uo pipefail
STATUS=/root/provision.status
echo RUNNING > "$STATUS"
if bash /root/01_base.sh > /root/01_base.log 2>&1; then
  echo "base OK" >> /root/01_base.log
else
  echo FAILED > "$STATUS"
  exit 1
fi
if bash /root/02_ros_jazzy.sh > /root/02_ros.log 2>&1; then
  echo "ros OK" >> /root/02_ros.log
  echo DONE > "$STATUS"
else
  echo FAILED > "$STATUS"
  exit 1
fi
