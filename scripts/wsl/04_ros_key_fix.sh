#!/usr/bin/env bash
# The legacy packages.ros.org/ros.key is expired (EXPKEYSIG F42ED6FBAB17C654).
# Try mirror-hosted copies of the current rosdistro key, then rerun the ROS install.
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive

KEYRING=/usr/share/keyrings/ros-archive-keyring.gpg
SOURCES=/etc/apt/sources.list.d/ros2.list

cat > "$SOURCES" <<EOF
deb [arch=amd64 signed-by=$KEYRING] http://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu/ noble main
EOF

ok=0
for u in \
  https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key \
  https://mirrors.ustc.edu.cn/rosdistro/ros.key \
  https://mirrors.bfsu.edu.cn/rosdistro/ros.key \
  https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  http://packages.ros.org/ros.key ; do
  echo "== try key source: $u"
  if ! curl -fsSL --max-time 30 "$u" -o /tmp/ros.key.asc; then
    echo "   download failed"
    continue
  fi
  echo "   downloaded $(stat -c %s /tmp/ros.key.asc) bytes"
  if ! gpg --dearmor < /tmp/ros.key.asc > /tmp/ros.key.gpg 2>/dev/null; then
    echo "   not a valid PGP key"
    continue
  fi
  install -m 0644 /tmp/ros.key.gpg "$KEYRING"
  echo "   keys in file:"
  gpg --show-keys --with-fingerprint /tmp/ros.key.asc 2>/dev/null | sed -n '2,6p'
  if apt-get update >/tmp/aptupdate.log 2>&1; then
    echo "   apt update OK with this key"
    ok=1
    break
  fi
  echo "   apt still rejects this key:"
  grep -E 'EXPKEYSIG|NO_PUBKEY|not signed|Err:' /tmp/aptupdate.log | head -n 4
done

if [ "$ok" -ne 1 ]; then
  echo "ROS KEY FIX FAILED" > /root/provision.status
  exit 1
fi

echo "==> installing ROS 2 Jazzy"
bash /root/02_ros_jazzy.sh > /root/02_ros.log 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
  echo DONE > /root/provision.status
else
  echo FAILED > /root/provision.status
fi
exit "$rc"
