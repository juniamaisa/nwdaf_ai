#!/usr/bin/env bash
# Base image from the Ubuntu archive (no registry needed): debootstrap noble minbase -> docker import.
set -euo pipefail
R=${ROOTFS:-/tmp/nwdaf-rootfs}; M=${MIRROR:-http://archive.ubuntu.com/ubuntu/}
debootstrap --variant=minbase --components=main,universe \
  --include=ca-certificates,python3,python3-venv,python3-pip,libgomp1,iproute2,curl,procps,iputils-ping,openssl noble "$R" "$M"
find "$R/var/lib/apt/lists" -type f -delete
tar -C "$R" --numeric-owner -c . | docker import -c 'ENV LANG=C.UTF-8' -c 'CMD ["/bin/bash"]' - "nwdaf-base:noble-$(date -u +%Y%m%d)"
docker tag "nwdaf-base:noble-$(date -u +%Y%m%d)" nwdaf-base:noble
