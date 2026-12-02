#!/usr/bin/env bash
# Fetches pinned 5G core / RAN sources into deployment/5gc/src (build context of Dockerfile.5gc; git-ignored).
# Open5GS meson subprojects (freeDiameter, libtins, prometheus-client-c, usrsctp wrap) are downloaded here so the
# image build needs no git access. Requires git and meson; deployment/build.sh runs it in the nwdaf-tools image.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p src; cd src
OPEN5GS_COMMIT=56ef05959143a7f056d4cc881b4aba8636bf5857   # 2026-11-28
UERANSIM_COMMIT=4f45e18f80b0684f7d6e29f1fea0f579e9243d68  # 2026-10-14
fetch() { [ -d "$1/.git" ] || git clone -q "$2" "$1"; git -C "$1" fetch -q --depth 1 origin "$3" 2>/dev/null || true; git -C "$1" checkout -q "$3"; }
fetch open5gs https://github.com/open5gs/open5gs.git "$OPEN5GS_COMMIT"
fetch UERANSIM https://github.com/aligungr/UERANSIM.git "$UERANSIM_COMMIT"
(cd open5gs && meson subprojects download)
# patches: usrsctp on Linux for the AMF; usrsctp port of UERANSIM's SCTP layer
git -C open5gs apply ../../patches/open5gs-usrsctp-linux.patch 2>/dev/null || echo "open5gs patch already applied"
cp ../patches/ueransim_internal_usrsctp.cpp UERANSIM/src/lib/sctp/internal.cpp
git -C UERANSIM apply ../../patches/ueransim-ipv6-optional.patch 2>/dev/null || echo "ueransim ipv6 patch already applied"
sed -i 's|target_link_libraries(common-lib sctp) # Linux SCTP|target_link_libraries(common-lib usrsctp) # userspace SCTP (NWDAF-AIaaS V3)|' UERANSIM/src/lib/CMakeLists.txt
echo "$OPEN5GS_COMMIT $UERANSIM_COMMIT" > .sources-ready
echo "sources ready: open5gs $(git -C open5gs rev-parse --short HEAD), UERANSIM $(git -C UERANSIM rev-parse --short HEAD)"
