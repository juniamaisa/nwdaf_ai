#!/usr/bin/env bash
# 3GPP Rel-18 OpenAPI definitions used for schema-conformance checks (not redistributed; git-ignored).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p src
APIS_COMMIT=117674b61cd9ae4f68f5b5f91ec63686b8930cab    # jdegre/5GC_APIs, 2024-06-08 (TS 29.520 V18.5.0)
[ -d src/5GC_APIs/.git ] || git clone -q https://github.com/jdegre/5GC_APIs.git src/5GC_APIs
git -C src/5GC_APIs fetch -q --depth 1 origin $APIS_COMMIT 2>/dev/null || true
git -C src/5GC_APIs checkout -q $APIS_COMMIT
git -C src/5GC_APIs log -1 --format='%H %ci'
