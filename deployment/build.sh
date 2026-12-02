#!/usr/bin/env bash
# Builds the NWDAF-AIaaS images natively for the host platform (no emulation).
#   deployment/build.sh [base|tools|sources|5gc|framework|runner|all]   (default: all)
# Images: nwdaf-base:noble, nwdaf-tools, nwdaf-5gc, nwdaf-dee, nwdaf-mgmt-runtime, nwdaf-mgmt, nwdaf-runner.
# Existing images are reused; REBUILD=1 forces rebuilding the selected targets (REBUILD_RUNTIME=1 the torch layer).
# Optional: HTTPS_PROXY, PIP_CA (CA bundle for pip), TORCH_INDEX (default: CPU-only PyTorch wheels), JOBS.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
ARGS=(--network host)
[ -n "${HTTPS_PROXY:-}" ] && ARGS+=(--build-arg "HTTPS_PROXY=$HTTPS_PROXY" --build-arg "https_proxy=$HTTPS_PROXY")
[ -n "${PIP_CA:-}" ] && ARGS+=(--secret "id=ca,src=$PIP_CA")
export DOCKER_BUILDKIT=1
# The paper images used the default PyPI torch wheel (CUDA build, CPU execution, ~9.7 GB image). The CPU-only wheel
# runs the same CPU kernels and keeps the image small; set TORCH_INDEX=https://pypi.org/simple for the paper variant.
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 2)}
have() { [ "${REBUILD:-0}" != 1 ] && docker image inspect "$1" >/dev/null 2>&1; }
log() { printf '[build] %s\n' "$*"; }
uidgid() { echo "$(id -u):$(id -g)"; }

base() {
  have nwdaf-base:noble && { log "nwdaf-base:noble present"; return; }
  if docker build "${ARGS[@]}" -f deployment/Dockerfile.base -t nwdaf-base:noble deployment; then
    log "nwdaf-base:noble built from ubuntu:24.04"
  else
    log "registry unreachable: building the base with debootstrap (root, debootstrap required)"
    sudo -E bash deployment/make_base.sh
  fi
}
tools() { have nwdaf-tools:latest || docker build "${ARGS[@]}" -f deployment/Dockerfile.tools -t nwdaf-tools:latest deployment; }
in_tools() {  # run a command in the tools image with the repository mounted at its host path, as the host user
  docker run --rm --network host -u "$(uidgid)" -e HOME=/tmp -v "$ROOT:$ROOT" -w "$ROOT" nwdaf-tools:latest "$@"
}
sources() {
  if [ -f deployment/5gc/src/.sources-ready ] && [ "${REBUILD:-0}" != 1 ]; then
    log "5GC/RAN sources present"
  else
    in_tools bash deployment/5gc/fetch_sources.sh
  fi
  [ -f deployment/5gc/src/5GC_APIs/TS29520_Nnwdaf_AnalyticsInfo.yaml ] || in_tools bash deployment/5gc/fetch_3gpp_apis.sh
  [ -f deployment/5gc/configs/amf.yaml ] || in_tools python3 deployment/5gc/gen_configs.py
}
fivegc() {
  have nwdaf-5gc:latest && { log "nwdaf-5gc:latest present"; return; }
  docker build "${ARGS[@]}" --build-arg JOBS="$JOBS" -f deployment/5gc/Dockerfile.5gc -t nwdaf-5gc:latest deployment/5gc
}
framework() {
  # code layers are always rebuilt (the dependency layers come from the build cache) so the images match the source
  docker build "${ARGS[@]}" -f deployment/Dockerfile.dee -t nwdaf-dee:latest .
  if [ "${REBUILD_RUNTIME:-0}" = 1 ] || ! docker image inspect nwdaf-mgmt-runtime:latest >/dev/null 2>&1; then
    docker build "${ARGS[@]}" --build-arg TORCH_INDEX="$TORCH_INDEX" -f deployment/Dockerfile.mgmt-runtime -t nwdaf-mgmt-runtime:latest .
  fi
  docker build "${ARGS[@]}" -f deployment/Dockerfile.mgmt -t nwdaf-mgmt:latest .
}
runner() { have nwdaf-runner:latest || docker build "${ARGS[@]}" -f deployment/Dockerfile.runner -t nwdaf-runner:latest .; }

case "${1:-all}" in
  base) base ;; tools) base; tools ;; sources) base; tools; sources ;;
  5gc) base; tools; sources; fivegc ;; framework) base; framework ;; runner) base; framework; runner ;;
  all) base; tools; sources; fivegc; framework; runner ;;
  *) echo "usage: $0 [base|tools|sources|5gc|framework|runner|all]"; exit 2 ;;
esac
docker image inspect nwdaf-base:noble nwdaf-5gc:latest nwdaf-dee:latest nwdaf-mgmt:latest nwdaf-runner:latest \
  --format '{{index .RepoTags 0}} {{.Id}} {{.Architecture}} {{.Os}} {{.Size}}' 2>/dev/null || true
