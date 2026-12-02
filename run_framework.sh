#!/usr/bin/env bash
# NWDAF-AIaaS operational framework inside the Open5GS + UERANSIM 5G testbed.
#
#   ./run_framework.sh start      build/reuse images, generate credentials, deploy and verify; leaves it running
#   ./run_framework.sh status     containers, NRF registrations, PDU session, AI services, models, feedback, errors
#   ./run_framework.sh check      non-destructive end-to-end validation of the running deployment
#   ./run_framework.sh demo       AI service lifecycle on live UPF telemetry (MTCP -> MEP -> inference -> feedback
#                                 -> adaptation -> Nnwdaf_AnalyticsInfo); options: --windows N --history N
#   ./run_framework.sh logs [service ...] [--follow]
#   ./run_framework.sh stop       graceful stop; models, lifecycle state, telemetry and results are preserved
#   ./run_framework.sh restart    stop + start, then verify recovery of the persisted lifecycle state
#   ./run_framework.sh shell      shell in the runner container on the core network (API examples: docs/usage.md)
#   ./run_framework.sh reset      DESTRUCTIVE: delete the framework's persistent volumes (asks for confirmation)
#
# Compose project: nwdaf5gc (override with NWDAF_PROJECT). Restart policy: unless-stopped.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/lib.sh"

PROJECT=${NWDAF_PROJECT:-nwdaf5gc}
EXP_PROJECT=nwdaf5gc-exp
export NWDAF_RESTART=unless-stopped
export NWDAF_RESULTS="$ROOT/results/runs/framework"     # operational telemetry and demo evidence (git-ignored)
mkdir -p "$NWDAF_RESULTS"

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }

cmd_start() {
  detect_environment
  project_running "$EXP_PROJECT" && die "the experimental testbed ($EXP_PROJECT) is running; wait for run_experiments.sh to finish"
  ensure_images
  check_capabilities
  ensure_secrets
  start_testbed "$PROJECT" || die "deployment did not become ready; see './run_framework.sh logs' and docs/troubleshooting.md"
  c_info "running the operational validation suite"
  run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py check || die "operational validation failed (deployment left running for diagnosis)"
  run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py endpoints
  c_ok "NWDAF-AIaaS is running (restart policy unless-stopped). Next: ./run_framework.sh demo | status | stop"
}

cmd_status() {
  docker info >/dev/null 2>&1 || die "Docker daemon not reachable"
  echo "== containers ($PROJECT)"
  docker ps -a --filter "label=com.docker.compose.project=$PROJECT" \
    --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' | sort
  project_running "$PROJECT" || { c_warn "framework not running (./run_framework.sh start)"; return 3; }
  run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py status
}

cmd_check() {
  project_running "$PROJECT" || die "framework not running (./run_framework.sh start)"
  run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py check
}

cmd_demo() {
  project_running "$PROJECT" || die "framework not running (./run_framework.sh start)"
  run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py demo "$@"
}

cmd_logs() {
  local follow=() svcs=()
  for a in "$@"; do [ "$a" = "--follow" ] || [ "$a" = "-f" ] && follow=(--follow) || svcs+=("$a"); done
  [ ${#svcs[@]} -eq 0 ] && svcs=(nrf amf smf upf gnb ue nwdaf-aiaas dee-upf)
  compose "$PROJECT" logs --tail "${NWDAF_LOG_TAIL:-200}" "${follow[@]}" "${svcs[@]}"
}

cmd_stop() {
  c_info "stopping $PROJECT (named volumes, credentials, configuration and results are kept)"
  compose "$PROJECT" down --remove-orphans          # no -v: nwdaf-state and dee-upf-models volumes survive
  c_ok "stopped; persistent volumes: $(docker volume ls -q --filter "label=com.docker.compose.project=$PROJECT" | tr '\n' ' ')"
}

cmd_restart() {
  local before=""
  project_running "$PROJECT" && before=$(run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py snapshot 2>/dev/null || true)
  cmd_stop
  cmd_start
  if [ -n "$before" ]; then
    run_py "$PROJECT" "$NWDAF_RESULTS" scripts/framework_ops.py verify-snapshot "$before" \
      || die "lifecycle state after restart differs from the state before it"
  fi
}

cmd_shell() {
  project_running "$PROJECT" || die "framework not running"
  local sock_gid; sock_gid=$(docker run --rm -v /var/run/docker.sock:/s nwdaf-runner:latest stat -c %g /s)
  docker run --rm -it --network "${PROJECT}_core5g" -u "$(id -u):$(id -g)" --group-add "$sock_gid" -e HOME=/tmp \
    -v /var/run/docker.sock:/var/run/docker.sock -v "$ROOT:$ROOT" -w "$ROOT" -e PYTHONPATH="$ROOT" \
    -e NWDAF_PROJECT="$PROJECT" -e NWDAF_RESULTS="$NWDAF_RESULTS" -e NWDAF_MGMT_URL=https://10.55.0.40:8443 \
    nwdaf-runner:latest bash
}

cmd_reset() {
  echo "This deletes the persistent volumes of project $PROJECT (registry, model artifacts, lifecycle state)."
  echo "Results under results/ and credentials under deployment/secrets are NOT touched."
  read -r -p "Type the project name ($PROJECT) to confirm: " ans
  [ "$ans" = "$PROJECT" ] || die "not confirmed"
  compose "$PROJECT" down -v --remove-orphans
  c_ok "volumes removed"
}

case "${1:-}" in
  start) cmd_start ;; status) cmd_status ;; check) cmd_check ;; stop) cmd_stop ;; restart) cmd_restart ;;
  logs) shift; cmd_logs "$@" ;; demo) shift; cmd_demo "$@" ;; shell) cmd_shell ;; reset) cmd_reset ;;
  ""|-h|--help|help) usage ;;
  *) usage; exit 2 ;;
esac
