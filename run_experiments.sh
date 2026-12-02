#!/usr/bin/env bash
# NWDAF-AIaaS experimental methodology in one command.
#
#   ./run_experiments.sh                         final suite, paper profile (default; several hours)
#   ./run_experiments.sh --profile smoke         reduced end-to-end execution (installation check)
#   ./run_experiments.sh --profile dev           reduced evaluation for debugging
#   ./run_experiments.sh --experiment E17        selected experiment(s): --experiment E18,E19,E24
#   ./run_experiments.sh --profile paper --resume    continue the latest compatible campaign of that profile
#   ./run_experiments.sh --list                  experiment registry (FINAL / COMPLEMENTARY / HISTORICAL / ...)
#   ./run_experiments.sh --analyze [DIR]         re-run statistics/tables/figures on a campaign (default: latest)
#   ./run_experiments.sh --compare [DIR]         compare a campaign with the reference evidence
#   ./run_experiments.sh --regen-reference       regenerate the manuscript analysis from results/reference raw data
#
# Every execution writes to a new campaign directory results/runs/<timestamp>-<profile>/; results/reference/ is never
# written. Testbed experiments use a dedicated compose project (nwdaf5gc-exp, own volumes). A running operational
# framework (./run_framework.sh) is never stopped, reset or perturbed: the script refuses to start while it runs,
# because experiments reset registries, change CPU quotas, restart NFs and partition networks, and timing-sensitive
# measurements require an otherwise idle host. Options: --keep-testbed (leave the experimental testbed running).
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/lib.sh"

PROFILE=paper; EXPERIMENTS=""; RESUME=0; KEEP=0; ACTION=run; TARGET=""
EXP_PROJECT=nwdaf5gc-exp; FW_PROJECT=${NWDAF_PROJECT:-nwdaf5gc}
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE=$2; shift ;;
    --experiment|--experiments) EXPERIMENTS=$2; shift ;;
    --resume) RESUME=1 ;;
    --keep-testbed) KEEP=1 ;;
    --list) ACTION=list ;;
    --analyze) ACTION=analyze; [ -n "${2:-}" ] && [ "${2#--}" = "$2" ] && { TARGET=$2; shift; } ;;
    --compare) ACTION=compare; [ -n "${2:-}" ] && [ "${2#--}" = "$2" ] && { TARGET=$2; shift; } ;;
    --regen-reference) ACTION=regen ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option $1 (see --help)" ;;
  esac; shift
done
case "$PROFILE" in smoke|dev|paper) ;; *) die "profile must be smoke, dev or paper" ;; esac
RUNS="$ROOT/results/runs"

latest_campaign() { ls -d "$RUNS"/*-"$1" 2>/dev/null | sort | tail -1; }
campaign() { local res=$1; shift; run_py_offline "$res" python scripts/campaign.py "$@"; }

detect_environment
bash "$ROOT/deployment/build.sh" runner >/dev/null || die "runner image build failed (deployment/build.sh runner)"

case "$ACTION" in
  list) campaign "$RUNS/.list" list; rmdir "$RUNS/.list" 2>/dev/null || true; exit 0 ;;
  analyze|compare)
    C=${TARGET:-$(ls -d "$RUNS"/*-smoke "$RUNS"/*-dev "$RUNS"/*-paper 2>/dev/null | sort | tail -1)}
    [ -d "$C" ] || die "no campaign found (results/runs/)"; C=$(cd "$C" && pwd)
    P=$(sed -n 's/.*"profile": "\([a-z]*\)".*/\1/p' "$C/campaign.json" | head -1)
    if [ "$ACTION" = analyze ]; then campaign "$C" finalize --profile "$P"; else campaign "$C" compare; fi
    exit $? ;;
  regen)
    C="$RUNS/$(date -u +%Y%m%dT%H%M%S)-reference-regeneration"
    c_info "copying results/reference to $C and re-running the analysis there"
    campaign "$C" regen-reference; exit $? ;;
esac

# ------------------------------------------------------------------------------------------------ campaign execution
project_running "$FW_PROJECT" && die "the operational framework ($FW_PROJECT) is running. Experiments must not share the host with it \
(they reset registries, change CPU quotas, restart NFs and inject partitions). Stop it with './run_framework.sh stop' \
(state is preserved) and start it again afterwards."
ensure_images
ensure_secrets

if [ $RESUME = 1 ]; then
  C=$(latest_campaign "$PROFILE"); [ -n "$C" ] || die "no $PROFILE campaign to resume"
  c_info "resuming campaign $(basename "$C")"
else
  C="$RUNS/$(date -u +%Y%m%dT%H%M%S)-$PROFILE"
fi
mkdir -p "$C/logs"
exec > >(tee -a "$C/logs/run_experiments.log") 2>&1
c_info "campaign $(basename "$C") | profile $PROFILE | experiments ${EXPERIMENTS:-FINAL suite}"
[ "$PROFILE" = paper ] && c_info "paper profile: original seeds, repetitions and workloads (config/experiments.yaml); expect several hours"
campaign "$C" init --profile "$PROFILE" --experiment "$EXPERIMENTS" || die "campaign initialisation refused"
PLAN=$(campaign "$C" plan --profile "$PROFILE" --experiment "$EXPERIMENTS") || exit 1
IDS=$(printf '%s' "$PLAN" | grep -o '"id": "[A-Z0-9]*"' | cut -d'"' -f4)
NEEDS_TB=$(printf '%s' "$PLAN" | grep -c '"testbed": true' || true)

TESTBED_UP=0
testbed_down() {
  [ $TESTBED_UP = 1 ] && [ $KEEP = 0 ] && { c_info "removing the experimental testbed ($EXP_PROJECT, volumes included)"; \
    compose "$EXP_PROJECT" down -v --remove-orphans >/dev/null 2>&1 || true; }
  return 0
}
trap 'rc=$?; testbed_down; exit $rc' EXIT
trap 'c_warn "interrupted: completed runs are kept; continue with --profile $PROFILE --resume"; exit 130' INT TERM

export NWDAF_RESULTS="$C"
FAILED=0
# E00: environment discovery for the provenance of every manifest in this campaign
run_py_offline "$C" python -c "from experiments.environment import discover; discover()" >/dev/null 2>&1 \
  || c_warn "environment discovery incomplete"
for id in $IDS; do
  tb=$(printf '%s' "$PLAN" | grep -o "\"id\": \"$id\", \"testbed\": [a-z]*" | grep -o '[a-z]*$')
  c_info "==== $id"
  if [ "$tb" = true ]; then
    if [ $TESTBED_UP = 0 ]; then
      check_capabilities
      compose "$EXP_PROJECT" down -v --remove-orphans >/dev/null 2>&1 || true      # fresh state for this campaign
      if start_testbed "$EXP_PROJECT"; then TESTBED_UP=1
      else
        c_warn "experimental testbed not ready: testbed experiments are BLOCKED in this campaign"
        TESTBED_UP=-1
      fi
    fi
    if [ $TESTBED_UP = -1 ]; then campaign "$C" mark "$id" --status BLOCKED --note "testbed not ready"; FAILED=1; continue; fi
    run_py "$EXP_PROJECT" "$C" scripts/campaign.py step "$id" --profile "$PROFILE" || FAILED=1
  else
    campaign "$C" step "$id" --profile "$PROFILE" || FAILED=1      # L1/offline step: no testbed network needed
  fi
done
testbed_down; TESTBED_UP=0

c_info "==== statistics, tables, figures, verification and report"
campaign "$C" finalize --profile "$PROFILE" || FAILED=1
[ "$PROFILE" = paper ] && { campaign "$C" compare || FAILED=1; }
[ $FAILED = 0 ] && c_ok "campaign completed: $C/campaign_report.md" \
                || c_warn "campaign finished with failed or blocked steps: $C/campaign_report.md (continue with --resume)"
exit $FAILED
