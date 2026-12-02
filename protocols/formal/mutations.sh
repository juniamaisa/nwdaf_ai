#!/usr/bin/env bash
# Mutation check: each mutant removes one safeguard of the implemented semantics; TLC must report a violation.
# Demonstrates that the safety properties of NWDAF_AIaaS.tla are not vacuous.
set -uo pipefail
OUT=$(realpath -m "${1:-$(dirname "$0")/../../results/FORMAL/mutations}"); cd "$(dirname "$0")"; mkdir -p "$OUT"; W=$(mktemp -d)
cat > "$W/M.cfg" <<'CFG'
CONSTANTS
  Consumers = {c1, c2}
  Versions = {v1, v2}
  Corruptible = {v2}
  MaxDup = 2
SPECIFICATION Spec
INVARIANTS
  ExactlyOncePublication
  AuthorizedActivation
  NoStaleLoad
  AtMostOneActive
  RollbackConsistency
  FeedbackAttribution
CHECK_DEADLOCK FALSE
CFG
mut() {  # name, sed expression
  sed -e "$2" NWDAF_AIaaS.tla > "$W/NWDAF_AIaaS.tla"
  if cmp -s NWDAF_AIaaS.tla "$W/NWDAF_AIaaS.tla"; then echo "$1: MUTATION NOT APPLIED" | tee -a "$OUT/summary.txt"; return; fi
  (cd "$W" && java -cp "$OLDPWD/tla2tools.jar" tlc2.TLC -workers 2 -config M.cfg NWDAF_AIaaS.tla > "$OUT/$1.txt" 2>&1)
  v=$(grep -m1 -oE "Invariant [A-Za-z]+ is violated" "$OUT/$1.txt" || echo "no violation found")
  echo "$1: $v" | tee -a "$OUT/summary.txt"
}
: > "$OUT/summary.txt"
mut non_idempotent_publish 's/  \/\\ IF art\[v\] = "validated"/  \/\\ IF art[v] \\in {"validated", "published"}/'
mut load_without_state_check 's/       \/\\ loaded\[c\] # v \/\\ art\[v\] = "published"/       \/\\ loaded[c] # v/'
mut rollback_to_unpublished 's/       \/\\ art\[s\] = "published"$/       \/\\ TRUE/'
mut promote_without_demotion 's/              ELSE IF dep\[c\]\[w\] = "active" THEN "standby"/              ELSE IF FALSE THEN "standby"/'
mut withdraw_keeps_loaded 's/  \/\\ loaded. = \[c \\in Consumers |-> IF loaded\[c\] = v THEN NONE ELSE loaded\[c\]\]/  \/\\ loaded'"'"' = loaded/'
mut withdraw_keeps_deployments 's/              IF w = v \/\\ dep\[c\]\[w\] # "none" THEN "retired"/              IF FALSE THEN "retired"/'
rm -rf "$W"
