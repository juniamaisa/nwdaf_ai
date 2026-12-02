#!/usr/bin/env bash
# V3 audit: TLC on LeaseRevocation.tla. For K in 0..3 and MaxDelay in 0..2 (horizon H windows):
#   HOLD : TypeOK, UnsafeBound (Slack 0), NoSpuriousDenial, LeaseSafety
#   TIGHT: UnsafeBound with Slack -1 must be VIOLATED (bound K + dly is attained)
#   OPEN : K = -1 (fail-open) must violate FailOpenCap (no bound below the horizon)
# Exit status nonzero if an expectation fails.
set -uo pipefail
cd "$(dirname "$0")"
OUT=${NWDAF_RESULTS:-../../results/runs/manual}/formal/lease_$(date -u +%Y%m%dT%H%M%S); mkdir -p "$OUT"
H=${H:-10}; rc=0; W=$(mktemp -d)
echo "K,MaxDelay,H,check,expected,outcome,states,distinct" > "$OUT/summary.csv"
run() {  # name K D tight invariants expected failopen
  cat > "$W/$1.cfg" <<CFG
CONSTANTS
  K = $2
  MaxDelay = $3
  H = $H
  Tight = $4
  FailOpen = $7
SPECIFICATION Spec
INVARIANTS
$5
CHECK_DEADLOCK FALSE
CFG
  java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -workers 2 -metadir "$W/st_$1" -config "$W/$1.cfg" LeaseRevocation.tla > "$OUT/$1.txt" 2>&1
  if grep -q "is violated" "$OUT/$1.txt"; then o=violated; elif grep -q "No error has been found" "$OUT/$1.txt"; then o=holds; else o=error; fi
  st=$(grep -oE "^[0-9,]+ states generated, [0-9,]+ distinct" "$OUT/$1.txt" | tail -1 | tr -d ',' | awk '{print $1","$4}')
  echo "$2,$3,$H,$1,$6,$o,${st:-,}" >> "$OUT/summary.csv"
  [ "$o" = "$6" ] || { echo "UNEXPECTED: $1 expected $6 got $o"; rc=1; }
}
for K in 0 1 2 3; do for D in 0 1 2; do
  run hold_K${K}_D${D} $K $D FALSE "  TypeOK
  UnsafeBound
  NoSpuriousDenial
  LeaseSafety" holds FALSE
  if [ $((K + D)) -gt 0 ]; then run tight_K${K}_D${D} $K $D TRUE "  UnsafeBound" violated FALSE; fi
done; done
run open_noLease_D0 0 0 FALSE "  FailOpenCap
  NoSpuriousDenial
  LeaseSafety" violated TRUE
cp LeaseRevocation.tla "$OUT/"; rm -rf "$W"
cat "$OUT/summary.csv"; echo "results in $OUT"; exit $rc
