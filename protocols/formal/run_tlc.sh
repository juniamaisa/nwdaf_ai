#!/usr/bin/env bash
# TLC on (1) the original CNSM 2025 MTCP_MEP spec (reproduction), (2) the implemented-semantics spec with idealised
# (atomic) revocation, (3) the delayed-revocation variant, and (4) an EXPECTED-VIOLATION check showing that the
# idealised NoStaleLoad invariant does not hold under delayed revocation (the counterexample is the evidence).
# Requires Java 11+ and tla2tools.jar (v1.8.0; https://github.com/tlaplus/tlaplus/releases) in this directory.
# Exit status: nonzero if an expected-to-hold configuration reports a violation/error, or the expected violation is absent.
set -uo pipefail
cd "$(dirname "$0")"
OUT=${NWDAF_RESULTS:-../../results/runs/manual}/formal/$(date -u +%Y%m%dT%H%M%S); mkdir -p "$OUT"
W=${TLC_WORKERS:-2}
java -version 2>&1 | head -1 > "$OUT/java_version.txt"
java -cp tla2tools.jar tlc2.TLC -h 2>/dev/null | head -1 > "$OUT/tlc_version.txt" || true
rc=0
for run in MTCP_MEP:MTCP_MEP NWDAF_AIaaS:NWDAF_AIaaS NWDAF_AIaaS:NWDAF_AIaaS_safety \
           NWDAF_AIaaS_Delayed:NWDAF_AIaaS_Delayed NWDAF_AIaaS_Delayed:NWDAF_AIaaS_Delayed_safety \
           NWDAF_AIaaS_Delayed:NWDAF_AIaaS_Delayed_nostale; do
  spec=${run%%:*}; cfg=${run##*:}
  t0=$(date +%s)
  java -XX:+UseParallelGC -cp tla2tools.jar tlc2.TLC -workers "$W" -metadir "$OUT/states_$cfg" -config "$cfg.cfg" "$spec.tla" \
      > "$OUT/$cfg.tlc.txt" 2>&1
  echo "wall_s=$(( $(date +%s) - t0 ))" >> "$OUT/$cfg.tlc.txt"
  if [[ "$cfg" == *_nostale ]]; then
    grep -q "Invariant NoStaleLoad is violated" "$OUT/$cfg.tlc.txt" && echo "$cfg: EXPECTED violation found" \
      || { echo "$cfg: expected violation NOT found"; rc=1; }
  elif grep -qE "^Error|violated" "$OUT/$cfg.tlc.txt"; then
    echo "$cfg: VIOLATION/ERROR (see $OUT/$cfg.tlc.txt)"; rc=1
  else
    echo "$cfg: no error"
  fi
  grep -E "states generated|depth of the complete|Finished in|wall_s" "$OUT/$cfg.tlc.txt" || true
  rm -rf "$OUT/states_$cfg"      # TLC state files are large intermediate artifacts
  for t in "${spec}"_TTrace_*; do [ -e "$t" ] && mv -f "$t" "$OUT/"; done   # counterexample traces are evidence
done
cp *.tla *.cfg "$OUT/"
echo "results: $OUT"
exit $rc
