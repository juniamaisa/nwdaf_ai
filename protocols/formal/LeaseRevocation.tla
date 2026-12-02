--------------------------- MODULE LeaseRevocation ---------------------------
(***************************************************************************)
(* V3 audit: lease-based revocation in the DEE (dee/runtime.py, V3).        *)
(* Discrete time in windows; one DEE, one deployed model M.                 *)
(* Per window the DEE (1) may restart (process loss: model and lease state  *)
(* lost), (2) attempts one MEP synchronisation, which succeeds iff the link *)
(* is up in that window (any up/down pattern: arbitrary partitions),        *)
(* (3) serves iff a model is loaded and at most K consecutive syncs failed  *)
(* (FailOpen = TRUE models fail-open: no lease).                           *)
(* The manager withdraws M at window r (registry state changes at once, so  *)
(* MEP-Load of M is refused from r on); the revoke event becomes visible to *)
(* a successful sync only from window r + dly (delivery delay, 0..MaxDelay).*)
(* unsafe counts windows in which M was served at or after r.               *)
(* Mapping: failed = DEE.failed_syncs; served = infer() not None;           *)
(* sync = DEE.sync(); restart = new DEE session needing MEP-Load.           *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS K, MaxDelay, H, Tight, FailOpen   \* FailOpen = TRUE models no lease (K ignored)
NoRev == -1
NONE == "none"

VARIABLES t, r, dly, up, loaded, failed, served, unsafe, restarted
vars == <<t, r, dly, up, loaded, failed, served, unsafe, restarted>>

Init ==
  /\ t = 0
  /\ r \in (0..H) \cup {NoRev}
  /\ dly \in 0..MaxDelay
  /\ up = TRUE /\ loaded = "M" /\ failed = 0 /\ served = TRUE /\ unsafe = 0 /\ restarted = FALSE

Window(u, rs) ==
  LET revokedNow == r # NoRev /\ t >= r
      visible    == r # NoRev /\ t >= r + dly
      l0 == IF rs THEN NONE ELSE loaded
      f0 == IF rs THEN 0 ELSE failed
      l1 == IF u THEN (IF visible THEN NONE
                       ELSE IF l0 = NONE /\ ~revokedNow THEN "M" ELSE l0)
                 ELSE l0
      f1 == IF u THEN 0 ELSE IF f0 < H + 1 THEN f0 + 1 ELSE f0
      srv == l1 # NONE /\ (FailOpen \/ f1 <= K)
  IN /\ t' = t + 1 /\ up' = u /\ loaded' = l1 /\ failed' = f1 /\ served' = srv
     /\ unsafe' = unsafe + (IF srv /\ revokedNow THEN 1 ELSE 0)
     /\ restarted' = (restarted \/ rs)
     /\ UNCHANGED <<r, dly>>

Next == t < H /\ \E u \in BOOLEAN, rs \in BOOLEAN : Window(u, rs)
Spec == Init /\ [][Next]_vars

TypeOK == t \in 0..H /\ failed \in 0..(H + 1) /\ unsafe \in 0..H

(* Consistency bound: with a lease of K syncs and delivery delay dly, a    *)
(* revoked model is served in at most K + dly windows, for any partition    *)
(* pattern and any restarts. Tightness: with Tight = TRUE (bound K+dly-1)   *)
(* TLC must report a violation.                                             *)
UnsafeBound == ~FailOpen => unsafe <= K + dly - (IF Tight THEN 1 ELSE 0)

(* Fail-open has no bound below the horizon: checked with          *)
(* FailOpenCap, which TLC must violate.                                     *)
FailOpenCap == unsafe <= 3

(* Availability: without revocation and restart, a loaded model is never   *)
(* denied except by lease expiry, i.e. a partition of D windows denies      *)
(* exactly max(0, D - K) windows (served <=> failed <= K).                  *)
NoSpuriousDenial == (r = NoRev /\ ~restarted /\ t > 0) => (served <=> (FailOpen \/ failed <= K))

(* Lease safety: a served revoked model implies an unreached revocation     *)
(* event: the DEE is disconnected or the event is still in transit.          *)
LeaseSafety == (served /\ r # NoRev /\ t > r) => (~up \/ t - 1 < r + dly)
=============================================================================
