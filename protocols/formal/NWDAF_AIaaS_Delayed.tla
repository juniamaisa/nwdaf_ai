--------------------------- MODULE NWDAF_AIaaS_Delayed ---------------------------
(***************************************************************************)
(* Lifecycle semantics of the implemented NWDAF-AIaaS framework.           *)
(* Extends the CNSM 2025 MTCP_MEP model with: MRV validation outcome,       *)
(* a lossy and duplicating MTCP-Publish channel with retries (idempotent    *)
(* publication), consumer-specific deployment states (SHADOW/CANARY/ACTIVE/ *)
(* STANDBY/FAILED/RETIRED), promotion, authorized rollback, artifact        *)
(* corruption detected at DEE load time with quarantine and standby          *)
(* fallback, decommissioning, and inference/feedback attribution.           *)
(* DELAYED REVOCATION VARIANT: withdrawal (retire/quarantine) changes the   *)
(* registry state at once, but a DEE learns it only when it applies the     *)
(* durable 'revoke' subscription event (revq) at its next MEP sync. Between *)
(* the two, the DEE may still hold and infer with the withdrawn version.    *)
(* NoStaleLoad therefore does not hold; it is replaced by StaleLoadPending  *)
(* (safety) and EventualUnload (liveness).                                  *)
(* Mapping to code: nwdaf/store.py (state machines), nwdaf/mrv.py,           *)
(* nwdaf/mlo.py, dee/runtime.py. See docs/traceability.md.                  *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Consumers, Versions, Corruptible, MaxDup

ArtStates == {"none", "validated", "failed", "published", "retired", "quarantined"}
DepStates == {"none", "shadow", "canary", "active", "standby", "failed", "retired"}
NONE == "none"

VARIABLES art, dep, inflight, pubCount, corrupt, loaded, inferred, reported, revq

vars == <<art, dep, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

TypeOK ==
  /\ art \in [Versions -> ArtStates]
  /\ dep \in [Consumers -> [Versions -> DepStates]]
  /\ inflight \in [Versions -> 0..MaxDup]
  /\ pubCount \in [Versions -> 0..2]
  /\ corrupt \in [Versions -> BOOLEAN]
  /\ loaded \in [Consumers -> Versions \cup {NONE}]
  /\ inferred \subseteq Consumers \X Versions
  /\ reported \subseteq Consumers \X Versions
  /\ revq \subseteq Consumers \X Versions

Init ==
  /\ art = [v \in Versions |-> "none"]
  /\ dep = [c \in Consumers |-> [v \in Versions |-> "none"]]
  /\ inflight = [v \in Versions |-> 0]
  /\ pubCount = [v \in Versions |-> 0]
  /\ corrupt = [v \in Versions |-> FALSE]
  /\ loaded = [c \in Consumers |-> NONE]
  /\ inferred = {}
  /\ reported = {}
  /\ revq = {}

ActiveOf(c) == {v \in Versions : dep[c][v] = "active"}
StandbyOf(c) == {v \in Versions : dep[c][v] = "standby"}
InRollout(c) == \E v \in Versions : dep[c][v] \in {"shadow", "canary"}

(* ---------------- MTCP: validation gates (outcome nondeterministic) ---- *)
Validate(v) ==
  /\ art[v] = "none"
  /\ \E r \in {"validated", "failed"} : art' = [art EXCEPT ![v] = r]
  /\ UNCHANGED <<dep, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

(* ---------------- MTCP-Publish over a lossy, duplicating channel ------ *)
SendPublish(v) ==                          \* first send or bounded retry
  /\ art[v] = "validated" /\ inflight[v] = 0
  /\ inflight' = [inflight EXCEPT ![v] = 1]
  /\ UNCHANGED <<art, dep, pubCount, corrupt, loaded, inferred, reported, revq>>

LosePublish(v) ==
  /\ inflight[v] > 0
  /\ inflight' = [inflight EXCEPT ![v] = @ - 1]
  /\ UNCHANGED <<art, dep, pubCount, corrupt, loaded, inferred, reported, revq>>

DuplicatePublish(v) ==
  /\ 0 < inflight[v] /\ inflight[v] < MaxDup
  /\ inflight' = [inflight EXCEPT ![v] = @ + 1]
  /\ UNCHANGED <<art, dep, pubCount, corrupt, loaded, inferred, reported, revq>>

RecvPublish(v) ==                          \* idempotent: UNIQUE(request_id) in the registry
  /\ inflight[v] > 0
  /\ inflight' = [inflight EXCEPT ![v] = @ - 1]
  /\ IF art[v] = "validated"
       THEN /\ art' = [art EXCEPT ![v] = "published"]
            /\ pubCount' = [pubCount EXCEPT ![v] = @ + 1]
       ELSE UNCHANGED <<art, pubCount>>
  /\ UNCHANGED <<dep, corrupt, loaded, inferred, reported, revq>>

(* ---------------- governed deployment (MLO) --------------------------- *)
Deployable(c, v) == art[v] = "published" /\ dep[c][v] \in {"none", "retired"}   \* reuse of superseded versions

DeployFirst(c, v) ==                       \* initial activation: no incumbent
  /\ Deployable(c, v) /\ ActiveOf(c) = {}
  /\ dep' = [dep EXCEPT ![c][v] = "active"]
  /\ UNCHANGED <<art, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

StartRollout(c, v) ==
  /\ Deployable(c, v) /\ ActiveOf(c) # {} /\ ~InRollout(c)
  /\ \E m \in {"shadow", "canary"} : dep' = [dep EXCEPT ![c][v] = m]
  /\ UNCHANGED <<art, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

Promote(c, v) ==
  /\ dep[c][v] \in {"shadow", "canary"} /\ art[v] = "published"
  /\ dep' = [dep EXCEPT ![c] = [w \in Versions |->
              IF w = v THEN "active"
              ELSE IF dep[c][w] = "active" THEN "standby"
              ELSE IF dep[c][w] = "standby" THEN "retired"
              ELSE dep[c][w]]]
  /\ UNCHANGED <<art, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

RejectCandidate(c, v) ==
  /\ dep[c][v] \in {"shadow", "canary"}
  /\ dep' = [dep EXCEPT ![c][v] = "failed"]
  /\ UNCHANGED <<art, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

Rollback(c) ==                             \* authorized: standby must still be published
  /\ \E a \in ActiveOf(c), s \in StandbyOf(c) :
       /\ art[s] = "published"
       /\ dep' = [dep EXCEPT ![c][a] = "failed", ![c][s] = "active"]
  /\ UNCHANGED <<art, inflight, pubCount, corrupt, loaded, inferred, reported, revq>>

(* ---------------- artifact corruption, DEE load, quarantine ----------- *)
Corrupt(v) ==
  /\ v \in Corruptible /\ art[v] = "published" /\ ~corrupt[v]
  /\ corrupt' = [corrupt EXCEPT ![v] = TRUE]
  /\ UNCHANGED <<art, dep, inflight, pubCount, loaded, inferred, reported, revq>>

Withdraw(v, newArt) ==                     \* retire every deployment, fall back to a published standby
  /\ art' = [art EXCEPT ![v] = newArt]
  /\ dep' = [c \in Consumers |-> [w \in Versions |->
              IF w = v /\ dep[c][w] # "none" THEN "retired"
              ELSE IF dep[c][v] = "active" /\ dep[c][w] = "standby" /\ art[w] = "published" THEN "active"
              ELSE dep[c][w]]]
  /\ revq' = revq \cup {<<c, v>> : c \in {d \in Consumers : loaded[d] = v}}

Load(c) ==                                 \* MEP-Load: hash + signature verified before loading
  /\ \E v \in ActiveOf(c) :
       /\ loaded[c] # v /\ art[v] = "published"
       /\ IF corrupt[v]
            THEN Withdraw(v, "quarantined") /\ UNCHANGED loaded
            ELSE /\ loaded' = [loaded EXCEPT ![c] = v]
                 /\ UNCHANGED <<art, dep, revq>>
  /\ UNCHANGED <<inflight, pubCount, corrupt, inferred, reported>>

Decommission(v) ==                         \* guard (CNSM): never strand an active consumer
  /\ art[v] = "published"
  /\ \A c \in Consumers : dep[c][v] = "active" =>
        \E s \in StandbyOf(c) : art[s] = "published"
  /\ Withdraw(v, "retired")
  /\ UNCHANGED <<loaded, inflight, pubCount, corrupt, inferred, reported>>

ApplyRevoke(c, v) ==                       \* DEE applies the durable revoke event at its next sync
  /\ <<c, v>> \in revq
  /\ revq' = revq \ {<<c, v>>}
  /\ loaded' = [loaded EXCEPT ![c] = IF loaded[c] = v THEN NONE ELSE loaded[c]]
  /\ UNCHANGED <<art, dep, inflight, pubCount, corrupt, inferred, reported>>

(* ---------------- MEP-Infer / MEP-Report ------------------------------- *)
Infer(c) ==
  /\ loaded[c] # NONE /\ <<c, loaded[c]>> \notin inferred
  /\ inferred' = inferred \cup {<<c, loaded[c]>>}
  /\ UNCHANGED <<art, dep, inflight, pubCount, corrupt, loaded, reported, revq>>

Report(c, v) ==
  /\ <<c, v>> \in inferred \ reported
  /\ reported' = reported \cup {<<c, v>>}
  /\ UNCHANGED <<art, dep, inflight, pubCount, corrupt, loaded, inferred, revq>>

Terminated ==
  /\ \A v \in Versions : art[v] \in {"failed", "published", "retired", "quarantined"} /\ inflight[v] = 0
  /\ \A c \in Consumers : ~InRollout(c) /\ inferred = reported
  /\ \A c \in Consumers : \A v \in ActiveOf(c) : loaded[c] = v
  /\ revq = {}

Next ==
  \/ \E v \in Versions : Validate(v) \/ SendPublish(v) \/ LosePublish(v) \/ DuplicatePublish(v)
                         \/ RecvPublish(v) \/ Corrupt(v) \/ Decommission(v)
  \/ \E c \in Consumers : Load(c) \/ Infer(c) \/ Rollback(c)
  \/ \E c \in Consumers, v \in Versions : DeployFirst(c, v) \/ StartRollout(c, v) \/ Promote(c, v)
                                          \/ RejectCandidate(c, v) \/ Report(c, v) \/ ApplyRevoke(c, v)
  \/ (Terminated /\ UNCHANGED vars)        \* legitimate termination is not a deadlock

Fairness ==
  /\ \A v \in Versions : WF_vars(Validate(v)) /\ WF_vars(SendPublish(v)) /\ SF_vars(RecvPublish(v))
  /\ \A c \in Consumers : WF_vars(Load(c)) /\ WF_vars(Infer(c))
  /\ \A c \in Consumers, v \in Versions : WF_vars(Report(c, v)) /\ WF_vars(ApplyRevoke(c, v))
                                          /\ WF_vars(Promote(c, v) \/ RejectCandidate(c, v))

Spec == Init /\ [][Next]_vars /\ Fairness

(* ---------------- safety --------------------------------------------- *)
ExactlyOncePublication == \A v \in Versions : pubCount[v] <= 1
AuthorizedActivation ==
  \A c \in Consumers, v \in Versions : dep[c][v] \in {"shadow", "canary", "active"} => art[v] = "published"
NoStaleLoad == \A c \in Consumers : loaded[c] # NONE => art[loaded[c]] = "published"
NoQuarantinedOrRetiredActive ==
  \A c \in Consumers, v \in Versions : art[v] \in {"retired", "quarantined"} => dep[c][v] \in {"none", "retired", "failed"}
AtMostOneActive == \A c \in Consumers : Cardinality(ActiveOf(c)) <= 1
RollbackConsistency == \A c \in Consumers, v \in Versions : dep[c][v] = "standby" => art[v] = "published"
FeedbackAttribution == reported \subseteq inferred
LoadedIsActive == \A c \in Consumers : loaded[c] # NONE => dep[c][loaded[c]] \in {"active"} \/ art[loaded[c]] = "published"

(* delayed revocation: a stale load is always covered by a pending revoke event *)
StaleLoadPending ==
  \A c \in Consumers : (loaded[c] # NONE /\ art[loaded[c]] # "published") => <<c, loaded[c]>> \in revq
EventualUnload ==
  \A c \in Consumers, v \in Versions :
     (loaded[c] = v /\ art[v] \in {"retired", "quarantined"}) ~> (loaded[c] # v)

(* action property: every (re)load targets a published artifact *)
LoadOnlyPublished ==
  [][\A c \in Consumers : (loaded'[c] # loaded[c] /\ loaded'[c] # NONE) => art[loaded'[c]] = "published"]_vars

(* ---------------- liveness (under Fairness; SF models eventual delivery) *)
EventualResolution ==
  \A v \in Versions : (art[v] = "none") ~> (art[v] \in {"failed", "published", "retired", "quarantined"})
EventualPublication == \A v \in Versions : (art[v] = "validated") ~> (art[v] # "validated")
EventualFeedback == \A c \in Consumers, v \in Versions : (<<c, v>> \in inferred) ~> (<<c, v>> \in reported)
ConsumerProgress ==
  \A c \in Consumers : (ActiveOf(c) # {}) ~> (loaded[c] \in ActiveOf(c) \/ ActiveOf(c) = {})
RolloutResolves == \A c \in Consumers : InRollout(c) ~> ~InRollout(c)
==========================================================================
