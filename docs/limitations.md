# Limitations

## Current status (release 1.1.0)

The operational L3 testbed (Open5GS + UERANSIM built from source, userspace SCTP and UPF) is implemented and validated
(E13, E21, E24, `run_framework.sh check`); the V2 scope table further below records the state *before* V3, when L3
was blocked, and is kept as history. Current limitations:

* **Testbed.** Single host; simulated radio (UERANSIM); userspace SCTP (usrsctp) and userspace UPF instead of kernel
  SCTP/GTP; one UE and one UPF consumer in the operational deployment; no O-RAN interfaces (E10 BLOCKED); no energy
  measurement (E12 BLOCKED).
* **Standards.** MTCP and MEP are experimental, non-3GPP interfaces. Only a minimal Nnwdaf_AnalyticsInfo subset
  (NF_LOAD predictions) is implemented (details in the compliance-pass section below).
* **Lifecycle driver.** The lifecycle advances in windows driven by the DEE control API (`/setup`, `/run`) from the
  demo or the experiments; there is no autonomous, continuously running telemetry → inference → feedback loop in the
  operational deployment.
* **Security.** Research-grade: one shared client secret grants every token scope; the DEE control API is
  unauthenticated; the Open5GS NRF is cleartext (`docs/security.md`).
* **Architectures.** Only x86_64 was validated. The intent field `execution_profile.architecture` is a declared label
  checked against {x86_64, arm64} (`nwdaf/mrv.py`); the shipped intents declare `x86_64` and are not derived from the
  host. ONNX artifacts are architecture-independent, so this does not block aarch64 hosts, but the label would then
  not describe the execution host.
* **Reproduction.** Timing metrics depend on the host; re-captured UE traffic changes the measured traces
  (`docs/reproduction.md` §3). Code hashes of new runs are not comparable with reference manifests (D24).
* **Windows.** Validated through Docker Desktop's Linux VM from a Linux container, not from a WSL distribution
  (`docs/installation.md` §3).

## Scope classification (V2, history)

| Requirement | Status | Evidence of the limitation | Alternatives investigated | Impact on RQs / hypotheses / claims |
|---|---|---|---|---|
| Containerized deployment (Docker) | IMPLEMENTED_AND_VALIDATED | — | Kubernetes: no cluster/kubectl, images unreachable | none; Kubernetes manifests not provided (Compose is the validated backend) |
| MLO, MRV, DEE, FA, MTCP, MEP, full lifecycle | IMPLEMENTED_AND_VALIDATED (L2) | — | — | RQ1–RQ5 answered at L2 |
| DEE attached to an operational NF | IMPLEMENTED_NOT_EXECUTED | kernel: no SCTP/GTP/modules; registries 403 | UERANSIM, srsRAN+ZMQ, Free5GC from source (Go proxy 403) | no claim on NF impact; B0 not measured; DEE identities are labels |
| Free5GC + UERANSIM (L3) | BLOCKED_BY_VERIFIED_INFRASTRUCTURE | `results/environment/*`, `results/network_validation/STATUS.md` | see above; offered for execution on an L3 host | RQ2 network impact and E10 operational: not answered |
| O-RAN A1/O1/O2/E2 (L4) | NOT_IMPLEMENTED / EMULATED (O1 feedback semantics) | `docs/oran.md` | FlexRIC, O-RAN SC (SCTP, Kubernetes) | Core–RAN claims limited to emulated roles |
| UC1 live trace acquisition | OUTSIDE_SELECTED_SCIENTIFIC_SCOPE | no operational NFs to trace; perf/eBPF on replay would not be NF evidence | — | UC1 is recorded-data replay; no CRA-detection claim beyond NOMS 2026 |
| UC2 (CloudNet 2024) | DEFERRED_WITH_JUSTIFICATION | original code/data not available; no operational telemetry to define an independent task | — | RQ1 supported by UC1 + UC3 |
| UC3 operational telemetry | IMPLEMENTED_NOT_EXECUTED | depends on L3 | adapter validated on container interfaces only | UC3 results are synthetic-workload results |
| B4 NWDAF–MLOps baseline | BLOCKED_BY_VERIFIED_INFRASTRUCTURE | gitlab.eurecom.fr refused (HTTP 403) | repository located via publisher PDF; no functional re-implementation claimed | no comparison with external MLOps |
| NRF-based authorisation | DEFERRED_WITH_JUSTIFICATION | no NRF at L2 | local token endpoint | authorisation results refer to the local endpoint |
| Energy (E12) | BLOCKED_BY_VERIFIED_INFRASTRUCTURE | `results/environment/energy_probe.json` (counters do not advance) | perf power PMU, powercap | no energy claim |
| ARM / RISC-V hardware | OUTSIDE_SELECTED_SCIENTIFIC_SCOPE | x86_64 host only | — | E11 on x86_64 only |
| Packet-level impairment | BLOCKED_BY_VERIFIED_INFRASTRUCTURE | `# CONFIG_NET_SCH_NETEM is not set` | docker network disconnect, application-level loss | E07 covers container/application faults only |

## Other limitations

**Single host.** All containers share one x86_64 VM with 2 vCPUs; "remote" and "sidecar" placements are same-host
container networking, not multi-host. E06/ABL run two stacks in parallel (timing metrics include contention; SLA
metrics do not depend on timing).

**Workloads.** UC3 traces are synthetic with controlled regime changes; drift onsets are fixed per scenario and
seeds vary noise and bursts. UC1 is nearly separable (PR-AUC ≈ 1) and shows little natural drift.

**Controller.** idlm-v2 was calibrated on 5 pilot seeds with one pre-registered rule; the predictive trigger was
excluded by that rule although it lowered pilot SVR under gradual drift — a different cost constraint could select
it. No control-theoretic stability claim is made.

**Canary.** canary_v2 uses a per-look one-sided t bound without alpha spending; its FAR is measured, not
guaranteed. Fixture candidates differ from the incumbent by a multiplicative output error only.

**Security.** Local experimental CA and HS256 tokens; no key rotation; adversarial inputs and data poisoning are not
addressed (`docs/threat_model.md`).

**Formal model.** Finite instances (2 consumers × 2 versions with liveness; 1 × 3 safety); training quality and
timing are abstracted.

**Process disclosure.** Deviations D1–D9 are recorded in `docs/deviations.md`; failed and interrupted runs are kept
with their manifests and never used in the analysis.

## V3 update (2026-11-28)

| Requirement | V2 status | V3 status | Evidence / remaining limitation |
|---|---|---|---|
| 5G core + RAN (L3) | BLOCKED_BY_VERIFIED_INFRASTRUCTURE | **IMPLEMENTED_AND_EXECUTED (L3-virtualized)**: Open5GS + UERANSIM, userspace SCTP (usrsctp) and userspace UPF on the same host | E13; `docs/network_integration_v3.md`. Free5GC itself remains blocked (gtp5g). MongoDB replaced by `mongolite` |
| DEE attached to an operational NF | IMPLEMENTED_NOT_EXECUTED | **IMPLEMENTED_AND_EXECUTED**: sidecar in the UPF network namespace | E14–E17, E19 live |
| UC3 operational telemetry | IMPLEMENTED_NOT_EXECUTED | **IMPLEMENTED_AND_EXECUTED**: UPF TUN counters under GTP-U traffic driven by a profile (controlled workload, not subscriber traffic) | E14 |
| Impact on NF (B0) | not measured | **measured** (CPU-sharing interference on one host) | E16 |
| NRF registration / discovery | — | **IMPLEMENTED_AND_EXECUTED** | E21 |
| NRF-based authorisation (OAuth2) | DEFERRED | **BLOCKED_BY_COMPONENT**: Open5GS NRF has no Nnrf_AccessToken service | E21 check `nrf_oauth2_token_endpoint` (fails, reported) |
| Nnwdaf_MLModel* conformance | — | NOT_IMPLEMENTED (service names used for discovery only) | `nwdaf/nrf.py` docstring |
| B4 NWDAF–MLOps | BLOCKED | functional equivalent only (centralised inference + periodic retraining) | E20; EURECOM repository still HTTP 403 |
| O-RAN A1/O1/O2/E2 (L4) | NOT_IMPLEMENTED | unchanged; Core–RAN only at 3GPP interfaces (NGAP, GTP-U) with a simulated gNB | E13 |
| Physical radio / hardware | — | OUTSIDE_SCOPE (UERANSIM radio simulation) | — |
| Energy | BLOCKED | unchanged | — |

V3-specific limitations:

* **One host.** Core, RAN, framework and DEE share 2 vCPUs. E16 measures CPU-sharing interference on the user
  plane, not network placement; a multi-host deployment could show different (smaller) effects.
* **Userspace data path.** UPF forwarding is userspace TUN, not kernel GTP-U or DPDK; absolute throughput and loss
  (about 2 % UDP loss at 40 Mbit/s even without the framework) are properties of this path.
* **Workload.** UE traffic follows the UC3 generator. The measured series includes real forwarding effects, but the
  regime changes are scripted.
* **Small seed counts.** E15 uses 3 training seeds, E17 2 seeds per cell, and E16 5 repetitions. Results are
  descriptive with bootstrap intervals; no significance claim rests on E15 or E17.
* **Lease semantics.** The lease counts failed synchronisations per window. Wall-clock leases and signed
  revocation lists are not implemented.
* **Freshness.** The E18 management cost is a model (V2 E04 per-request and per-report CPU × counted
  requests/reports), not a new L2 measurement.
* **Canary.** canary_v2 with n_max 30 still rejects about one third of acceptable candidates near the margin
  (E23). The decision rule itself is unchanged and its per-look bound has no alpha spending.

## Final audit update (2026-11-29)

* **E22.** Partially completed. The gNB is integrated with the core (NGAP/SCTP, GTP-U), but no AI lifecycle
  operation ran in the RAN domain.
* **Standards.** NWDAF extension discovered through the NRF; no Nnwdaf operation is implemented.
* **Inference placement.** Sidecar inference only (separate process and cgroup in the UPF network namespace);
  in-process NF inference is not implemented.
* **E18 cost.** Measured directly (E18D); the earlier model overstated the saving (56 % vs 26 %).
* **E17.** The lighter variant was also more accurate; no quality–latency trade-off was exercised.
* **Lease guarantee.** Bounded model checking (horizon 10 windows; K ≤ 3; delay ≤ 2); window-count lease.
* **Workload sampling.** One measured trace per drift type; seeds vary training randomness only.
* **Provenance gaps.** Image IDs are not recorded for E14, E19 (live), E20 and E21.
* **Interoperability.** Not tested with kernel SCTP; mongolite limits PCF/UDR features to the commands used.

## Final compliance pass (2026-11-29)

* **Standards.** Only a minimal Nnwdaf_AnalyticsInfo subset is implemented:
  * NF_LOAD only, predictions only;
  * filters by nfTypes and nfInstanceIds;
  * other EventFilter attributes ignored;
  * no Nnwdaf_EventsSubscription, MLModelProvision, MLModelTraining or MLModelMonitor.

  MTCP and MEP are non-standard.
* **NF load semantics.** nfLoadLevelAverage/peak are the DEE's forecast of normalized UPF user-plane throughput
  (percent of configured capacity), not CPU load. nfInstanceId is a UUIDv5 of the DEE consumer identity, because
  Open5GS UPFs do not register in the NRF.
* **Analytics continuity.** The service returns 204 for one window after each model promotion: per-model
  observations are reset and the new model has not yet reported (E24: 3 of 72 requests).
* **NRF.** The Open5GS NRF discards `nwdafInfo` and offers no token service, so discovery by NWDAF event is not
  possible and tokens come from the framework.
* **Interoperability.** Only checked against the 3GPP OpenAPI schemas and the framework's own consumer. No
  third-party AnLF or NF consumer was available in Open5GS v2.8.0.
* **Workloads.** One measured trace per drift type (three independent workloads). Seeds vary model
  initialization only; live and replay are deterministic repetitions.
