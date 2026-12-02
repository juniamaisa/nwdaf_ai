# Experiments

The registry of experiments is `config/experiments.yaml` → `registry:` (`./run_experiments.sh --list` prints it).
Status values:

| Status | Meaning |
|---|---|
| FINAL | part of the final methodology; executed by `./run_experiments.sh` |
| COMPLEMENTARY | supports the final methodology (provenance) but produces no reported result |
| HISTORICAL | earlier campaign (V1/V2, L2 containers); evidence kept in `results/reference/`, not re-executed |
| BLOCKED | cannot run on the available platform; the reason is recorded |
| NOT_APPLICABLE | alias or out of scope |

## 1. Final methodology

Execution order (`./run_experiments.sh`, dependencies resolved automatically):

```
E00 discovery → TESTS → FORMAL → E18 → E23 → E19X                  (offline / in-process, L1)
→ fresh testbed nwdaf5gc-exp → E13 → E21 → E14 → E15 → E15L → E17 → E19 → E16 → E16B → E18D → E24   (L3)
→ E20 (derived) → statistics, tables, figures → independent verification → campaign report → comparison
```

| ID | Level | Objective | Hypothesis / question | Main metrics | Depends on | Reference run(s) |
|---|---|---|---|---|---|---|
| TESTS | – | unit, integration and AnalyticsInfo schema tests | implementation behaves as specified | pass/fail per test (JUnit) | – | `results/reference/tests/` (archived V2 JUnit, 23 tests) |
| FORMAL | – | bounded TLC: CNSM spec, implemented semantics, delayed revocation, lease model | safety holds; delayed revocation violates it without lease; lease bound K+δ | states, invariant result, counterexample | – | `formal/20261127T210517`, `formal/lease_20261129T092517` |
| E18 | L1 | feedback batching, freshness bound, urgent flush | batching reduces management load without delaying violation reaction | SVR, reaction delay, modelled cost (cost superseded by E18D) | – | `functional/E18/20261129T102427-paper` |
| E23 | L1 | `canary_v2` with power-derived n_max near the non-inferiority margin | false-acceptance rate at small effects | FAR, decision time | – | `functional/E23/20261129T103332-paper` (negative result kept) |
| E19X | L1 | revocation grid (real DEE/MLO code) vs analytical K+δ bound | stale-model exposure bounded by lease | windows served stale | – | `operational_network/E19X/20261129T102050-paper` |
| E13 | L3 | 5G core/RAN milestones | testbed is a working 5GS: NFs, NRF, HTTP/2 SBI, PFCP, NGAP/SCTP, registration, PDU session, user plane | 33 milestones | – | `E13/20261128T233121-paper` (33/33) |
| E21 | L3 | NRF registration, heartbeat, discovery, re-registration | management NF integrates as an NWDAF | 9 checks | – | `E21/20261129T170509-paper` (8/9: Open5GS NRF has no OAuth2 token service — expected, reported) |
| E14 | L3 | UPF telemetry under controlled UE workload | DEE in the UPF namespace observes user-plane load | profile↔measured correlation, MAE | – | `E14/20261128T211204-paper` |
| E15 | L3 | lifecycle and adaptation policies on measured UPF traces (replay) + live admission | proposed policy reduces SLA violations | SVR, retrains, rollbacks | E14 | `E15/20261128T233214-paper` |
| E15L | L3 | live lifecycle per policy; live = replay | in-network execution reproduces in-process decisions | equality of decisions (30/30) | E14 | `E15L/20261129T090713-paper` |
| E17 | L3 | resource-aware variant switching under a DEE CPU quota | proposed policy restores latency SLA by changing variant | p95 latency, variant changes | E14 | `E17/20261128T233352-paper`, replication `20261129T091059-paper` |
| E19 | L3 | lease-based revocation under partitions (L1 grid + live iptables partition) | revocation bounded during partitions | stale windows | – | `E19/20261128T225506-paper` |
| E16 | L3 | DEE inference impact on UPF user plane | sidecar inference does not degrade user plane | RTT, loss, TCP throughput vs B0 | exclusive | `E16/20261128T230058-paper` |
| E16B | L3 | training interference: unrestricted vs CPU quota vs cpuset | isolation removes interference | RTT/throughput deltas | exclusive | `E16B/20261129T091733-paper` |
| E18D | L3 | batching cost measured on the deployed management NF | direct cost saving | cgroup CPU, requests, bytes (9.27→6.88 ms, −26 %) | E14 | `E18D/20261129T091627-paper` |
| E24 | L3 | Nnwdaf_AnalyticsInfo NF_LOAD subset | discovery, mTLS, semantics, TS 29.520 schema conformance | checks | E14 | `E24/20261129T170444-paper` (15/16; `nwdafInfo` not retained by the Open5GS NRF) |
| E20 | derived | NWDAF-MLOps functional equivalent vs NWDAF-AIaaS | – | derived from E15 and reference E03 | E15 | `E20/20261128T233823-paper` |
| E00 | – | environment, architecture, capability discovery | provenance | – | – | `environment/` |

Timing-sensitive experiments (E16, E16B, E17, E18D) need an otherwise idle host; `run_experiments.sh` runs testbed
experiments sequentially and refuses to start while the operational framework runs.

## 2. Historical, blocked and not applicable

V2 container experiments E01–E09B, EQ, ABL, PILOT (HISTORICAL): evidence in `results/reference/containerized/` and
`functional/PILOT`, summarized in `results/reference/analysis/audit_v2.md`. They are not part of the final campaign;
they can still be run individually with `python main.py --experiment E06 --execution-mode containerized` (L2 compose
in `deployment/compose.yaml`) but this path was not re-validated in the consolidation.
E10 (O-RAN interfaces not implemented) and E12 (no RAPL energy counters) are BLOCKED; E11 (portability) is HISTORICAL
(only x86_64 validated); E22 is an alias of E13.

## 3. Profiles

| Profile | Purpose | Duration |
|---|---|---|
| `smoke` | installation check of the whole pipeline: every FINAL experiment with one seed, few windows, single repetitions; results are **not** comparable with the paper | measured: 27 min on the validation host (32 CPUs, images built), of which TLC ≈ 8.5 min and UE traffic ≈ 8 min |
| `dev` | reduced evaluation for debugging (two seeds, shorter traces) | not measured (estimate: 1–3 h) |
| `paper` | original seeds (`seed_partitions`), repetitions and workloads of the final manuscript | not re-measured; reference campaign spread over 2026-11-28/29 (E14 alone ≈ 95 min of UE traffic) |

Parameters per profile are in `config/experiments.yaml` → `profiles:`.

The analysis scripts compute the manuscript's tables and macros from the paper grid. In the `paper` profile every
analysis section must succeed. In `smoke` and `dev`, sections whose cells do not exist in the reduced grid (for
example the `recurring` trace) are skipped, listed in `analysis/skipped_sections.json` and in the campaign report
(`analysis/sections.py`); the other sections, the independent verification and the report still run.

## 4. Outputs

```
results/runs/<UTC timestamp>-<profile>/
  campaign.json            profile, git commit, code hash, image ids, steps and their status
  campaign.log             full console log
  environment/             E00 discovery
  tests/junit.xml          TESTS
  formal/                  TLC outputs
  functional/<EXP>/<run>/  L1 experiments
  operational_network/<EXP>/<run>/   L3 experiments
  analysis/                statistics, tables, figures (analysis.v3, audit_v3_tables)
  audit_v3/verification.md independent re-derivation from raw files (analysis/verify_v3.py)
  campaign_report.md       per-step status, interrupted runs, key results
  comparison.md            (paper profile) comparison with results/reference
  SHA256SUMS
```

Each run directory has `config.yaml` (resolved parameters) and `manifest.json` (experiment id, run id, execution
mode, profile, git commit, code hash, container image ids, architecture, CPU/memory limits, dataset hashes, seeds,
start/end time, status `COMPLETED` / `FAILED` / `INTERRUPTED`).

## 5. Traceability: manuscript claims → evidence

| Claim area | Experiment | Evidence (in `results/reference/`) | Analysis |
|---|---|---|---|
| Testbed is an operational 5GS | E13 | `operational_network/E13/20261128T233121-paper/milestones.csv`, `audit_v3/evidence/amf_ngap_sctp_vv.txt` | `analysis/v3.py` |
| NWDAF registration/discovery | E21 | `operational_network/E21/20261129T170509-paper/` | `analysis/v3.py` |
| Telemetry from the UPF | E14 | `operational_network/E14/20261128T211204-paper/` | `analysis/v3.py` |
| Lifecycle and adaptation on measured traces | E15, E15L | `operational_network/E15/…233214-paper`, `E15L/…090713-paper` | `analysis/v3.py`, `audit_v3_tables.py` |
| Resource-aware variant switching | E17 | `operational_network/E17/…233352-paper`, `…091059-paper` | `analysis/v3.py` |
| User-plane impact / training isolation | E16, E16B | `operational_network/E16/…230058-paper`, `E16B/…091733-paper` | `analysis/v3.py`, `audit_v3_tables.py` |
| Feedback batching cost | E18D (E18 quality) | `operational_network/E18D/…091627-paper`, `functional/E18/…102427-paper` | `audit_v3_tables.py` |
| Revocation bound | E19, E19X, FORMAL | `operational_network/E19/…225506-paper`, `E19X/…102050-paper`, `formal/lease_20261129T092517` | `analysis/v3.py` |
| Governed rollout | E23 | `functional/E23/20261129T103332-paper` | `analysis/v3.py` |
| AnalyticsInfo service | E24 | `operational_network/E24/20261129T170444-paper` | `analysis/v3.py` |
| Comparison with NWDAF-MLOps | E20 | `operational_network/E20/20261128T233823-paper` | `analysis/v3.py` |
| Verified numbers | all | `audit_v3/verification.md`, `audit_v3/recomputation.csv` | `analysis/verify_v3.py`, `scripts/verify_reference.py` |

Superseded runs that remain in `results/reference/` (kept as history, never reported): E13 `…224658` (D14), E15
`…224905` (D15), E17 `…225039` (D16, pilot), E21 `…224751` (D20), E24 `…170242`/`…170410` (D20), E23
`…2123-paper-gridA-superseded` (D10), and smoke runs.
