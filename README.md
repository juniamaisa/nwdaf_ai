# NWDAF-AIaaS: AI lifecycle management as a network function of an operational 5G core

This work operationalizes and evaluates the NWDAF-AIasS and was submitted to NOMS 2027. This work was based on the NWDAF-AIasS paper presented at the NOMS 2026 mini-conference.

NWDAF-AIaaS is a reference implementation and experimental artifact of a protocol-based framework for AI lifecycle
management in mobile networks. It extends the Network Data Analytics Function (NWDAF) with two experimental
service-based interfaces:

* **MTCP** (Model Training and Control Protocol): an operator intent becomes a trained, validated, signed and
  published model (request → data collection → training → validation → publication).
* **MEP** (Model Execution Protocol): a Distributed Execution Engine (DEE) next to the consumer network function
  requests and loads the model, runs inference locally and reports feedback that drives adaptation.

The framework runs inside a containerized 5G network built from source (Open5GS core, UERANSIM gNB/UE), registers in
the NRF as an NWDAF, exposes its forecasts through a minimal 3GPP **Nnwdaf_AnalyticsInfo** (TS 29.520, `NF_LOAD`)
subset, and runs a DEE in the UPF's network namespace that learns from UPF counters.

## Scientific motivation and relation to previous work

Release 17/18 NWDAF separates model training (MTLF) from analytics (AnLF), but leaves model orchestration, version
consistency, resource-aware execution and feedback-driven adaptation to implementations. This repository builds on:

* J. M. Oliveira, D. F. Macedo, J. M. Nogueira, *A Protocol-Based Framework for AIaaS Lifecycle Management in 6G via
  NWDAF*, CNSM 2025 (doi:10.23919/CNSM67658.2025.11297508): MTCP/MEP and the MLO/MRV/DEE/FA architecture, specified
  and model-checked in TLA+.
* J. M. Oliveira, J. M. Nogueira, A. Acquaviva, *Proposition of 6G RAN KPI as a Cognitive Integrity metric for a
  Protocol-Based AI Lifecycle Framework*, NOMS 2026: Core–RAN deployment, staged rollout and quarantine, and the
  cognitive-integrity use case whose datasets are reused here (`data/`).

This artifact implements those designs and characterizes them experimentally on a live 5G testbed (lifecycle on
measured UPF telemetry, resource-aware variant switching, user-plane interference, feedback batching cost, lease-based
revocation, NRF and AnalyticsInfo integration). See `CITATION.cff`.

## Architecture

```mermaid
flowchart LR
  subgraph RAN["UERANSIM (simulated radio)"]
    UE["UE<br/>uesimtun0"] --- GNB["gNB"]
  end
  subgraph CORE["Open5GS 5G core (docker network core5g 10.55.0.0/24)"]
    NRF["NRF<br/>10.55.0.10"]
    AMF["AMF<br/>usrsctp NGAP"]
    SMF["SMF"]
    OTHERS["AUSF · UDM · UDR · PCF · NSSF · BSF<br/>+ subscriber store"]
    subgraph UPFNS["UPF network namespace 10.55.0.7"]
      UPF["UPF (userspace, ogstun)"]
      DEE["DEE sidecar<br/>local ONNX inference<br/>telemetry sampler"]
    end
    subgraph MGMT["NWDAF-AIaaS management NF 10.55.0.40:8443"]
      MLO["MLO<br/>orchestration, policies"]
      MRV["MRV<br/>validation, signing, registry"]
      FA["FA<br/>feedback aggregation"]
      DAAAS["DAaaS"]
      TC["TrainCluster"]
      AI["Nnwdaf_AnalyticsInfo<br/>NF_LOAD"]
    end
  end
  DN["Data network 10.56.0.10"]
  GNB -- "N2 NGAP/SCTP" --> AMF
  GNB -- "N3 GTP-U" --> UPF
  SMF -- "N4 PFCP" --> UPF
  UPF -- N6 --> DN
  MGMT -- "NFRegister / heartbeat" --> NRF
  DEE -- "NFDiscovery" --> NRF
  DEE -- "MTCP + MEP (HTTP/2, TLS 1.3, mTLS, scoped tokens)" --> MGMT
  CONSUMER["AnLF-like consumer"] -- "GET /nnwdaf-analyticsinfo/v1/analytics" --> AI
```

The management NF hosts MLO, MRV, FA, DAaaS and TrainCluster in one process with logical separation
(`nwdaf/`, `daaas/`, `training/`); the DEE (`dee/`) shares the UPF's network namespace. Details:
[`docs/architecture.md`](docs/architecture.md).

## Implemented functionality

| Area | What is implemented | Validated by |
|---|---|---|
| Lifecycle | intent-driven provisioning, model reuse, resource-aware variant selection, feedback-driven retraining, validation, signed versioned artifacts, shadow and canary rollout, promotion, rollback, quarantine, retirement | tests, E15/E15L, E17, E23 |
| Execution | MEP request/load, local ONNX inference (FP32/INT8), lease-based revocation, freshness-bounded and urgent feedback | E18, E18D, E19, E19X |
| State | persistent lifecycle store (SQLite on a Docker volume), distributed failure recovery | restart check, V2 E07 |
| 5G integration | Open5GS + UERANSIM from pinned sources, userspace SCTP (usrsctp) and UPF, UE registration, PDU session, user plane | E13, `run_framework.sh check` |
| Service exposure | NRF registration, heartbeat and discovery; NRF profile advertises only `nnwdaf-analyticsinfo`; Nnwdaf_AnalyticsInfo NF_LOAD subset with TS 29.520 Rel-18 schema checks | E21, E24 |
| Security | HTTP/2 over TLS 1.3 with mutual authentication, HS256 scoped tokens, locally generated PKI | `run_framework.sh check`, `deployment/5gc/security_probe.sh` |
| Formal | TLA+ specifications (CNSM spec, implemented semantics, delayed revocation, lease model), bounded TLC | FORMAL step |

MTCP and MEP are experimental interfaces of this framework, **not** 3GPP-standardized APIs. Limitations:
[`docs/limitations.md`](docs/limitations.md).

## Supported environments

| Environment | Status |
|---|---|
| Linux x86_64, Docker Engine ≥ 24 + Compose v2 | **validated** (paper host: Ubuntu VM, 2 vCPU; consolidation: Docker 29, 32 CPUs) |
| Windows 11 + WSL2 (Docker Desktop with WSL integration, or Docker Engine in the distro) | deployment and smoke suite validated through Docker Desktop's Linux VM (see [`docs/installation.md`](docs/installation.md)) |
| Linux aarch64 | native build supported (multi-arch base image, no emulation); **not validated** |
| macOS (Docker Desktop) | expected to work like Docker Desktop on Windows; **not validated** |

Kernel SCTP and GTP modules are **not** required (usrsctp + userspace UPF). Required: `/dev/net/tun` in containers,
`NET_ADMIN`, ~8 GiB RAM for Docker, ~15 GiB disk for images.

## Quick start

```bash
git clone <repository-url> NWDAF-AIaaS      # replace with the published URL
cd NWDAF-AIaaS
chmod +x run_framework.sh run_experiments.sh

./run_framework.sh start      # builds images (first run ~10-20 min), deploys, verifies, stays online
./run_framework.sh status
./run_framework.sh demo       # AI service lifecycle on live UPF telemetry -> NF_LOAD analytics
./run_framework.sh stop       # state is preserved
```

Experiments (they refuse to run while the operational framework is up; see below):

```bash
./run_experiments.sh --profile smoke     # installation check of the whole methodology (~30 min)
./run_experiments.sh --profile paper     # full final methodology (several hours)
./run_experiments.sh --list              # experiment registry
```

## Operating the framework

`./run_framework.sh` (`start | status | check | demo | logs [svc] | stop | restart | shell | reset`) deploys the
Open5GS/UERANSIM testbed with the NWDAF-AIaaS management NF and the UPF-side DEE (compose project `nwdaf5gc`,
restart policy `unless-stopped`, persistent volumes). `start` waits on explicit readiness conditions (NRF
registrations, PFCP association, NG Setup, UE registration, PDU session, user-plane ping, NWDAF registration, DEE
discovery) and then runs the non-destructive validation suite (`check`, 48 checks). `stop` keeps models, lifecycle
state, credentials, configuration and results; only `reset` deletes volumes, after typed confirmation.
Usage and API examples: [`docs/usage.md`](docs/usage.md).

## Example API interaction

From `./run_framework.sh shell` (runner container on the core network, credentials in `deployment/secrets`):

```bash
S=deployment/secrets; M=https://10.55.0.40:8443
T=$(curl -s --http2 --cacert $S/ca.crt --cert $S/runner.crt --key $S/runner.key -H 'content-type: application/json' \
     -d "{\"client_id\":\"anlf-1\",\"client_secret\":\"$(cat $S/client_secret)\",\"scope\":\"nnwdaf-analyticsinfo\"}" \
     $M/oauth2/token | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s --http2 --cacert $S/ca.crt --cert $S/runner.crt --key $S/runner.key -H "Authorization: Bearer $T" \
     -G $M/nnwdaf-analyticsinfo/v1/analytics --data-urlencode event-id=NF_LOAD \
     --data-urlencode 'event-filter={"nfTypes":["UPF"]}'
```

## Full experimental execution

`./run_experiments.sh` executes the final methodology in dependency order — automated tests, TLC model checking, L1
experiments (E18, E23, E19X), then the testbed experiments (E13, E21, E14, E15, E15L, E17, E19, E16, E16B, E18D,
E24) on a dedicated, freshly created testbed (`nwdaf5gc-exp`, own volumes), then the derived E20, the statistics,
tables, figures, independent verification and a campaign report. Profiles: `smoke`, `dev`, `paper` (default; original
seeds, repetitions and workloads). `--experiment E17` or `--experiment E18,E19,E24` selects experiments; `--resume`
continues an interrupted campaign if source and configuration are unchanged. Details:
[`docs/experiments.md`](docs/experiments.md).

## Outputs and reproducibility

```
results/reference/   verified evidence of the final manuscript (read-only, checksummed in RELEASE_MANIFEST.json)
results/runs/        new executions: one directory per campaign (git-ignored)
```

Each run directory holds `config.yaml`, `manifest.json` (experiment and run id, git commit, code hash, image ids,
architecture, resources, dataset hashes, seeds, status) and raw measurements. `./run_experiments.sh --regen-reference`
re-runs the manuscript analysis on a copy of the reference raw data; `--compare` contrasts a campaign with the
reference (exact for counts, tolerance-based for measured quantities). See
[`docs/reproduction.md`](docs/reproduction.md).

## Known limitations

Single host, simulated radio (UERANSIM), userspace SCTP and UPF; no O-RAN interfaces; no energy measurement; MTCP/MEP
are not standardized; one UPF consumer in the operational deployment; the lifecycle advances in windows driven by the
DEE control API (demo/experiments) rather than autonomously. Full list: [`docs/limitations.md`](docs/limitations.md).

## Repository map

| Path | Content |
|---|---|
| `run_framework.sh`, `run_experiments.sh` | the two entry points |
| `nwdaf/` | MLO, MRV, FA, store, API (MTCP/MEP, AnalyticsInfo), NRF client, OpenAPI checks |
| `dee/`, `daaas/`, `training/`, `use_cases/` | DEE runtime and agent, data service, model families/trainer, UC1/UC3 |
| `deployment/` | Dockerfiles, build script, PKI generation, Open5GS/UERANSIM testbed (`5gc/`), L2 compose |
| `experiments/`, `analysis/` | experiment implementations, statistics/tables/figures |
| `protocols/` | OpenAPI of MTCP/MEP, TLA+ specifications and TLC runners |
| `config/` | framework, intents, experiment profiles and registry |
| `scripts/` | campaign orchestration, operational checks and demo, shared shell library |
| `data/` | UC1 datasets (NOMS 2026 subsets) and models |
| `docs/` | installation, usage, configuration, experiments, reproduction, security, troubleshooting, audit record |

## Citation and license

Cite the software with `CITATION.cff` and the previous publications listed there. **License: not yet selected by the
project owner** — see `LICENSE`. Third-party components keep their licenses (`THIRD_PARTY.md`).