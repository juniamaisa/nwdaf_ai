# Using the operational framework

## 1. Commands

| Command | Effect |
|---|---|
| `./run_framework.sh start` | environment checks → image build/reuse → TUN/NET_ADMIN check → PKI and credentials → data store, NRF, core NFs → NWDAF-AIaaS management NF + DEE in the UPF namespace → gNB, UE → readiness conditions → 48 operational checks → endpoints. Leaves everything running (`restart: unless-stopped`). |
| `./run_framework.sh status` | containers, NRF registrations, NWDAF profile, UE PDU session, DEE active/standby model and feedback outbox, registry (jobs, model versions), deployments, FA counters, recent decisions, error lines of the last 15 min |
| `./run_framework.sh check` | the non-destructive validation suite again (never resets state or restarts NFs); JSON report in `results/runs/framework/checks/` |
| `./run_framework.sh demo [--history 8] [--windows 8] [--scenario abrupt] [--seed 4801]` | AI service on live UPF telemetry (below) |
| `./run_framework.sh logs [service ...] [--follow]` | logs of `nrf amf smf upf gnb ue nwdaf-aiaas dee-upf` (or the given services) |
| `./run_framework.sh stop` | `docker compose down` without `-v`: volumes `nwdaf5gc_nwdaf-state` (registry, artifacts, lifecycle state) and `nwdaf5gc_dee-upf-models` survive, as do `deployment/secrets`, generated configs and `results/` |
| `./run_framework.sh restart` | snapshot of the registry → stop → start → verifies that every model version and MTCP job is still present |
| `./run_framework.sh shell` | bash in the runner container on the core network with the repository and credentials mounted |
| `./run_framework.sh reset` | deletes the framework volumes after typing the project name |

Environment variables: `NWDAF_PROJECT` (compose project, default `nwdaf5gc`), `MGMT_CPUS`, `MGMT_MEM`, `DEE_CPUS`,
`DEE_MEM`, `UPF_CPUS`, `MGMT_PORT` (host loopback port of the manager, default 8443). See `docs/configuration.md`.

## 2. AI service demonstration (UPF load prediction)

`./run_framework.sh demo` exercises the full chain with the validated UC3 use case (`use_cases/load_prediction.py`,
intent template `load` in `config/intents.yaml`):

| Step | What happens | Component |
|---|---|---|
| 1 | The UE sends UDP traffic following a rate profile (`trafficgen.py`) through gNB → UPF (GTP-U) → DN; the DEE samples the UPF's `ogstun` counters every 0.25 s and scrapes the UPF metrics endpoint | Open5GS, UERANSIM, DEE telemetry |
| 2 | The DEE delivers the history windows to DAaaS and submits the MTCP intent | DAaaS, MTCP |
| 3 | The MLO trains (TrainCluster), the MRV validates against the intent constraints (MAE, p95 latency, memory), signs and publishes the model | MLO, MRV |
| 4 | The DEE requests the model over MEP, downloads and verifies the artifact, and loads it | MEP, DEE |
| 5 | For each window: local inference, ground truth from the next window, feedback reports (batched, urgent on violations) | DEE, FA |
| 6 | The MLO decides adaptations (retrain, variant change, rollback) from the aggregated feedback | MLO |
| 7 | An AnLF-like consumer requests `NF_LOAD` analytics; the response carries the DEE forecast of the UPF load | Nnwdaf_AnalyticsInfo |

Evidence is written to `results/runs/framework/demo/<timestamp>/` (measured series, admission, per-window rows,
AnalyticsInfo response, registry). Resource-aware adaptation (variant change under a CPU quota) is not triggered by the
demo; it is exercised by experiment E17 (`./run_experiments.sh --experiment E17`), which changes the DEE CPU quota.

## 3. API examples

All requests go to the management NF at `https://10.55.0.40:8443` (from the core network, e.g. inside
`./run_framework.sh shell`) or `https://127.0.0.1:8443` (host loopback on native Linux). TLS 1.3 with a client
certificate is mandatory; every API except `/health` requires a bearer token with the matching scope:

| Scope | APIs |
|---|---|
| `nnwdaf-analyticsinfo` | `GET /nnwdaf-analyticsinfo/v1/analytics` |
| `nnwdaf-aiaas-mtcp` | `POST /mtcp/requests`, `GET /mtcp/requests/{id}` |
| `nnwdaf-aiaas-mep` | `POST /mep/requests`, `GET /mep/artifacts/{sha}`, `POST /mep/reports`, `POST /daaas/windows`, `POST /mep/subscriptions`, `GET /mep/subscriptions/{consumer}/events` |
| `nnwdaf-aiaas-admin` | `GET /admin/state`, `GET /admin/nrf`, `POST /mtcp/models/{id}/decommission`, `POST /admin/reset` (experiments only) |

The token endpoint (`POST /oauth2/token`, emulating the NRF access-token service) issues a token with the requested
known scopes to any client id that presents the shared client secret; the client id becomes the token subject, and
non-admin consumers may act only for their own `consumer_id`. Holding the client secret therefore grants every scope,
including admin (see `docs/security.md`). The experiment harness signs its admin tokens directly with the JWT secret
(`experiments/cluster.py`, `Stack.admin_token`).

```bash
./run_framework.sh shell          # then, inside the container:
S=deployment/secrets; M=https://10.55.0.40:8443
C="--http2 -s --cacert $S/ca.crt --cert $S/runner.crt --key $S/runner.key"
tok() { curl $C -H 'content-type: application/json' -d "{\"client_id\":\"$1\",\"client_secret\":\"$(cat $S/client_secret)\",\"scope\":\"$2\"}" \
        $M/oauth2/token | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])'; }

# NF_LOAD analytics for UPFs (TS 29.520 AnalyticsData; 204 until a forecast exists)
curl $C -H "Authorization: Bearer $(tok anlf-1 nnwdaf-analyticsinfo)" -G $M/nnwdaf-analyticsinfo/v1/analytics \
     --data-urlencode event-id=NF_LOAD --data-urlencode 'event-filter={"nfTypes":["UPF"]}'

# MTCP: submit an intent for consumer upf-2 (body = Intent schema, nwdaf/common.py; Idempotency-Key required).
# Training data for upf-2 must first be delivered through POST /daaas/windows (the DEE does this; see dee/session.py).
T=$(tok upf-2 nnwdaf-aiaas-mtcp)
curl $C -H "Authorization: Bearer $T" -H 'Idempotency-Key: demo-1' -H 'content-type: application/json' $M/mtcp/requests -d '{
  "intent_id": "intent-upf-2", "consumer_id": "upf-2", "service": "load_prediction", "task": "regression",
  "data_source": "daaas://upf/load",
  "execution_profile": {"placement": "local", "runtime": "onnx", "precision": "fp32", "architecture": "x86_64"},
  "constraints": {"max_mae": 0.15, "max_p95_latency_ms": 2.0, "max_memory_mb": 32},
  "adaptation_policy": {"enabled": true, "strategy": "feedback_triggered", "rollout": "canary"},
  "training": {"family": "mlp", "epochs": 30, "batch_size": 128, "lr": 0.003}}'
curl $C -H "Authorization: Bearer $T" $M/mtcp/requests/<request_id>          # lifecycle request status

# MEP: model for the admitted consumer upf-1 (signed manifest + artifact URL), lifecycle events
T=$(tok upf-1 nnwdaf-aiaas-mep)
curl $C -H "Authorization: Bearer $T" -H 'content-type: application/json' $M/mep/requests \
     -d '{"consumer_id":"upf-1","service":"load_prediction"}'
curl $C -H "Authorization: Bearer $T" "$M/mep/subscriptions/upf-1/events?after=0"

# Registry, active deployments, decisions, feedback counters (admin token, as the harness signs it)
A=$(python3 -c 'from experiments.cluster import Stack; print(Stack.admin_token())')
curl $C -H "Authorization: Bearer $A" $M/admin/state | python3 -m json.tool | head -60
curl $C -H "Authorization: Bearer $A" $M/admin/nrf

# NRF (Open5GS, cleartext HTTP/2): the NWDAF profile and its single advertised service
curl -s --http2-prior-knowledge 'http://10.55.0.10:7777/nnrf-disc/v1/nf-instances?target-nf-type=NWDAF&requester-nf-type=NEF&service-names=nnwdaf-analyticsinfo'

# DEE testbed-control API (plain HTTP inside the UPF namespace; not part of MEP)
curl -s http://10.55.0.7:9000/stats        # active/standby model, feedback outbox, DAaaS backlog
curl -s http://10.55.0.7:9000/manager      # manager URL discovered through the NRF
```

The OpenAPI description of MTCP/MEP is in `protocols/openapi.yaml`. Python equivalents of these calls are in
`scripts/framework_ops.py`.

## 4. Continuous operation

The NFs, the management NF and the DEE run with `restart: unless-stopped`; the management NF re-registers with the
NRF when its heartbeat is rejected (`nwdaf/nrf.py`), and the lifecycle state lives on the `nwdaf-state` volume.
After a Docker or host restart the containers come back automatically; run `./run_framework.sh check` to confirm, or
`./run_framework.sh restart` for an orderly re-deployment (it re-establishes the UE session and the DEE namespace
binding). The DEE shares the UPF's network namespace (`network_mode: service:upf`): if only the UPF container is
restarted, recreate the DEE with `./run_framework.sh restart` (Docker does not re-attach a running container to a new
namespace).

The lifecycle advances in *windows*: in the demo and in the experiments, the DEE control API (`/setup`, `/run`)
drives the windows over captured telemetry. The framework does not run an autonomous telemetry→inference loop
without a driver; see `docs/limitations.md`.
