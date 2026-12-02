# Architecture, protocols and configuration reference

## 1. Components and code map

| Logical component | Responsibility | Code |
|---|---|---|
| **MLO** Model Lifecycle Orchestrator | intent admission/validation, MTCP execution, feasible-set model selection, governed deployment (direct/shadow/canary, promotion, STANDBY rollback), controller idlm-v1, decommission, recovery coordination | `nwdaf/mlo.py` |
| **MRV** Model Registry and Validator | content-addressed immutable artifacts, versions, manifests with provenance, executable gates, Ed25519 signing, publication (idempotent), quarantine, retirement | `nwdaf/mrv.py` |
| **FA** Feedback Aggregator | MEP-Report validation, deduplication, version attribution, delayed ground truth, per-constraint SLA, PSI drift, candidate tracking, freshness | `nwdaf/fa.py` |
| **DEE** Distributed Execution Engine | MEP client, signature/hash/schema/opset verification, ONNX Runtime inference, shadow/canary execution, atomic swap with in-memory standby, bounded asynchronous feedback, autonomous operation | `dee/runtime.py` |
| TrainCluster | training, fine-tuning, INT8 QOperator quantization, ONNX export | `training/trainer.py` |
| DAaaS | dataset registration (content hash), provenance, operational ground-truth buffers, chronological train/validation provisioning | `daaas/collector.py` |
| Persistence | three state machines (job, artifact, deployment), events, decisions, idempotency, feedback | `nwdaf/store.py` (SQLite WAL) |
| Service API | `/mtcp`, `/mep`, token endpoint, ProblemDetails, metrics | `nwdaf/api.py`, `protocols/openapi.yaml` |

MLO, MRV and FA run in one management process (logical separation preserved, plan §8); DEEs are separate
consumers (in-process ASGI transport in trace-driven experiments, separate OS processes over TCP in E03/E04/E07/E09).

Deviations from the reference stack (plan §8), each justified by the evaluated scope: SQLite instead of
PostgreSQL (single management process; WAL gives durable, transactional state); local content-addressed storage
instead of MLflow/MinIO (MRV governance is the contribution; artifact storage is 30 lines); uvicorn HTTP/1.1
instead of Hypercorn HTTP/2 (clients lacked h2c prior-knowledge support); Prometheus text endpoint (`/metrics`: per-route request counts, bytes and time; FA counters; per-consumer feedback age and latest PSI drift) without a
Prometheus server; no OpenTelemetry (monotonic in-process timers instead); no Docker/Kubernetes runtime available
in the build environment (a Compose file is provided but was not executed).

## 2. State machines (`nwdaf/store.py`, Fig. `fig03_state_machines`)

* **Job:** REQUESTED → DATA_COLLECTION → TRAINING → VALIDATION → PUBLISHED; REQUESTED → REUSED | REJECTED;
  VALIDATION → REJECTED; any non-terminal → FAILED. REUSED and REJECTED are refinements (terminal outcomes for
  model reuse and unsatisfiable/gate-failed intents).
* **Artifact:** VALIDATED → PUBLISHED → RETIRED; VALIDATED/PUBLISHED → QUARANTINED; gate failure → FAILED.
  Only PUBLISHED artifacts are loadable (no-stale-load).
* **Deployment (per consumer):** ∅ → SHADOW | CANARY | ACTIVE; SHADOW → CANARY | ACTIVE | FAILED; CANARY →
  ACTIVE | FAILED; ACTIVE → STANDBY | FAILED; STANDBY → ACTIVE (authorized rollback, artifact must be PUBLISHED);
  all → RETIRED. Guard: at most one ACTIVE per (consumer, service). One STANDBY is retained.

## 3. MTCP

| Operation | Realisation |
|---|---|
| MTCP-Request | `POST /mtcp/requests` (Intent JSON, `Idempotency-Key` header, scope `nnwdaf-aiaas-mtcp`) → 202 `{request_id, created, state}` |
| MTCP-DataCollect | `DAaaS.collect` (internal, instrumented phase) |
| MTCP-Train | `trainer.train` with bounded retries and epoch escalation |
| MTCP-Validate | `MRV.validate` – gates: quality (absolute, or improvement over a violating incumbent when enabled), latency p95, memory, compatibility (input shape, opset ≤ 17, precision, architecture), integrity (SHA-256), provenance, SBOM-lite |
| MTCP-Publish | `MRV.publish` – Ed25519-signed manifest with `valid_until`; idempotent; `UNIQUE(request_id)` |
| MTCP-Status | `GET /mtcp/requests/{id}` – state + persisted history + result |
| MTCP-Decommission | `POST /mtcp/models/{model_id}/decommission` `{version, force}` (scope admin; guard against stranding an active consumer) |

## 4. MEP

| Operation | Realisation |
|---|---|
| MEP-Subscribe | `POST /mep/subscriptions` → events via `GET /mep/subscriptions/{consumer}/events?after=seq` (`activate`, `deploy{mode,fraction}`, `revoke`) |
| MEP-Request | `POST /mep/requests` `{consumer_id, service}` → signed manifest + artifact URL (selection from the admitted intent) |
| MEP-Load | `GET /mep/artifacts/{sha256}` (410 unless PUBLISHED) + DEE verification; `load_ack` / `load_failure{reason}` reports |
| MEP-Infer | local ONNX Runtime call in the DEE |
| MEP-Report | `POST /mep/reports` `{reports:[…]}` ≤ 512 per batch; kinds `runtime`, `ground_truth`, `load_ack`, `load_failure`; roles `active`, `shadow`, `canary`; attributed to `model_uri` + `model_version`; deduplicated by (consumer, model, window, kind/role) |

Example feedback record: see `protocols/openapi.yaml#/components/schemas/MEPReport`.

## 5. Controller idlm-v1 (`MLO._control`)

On each active ground-truth report of window *w*: evaluate per-constraint SLA (unavailable ≠ satisfied); keep a
k-of-(k+1) violation history; on sustained violation respect in-progress rollouts, cooldown and budget; runtime-only
violation → `CHANGE_MODEL_VARIANT` via feasible-set selection; quality violation → `REUSE_MODEL` if a retained
validated version satisfies the intent on the newest labelled windows, else `FINE_TUNE_MODEL` (scarce post-change
data, episode mode) or `RETRAIN_MODEL` (sliding window); candidate deployed through the configured rollout;
promotion if not worse than the incumbent on the same windows (and compliant when the incumbent is compliant);
post-promotion guard → `ROLLBACK_MODEL` to an authorized STANDBY; integrity/signature failure at load →
`QUARANTINE_MODEL`. Every decision is persisted with reason, observations, policy version and outcome
(`decisions` table).

## 6. Configuration reference (`config/framework.yaml`, `config/intents.yaml`, `config/experiments.yaml`)

| Key | Default | Meaning |
|---|---|---|
| framework.runtime_dir | runtime | DB, artifacts, keys |
| framework.manifest_validity_s | 86400 | autonomous-operation bound for DEEs |
| framework.max_concurrent_lifecycles | 2 | TrainCluster concurrency |
| framework.max_report_batch | 512 | MEP-Report batch bound (413 above) |
| framework.auth.* | enabled, HS256 | token issuer/TTL; secret from `NWDAF_JWT_SECRET` |
| controller.violation_windows | 3 | k in k-of-(k+1) hysteresis |
| controller.cooldown_windows | 4 | windows after a model change before another adaptation |
| controller.adaptation_budget | 20 | adaptations per consumer per run |
| controller.max_retries | 2 | TrainCluster retries per request |
| controller.rollout | shadow | direct / shadow / canary |
| controller.observation_windows | 2 | shadow/canary observation before promotion |
| controller.canary_fraction | 0.5 | traffic fraction served by a canary |
| controller.promotion_epsilon | 0.0 | tolerance of the promotion comparison |
| controller.rollback_guard_windows | 3 | post-promotion rollback window |
| controller.reuse_enabled | true | reuse retained versions before training |
| dee.buffer_max_reports | 2000 | bounded DEE feedback buffer |
| dee.delivery_retries | 3 | per flush |
| daaas.recent_windows_for_training | 48 | sliding training window |
| controller.reuse_eval_windows, recovery_windows, retry_backoff_windows, max_epoch_escalation | 2, 3, 2, 4 | idlm-v1 constants |
| controller.training_data, min_episode_windows, fine_tune, full_retrain_windows | sliding, 4, true, 12 | data selection for (re)training |
| controller.validation_windows, quality_gate, improvement_min_gain | 3, improvement, 0.1 | MTCP-Validate data and quality-gate mode |
| controller.adapt, gates, rollback, periodic_windows | true, true, true, 0 | switches used by baselines/ablations (`POLICIES` in `nwdaf/mlo.py`) |

Validation: `load_config` rejects unknown rollout modes, negative windows and canary fractions outside (0,1);
`Intent` rejects unknown tasks and constraints. `python main.py --mode check` validates configuration and data.
