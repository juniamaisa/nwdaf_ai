"""NWDAF-AIaaS service-based interface: /mtcp and /mep (proposed experimental SBA services, not 3GPP APIs),
OAuth2-style bearer tokens with scopes (emulated NRF token endpoint, TS 29.510 pattern), idempotency,
ProblemDetails errors (TS 29.500 pattern) and Prometheus metrics."""
from __future__ import annotations

import hmac
import os
import time
from pathlib import Path

import jwt
from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, ValidationError

from daaas.collector import DAaaS
from nwdaf.common import ROOT, Intent, load_config, new_id, unpack
from nwdaf.fa import FA
from nwdaf.mlo import MLO
from nwdaf.mrv import MRV
from nwdaf.store import Store, TransitionError

SCOPES = {"mtcp": "nnwdaf-aiaas-mtcp", "mep": "nnwdaf-aiaas-mep", "admin": "nnwdaf-aiaas-admin",
          "analyticsinfo": "nnwdaf-analyticsinfo"}       # TS 29.520 Nnwdaf_AnalyticsInfo scope


class Framework:
    """Composition root: MLO, MRV and FA share one management process (logical separation preserved)."""

    def __init__(self, cfg: dict | None = None, runtime_dir: Path | None = None, policy: str = "proposed",
                 overrides: dict | None = None, sync: bool = True, seed: int = 0):
        self.cfg = cfg or load_config()
        self.dir = Path(runtime_dir or ROOT / self.cfg["framework"]["runtime_dir"])
        self.store = Store(self.dir / "nwdaf.db")
        self.mrv = MRV(self.store, self.dir, self.cfg["framework"]["manifest_validity_s"])
        self.fa = FA(self.store)
        self.daaas = DAaaS(self.cfg["daaas"]["recent_windows_for_training"])
        self.mlo = MLO(self.cfg, self.store, self.mrv, self.fa, self.daaas, policy, overrides, sync, seed)
        a = self.cfg["framework"]["auth"]
        self.auth_enabled = a["enabled"]
        self.secret = _secret(a["secret_env"], a["default_secret"])
        self.client_secret = _secret(a["client_secret_env"], a["default_client_secret"])
        self.ttl, self.issuer = a["token_ttl_s"], a["issuer"]

    def reset(self, policy: str = "proposed", overrides: dict | None = None, seed: int = 0):
        """Experiment control: discard lifecycle state and start a fresh management instance in place."""
        import shutil
        self.store.db.close()
        for p in (self.dir / "nwdaf.db", self.dir / "nwdaf.db-wal", self.dir / "nwdaf.db-shm"):
            p.unlink(missing_ok=True)
        shutil.rmtree(self.dir / "artifacts", ignore_errors=True)
        self.store = Store(self.dir / "nwdaf.db")
        self.mrv = MRV(self.store, self.dir, self.cfg["framework"]["manifest_validity_s"])
        self.fa = FA(self.store)
        self.daaas = DAaaS(self.cfg["daaas"]["recent_windows_for_training"])
        self.mlo = MLO(self.cfg, self.store, self.mrv, self.fa, self.daaas, policy, overrides, self.mlo.sync, seed)

    def token(self, sub: str, scopes: list[str]) -> str:
        now = int(time.time())
        return jwt.encode({"sub": sub, "scope": " ".join(scopes), "iss": self.issuer, "iat": now,
                           "exp": now + self.ttl, "jti": new_id("jti")}, self.secret, algorithm="HS256")


def problem(status: int, title: str, detail: str = "", cause: str = "", invalid_params: list | None = None) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail, "cause": cause}
    if invalid_params:
        body["invalidParams"] = invalid_params
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


def _secret(env: str, default: str) -> str:
    """Secret from <ENV>_FILE (container secrets), else <ENV>, else the local-experiment default."""
    f = os.environ.get(env + "_FILE")
    if f and os.path.exists(f):
        return open(f).read().strip()
    return os.environ.get(env, default)


class Decommission(BaseModel):
    version: int
    force: bool = False


class ModelRequest(BaseModel):
    consumer_id: str
    service: str


class Reports(BaseModel):
    reports: list[dict]


class Subscription(BaseModel):
    consumer_id: str
    service: str


class TokenRequest(BaseModel):
    client_id: str
    client_secret: str
    scope: str


def create_app(fw: Framework) -> FastAPI:
    app = FastAPI(title="NWDAF-AIaaS MTCP/MEP", version="1.0.0",
                  description="Proposed experimental service-based interfaces for AI lifecycle management via NWDAF. "
                              "Not 3GPP-standardized APIs.")
    app.state.fw = fw
    stats = app.state.stats = {}

    @app.middleware("http")
    async def account(request: Request, call_next):
        t = time.perf_counter()
        body = await request.body()
        resp = await call_next(request)
        route = request.scope.get("route")
        key = f"{request.method} {route.path if route else request.url.path}"
        s = stats.setdefault(key, {"count": 0, "bytes_in": 0, "bytes_out": 0, "seconds": 0.0})
        s["count"] += 1; s["bytes_in"] += len(body); s["seconds"] += time.perf_counter() - t
        s["bytes_out"] += int(resp.headers.get("content-length", 0))
        return resp

    @app.exception_handler(RequestValidationError)
    async def _bad(_, exc):
        return problem(400, "Bad Request", str(exc.errors())[:500], "MANDATORY_IE_INCORRECT")

    def require(kind: str):
        def dep(request: Request, authorization: str = Header(default="")):
            t = time.perf_counter()
            try:
                return _check(authorization)
            finally:
                request.state.auth_ms = (time.perf_counter() - t) * 1e3

        def _check(authorization):
            if not fw.auth_enabled:
                return {"sub": "*", "scope": " ".join(SCOPES.values())}
            if not authorization.startswith("Bearer "):
                raise _Auth(401, "missing bearer token")
            try:
                claims = jwt.decode(authorization[7:], fw.secret, algorithms=["HS256"], issuer=fw.issuer)
            except jwt.PyJWTError as e:
                raise _Auth(401, f"invalid token: {e}")
            if SCOPES[kind] not in claims["scope"].split() and SCOPES["admin"] not in claims["scope"].split():
                raise _Auth(403, f"scope {SCOPES[kind]} required")
            return claims
        return dep

    @app.exception_handler(_Auth)
    async def _auth(_, exc):
        return problem(exc.status, "Unauthorized" if exc.status == 401 else "Forbidden", exc.detail,
                       "INVALID_TOKEN" if exc.status == 401 else "INSUFFICIENT_SCOPE")

    @app.exception_handler(TransitionError)
    async def _conflict(_, exc):
        return problem(409, "Conflict", str(exc), "INVALID_STATE_TRANSITION")

    def owns(claims, consumer_id):
        if fw.auth_enabled and claims["sub"] not in (consumer_id, "*") and SCOPES["admin"] not in claims["scope"]:
            raise _Auth(403, f"token subject {claims['sub']} may not act for {consumer_id}")

    # ------------------------------------------------------------------ emulated NRF token endpoint
    @app.post("/oauth2/token")
    def token(req: TokenRequest):
        if not hmac.compare_digest(req.client_secret, fw.client_secret):
            return problem(401, "Unauthorized", "invalid client credentials", "INVALID_CLIENT")
        scopes = [s for s in req.scope.split() if s in SCOPES.values()]
        return {"access_token": fw.token(req.client_id, scopes), "token_type": "Bearer", "expires_in": fw.ttl}

    # ------------------------------------------------------------------ Nnwdaf_AnalyticsInfo (TS 29.520 subset)
    @app.get("/nnwdaf-analyticsinfo/v1/analytics")
    def analytics_info(event_id: str | None = Query(None, alias="event-id"), event_filter: str | None = Query(None, alias="event-filter"),
                       ana_req: str | None = Query(None, alias="ana-req"), claims=Depends(require("analyticsinfo"))):
        from nwdaf import analyticsinfo as ai
        try:
            code, body = ai.analytics(fw, event_id, event_filter, ana_req)
        except ai.QueryError as e:
            return problem(400, "Bad Request", e.detail, e.cause, [{"param": e.param, "reason": e.detail}] if e.param else None)
        return Response(status_code=204) if code == 204 else JSONResponse(body)

    # ------------------------------------------------------------------ MTCP
    @app.post("/mtcp/requests", status_code=202)
    def mtcp_request(body: dict, idempotency_key: str = Header(default=""), claims=Depends(require("mtcp"))):
        if not idempotency_key:
            return problem(400, "Bad Request", "Idempotency-Key header required", "MANDATORY_IE_MISSING")
        try:
            intent = Intent(**body).model_dump()
        except ValidationError as e:
            return problem(400, "Bad Request", str(e.errors())[:500], "MANDATORY_IE_INCORRECT")
        owns(claims, intent["consumer_id"])
        rid, new = fw.mlo.submit(intent, idem_key=f"{intent['consumer_id']}:{idempotency_key}")
        return {"request_id": rid, "created": new, "state": fw.store.job(rid)["state"]}

    @app.get("/mtcp/requests/{rid}")
    def mtcp_status(rid: str, claims=Depends(require("mtcp"))):
        j = fw.store.job(rid)
        return j if j else problem(404, "Not Found", rid, "REQUEST_NOT_FOUND")

    @app.post("/mtcp/models/{model_id}/decommission")
    def decommission(model_id: str, body: Decommission, claims=Depends(require("admin"))):
        r = fw.mlo.decommission(f"nwdaf://mrv/{model_id}/v{body.version}", force=body.force)
        return r if r["ok"] else problem(409, "Conflict", r["error"], "DECOMMISSION_REFUSED")

    # ------------------------------------------------------------------ MEP
    @app.post("/mep/requests")
    def mep_request(body: ModelRequest, claims=Depends(require("mep"))):
        owns(claims, body.consumer_id)
        intent = fw.store.intent_get(consumer_id=body.consumer_id, service=body.service)
        if not intent:
            return problem(404, "Not Found", "no admitted intent for consumer/service", "INTENT_NOT_FOUND")
        uri = fw.mlo._active(body.consumer_id, body.service)
        if not uri:
            uri = fw.mlo.select(body.consumer_id, body.service, intent["execution_profile"], intent["constraints"])
            if not uri:
                return problem(404, "Not Found", "no compatible validated model", "MODEL_NOT_AVAILABLE")
            fw.mlo.deploy(body.consumer_id, body.service, uri, mode="direct")
        sm = fw.mrv.signed_manifest(uri)
        return sm | {"artifact_url": f"/mep/artifacts/{sm['manifest']['sha256']}"}

    @app.get("/mep/artifacts/{sha}")
    def artifact(sha: str, claims=Depends(require("mep"))):
        rows = [a for a in fw.store.artifacts() if a["sha256"] == sha]
        if not rows or all(a["state"] != "PUBLISHED" for a in rows):
            return problem(410, "Gone", "artifact not published (retired, quarantined or unknown)", "MODEL_NOT_LOADABLE")
        return Response(fw.mrv.read(sha), media_type="application/octet-stream")

    @app.post("/mep/reports")
    async def reports(request: Request, claims=Depends(require("mep"))):
        import json as _json
        t0, c0 = time.perf_counter(), time.thread_time()
        raw = await request.body()
        try:
            body = Reports(**_json.loads(raw))
        except Exception as e:  # noqa: BLE001
            return problem(400, "Bad Request", repr(e)[:300], "MANDATORY_IE_INCORRECT")
        t1 = time.perf_counter()
        if len(body.reports) > fw.cfg["framework"]["max_report_batch"]:
            return problem(413, "Payload Too Large", "report batch too large", "BATCH_TOO_LARGE")
        acc = dup = rej = 0
        fa_s = mlo_s = 0.0
        dec = {"validate": 0.0, "db": 0.0, "aggregate": 0.0}
        for r in body.reports:
            owns(claims, r.get("consumer_id", ""))
            a = time.perf_counter(); res = fw.fa.receive(r); fa_s += time.perf_counter() - a
            for k, v in fw.fa.cost().items():
                if k in dec:
                    dec[k] += v
            if res["accepted"] and not res["duplicate"]:
                acc += 1
                a = time.perf_counter(); fw.mlo.on_report(r); mlo_s += time.perf_counter() - a
            elif res["duplicate"]:
                dup += 1
            else:
                rej += 1
        tt = (time.perf_counter() - t0) * 1e3
        st = (f"auth;dur={request.state.auth_ms:.3f}, parse;dur={(t1 - t0) * 1e3:.3f}, fa;dur={fa_s * 1e3:.3f}, "
              f"validate;dur={dec['validate'] * 1e3:.3f}, db;dur={dec['db'] * 1e3:.3f}, aggregate;dur={dec['aggregate'] * 1e3:.3f}, "
              f"mlo;dur={mlo_s * 1e3:.3f}, handler;dur={tt:.3f}, cpu;dur={(time.thread_time() - c0) * 1e3:.3f}")
        return JSONResponse({"accepted": acc, "duplicates": dup, "rejected": rej}, headers={"Server-Timing": st})

    @app.post("/daaas/windows")
    def daaas_windows(body: dict, claims=Depends(require("mep"))):
        """DAaaS data collection: a consumer delivers ground-truth-labelled operational windows."""
        owns(claims, body.get("consumer_id", ""))
        for w in body["windows"]:
            fw.daaas.ingest(body["consumer_id"], body["service"], int(w["window_id"]), unpack(w["X"]), unpack(w["y"]))
        return {"ingested": len(body["windows"])}

    @app.get("/admin/nrf")
    def nrf_state(claims=Depends(require("admin"))):
        reg = getattr(app.state, "nrf", None)
        return {"registered": False} if reg is None else {"nf_instance_id": reg.id, "nrf": reg.nrf_uri, "log": reg.log[-20:]}

    @app.post("/admin/reset")
    def admin_reset(body: dict, claims=Depends(require("admin"))):
        from nwdaf.mlo import POLICIES
        if body.get("policy", "proposed") not in POLICIES:
            return JSONResponse({"title": "Bad Request", "status": 400, "cause": "UNKNOWN_POLICY", "detail": f"one of {sorted(POLICIES)}"}, 400, media_type="application/problem+json")
        fw.reset(body.get("policy", "proposed"), body.get("overrides"), int(body.get("seed", 0)))
        return {"reset": True, "policy": fw.mlo.policy}

    @app.post("/admin/fixture")
    def admin_fixture(body: dict, claims=Depends(require("admin"))):
        """Governance-test fixture (E08): inject a candidate derived from the consumer's ACTIVE model with a controlled
        multiplicative output error (y' = (1+gain) y) and start its rollout. Bypasses MRV quality gates on purpose
        (the experiment evaluates the rollout decision); artifact manifest is marked 'fixture'."""
        from training.fixtures import inject
        return inject(fw, body["consumer_id"], body["service"], float(body["gain"]), body["mode"])

    @app.get("/admin/state")
    def admin_state(claims=Depends(require("admin"))):
        q = fw.store.q
        return {"jobs": [dict(zip(["request_id", "trigger", "state", "result"], r)) for r in
                         q("SELECT request_id, trigger, state, result FROM jobs")],
                "artifacts": [{**{k: a[k] for k in ("model_uri", "state", "size", "sha256")},
                               "quality_status": a["manifest"].get("quality_status"),
                               "policy_version": a["manifest"].get("policy_version"),
                               "precision": a["manifest"].get("precision"),
                               "validation": a["manifest"].get("validation"),
                               "runtime": a["manifest"].get("runtime"),
                               "model": a["manifest"].get("model"),
                               "fixture": bool(a["manifest"]["provenance"]["dataset"].get("fixture"))}
                              for a in fw.store.artifacts()],
                "deployments": fw.store.deployments(), "decisions": fw.store.decisions(),
                "timings": fw.mlo.timings, "fa": fw.fa.counters, "policy": fw.mlo.policy, "pid": os.getpid()}

    @app.post("/mep/subscriptions", status_code=201)
    def subscribe(body: Subscription, claims=Depends(require("mep"))):
        owns(claims, body.consumer_id)
        return {"subscription_id": f"sub-{body.consumer_id}-{body.service}",
                "events_url": f"/mep/subscriptions/{body.consumer_id}/events"}

    @app.get("/mep/subscriptions/{consumer_id}/events")
    def events(consumer_id: str, after: int = 0, claims=Depends(require("mep"))):
        owns(claims, consumer_id)
        return {"events": fw.store.events_after(consumer_id, after)}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics():
        lines = []
        for k, s in stats.items():
            lbl = k.replace('"', "")
            for m in ("count", "bytes_in", "bytes_out", "seconds"):
                lines.append(f'nwdaf_http_{m}{{route="{lbl}"}} {s[m]}')
        for m, v in fw.fa.counters.items():
            lines.append(f"nwdaf_fa_reports_{m} {v}")
        for cid in fw.fa.status:
            fr, dr = fw.fa.freshness_s(cid), fw.fa.drift(cid, 1)
            if fr is not None:
                lines.append(f'nwdaf_fa_feedback_age_seconds{{consumer="{cid}"}} {fr:.3f}')
            if dr:
                lines.append(f'nwdaf_fa_drift_psi{{consumer="{cid}"}} {dr[-1]:.4f}')
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


class _Auth(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail


def serve_app():
    """uvicorn factory entry: NWDAF_RUNTIME selects the runtime dir, NWDAF_POLICY the controller policy."""
    rd = os.environ.get("NWDAF_RUNTIME")
    fw = Framework(runtime_dir=Path(rd) if rd else None, policy=os.environ.get("NWDAF_POLICY", "proposed"),
                   sync=os.environ.get("NWDAF_SYNC", "1") == "1")
    app = create_app(fw)
    if os.environ.get("NWDAF_NRF_URI"):          # V3: register with the 5G core NRF (Nnrf_NFManagement)
        from nwdaf.nrf import Registration
        reg = Registration(os.environ["NWDAF_NRF_URI"], os.environ["NWDAF_SBI_IP"], int(os.environ.get("NWDAF_SBI_PORT", "8443")))
        app.state.nrf = reg.start()
    return app
