"""DEE container agent: one Distributed Execution Engine bound to one consumer identity.

MEP/MTCP traffic goes to the management service at NWDAF_BASE_URL over HTTP/2 + TLS (mTLS client certificate,
OAuth2-style bearer token). The agent additionally exposes a small *testbed control* API (plain HTTP, not part of
MEP) through which the experiment runner advances operational time and collects independent SLA observations.

Environment: NWDAF_BASE_URL, CONSUMER_ID, SERVICE, TLS_CA, TLS_CERT, TLS_KEY, CLIENT_SECRET_FILE, AGENT_PORT.
"""
from __future__ import annotations

import os
import ssl
import time

import httpx
import numpy as np
from fastapi import FastAPI

from nwdaf.common import load_config
from nwdaf.nrf import manager_url

app = FastAPI(title="DEE agent (testbed control)")
S: dict = {"session": None}


class ResettableClient:
    """HTTP/2 + mTLS client to the management service with bounded operational timeouts. After a transport error
    the connection pool is rebuilt, so a dead connection (e.g. network partition) fails once and later calls fail
    fast (name resolution / connect timeout) instead of waiting on the stale connection."""

    def __init__(self):
        self.ctx = ssl.create_default_context(cafile=os.environ["TLS_CA"])
        self.ctx.load_cert_chain(os.environ["TLS_CERT"], os.environ["TLS_KEY"])
        self.resets = 0
        self._new()

    def _new(self):
        self.c = httpx.Client(base_url=manager_url(), http2=True, verify=self.ctx, trust_env=False,
                              timeout=httpx.Timeout(30.0, connect=3.0))

    def _call(self, fn, *a, **k):
        try:
            return getattr(self.c, fn)(*a, **k)
        except httpx.TransportError:
            self.c.close(); self._new(); self.resets += 1
            raise

    def get(self, *a, **k):
        return self._call("get", *a, **k)

    def post(self, *a, **k):
        return self._call("post", *a, **k)

    def close(self):
        self.c.close()


def mgmt_client() -> ResettableClient:
    return ResettableClient()


def token(client, cid) -> str:
    secret = open(os.environ["CLIENT_SECRET_FILE"]).read().strip()
    r = client.post("/oauth2/token", json={"client_id": cid, "client_secret": secret,
                                           "scope": "nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep"})
    r.raise_for_status()
    return r.json()["access_token"]


def release_session():
    """Drop the previous session (window data, ONNX sessions) before creating a new one and return freed heap
    to the OS. Without this, repeated runs in one DEE container grew its RSS by 5-15 MB per run (OOM after ~100
    runs at 768 MB, observed in E06)."""
    import ctypes
    import gc
    S["session"] = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


@app.post("/setup")
def setup(body: dict):
    """Create the consumer session, deliver history to DAaaS, issue MTCP-Request, start MEP (load model)."""
    from dee.session import ConsumerSession
    cid = body.get("consumer_id") or os.environ["CONSUMER_ID"]
    if S.get("client") is not None:
        S["client"].close()
    release_session()
    client = mgmt_client()
    cfg = load_config()
    cfg["dee"].update(body.get("dee_overrides") or {})          # V3: lease / batching settings per experiment
    s = ConsumerSession(client, token(client, cid), cfg, os.environ["SERVICE"], cid, body.get("scenario", "stationary"),
                        int(body.get("seed", 0)), int(body.get("n_windows", 168)), int(body.get("history", 168)),
                        int(body.get("window_size", 500)), body.get("intent_overrides"), body.get("faults"),
                        measure_every=int(body.get("measure_every", 4)))
    S.update(session=s, client=client)
    adm = s.admit(key=body.get("key", "initial"))
    r = client.get("/health")
    return adm | {"http_version": r.http_version, "consumer": cid, "hostname": os.uname().nodename}


@app.post("/step")
def step(body: dict):
    s = S["session"]
    return s.step(int(body["window"]))


@app.post("/run")
def run(body: dict):
    """Advance windows [start, stop) and return all rows (reduces control-channel round trips)."""
    s = S["session"]
    return [s.step(w) for w in range(int(body["start"]), int(body["stop"]))]


@app.get("/stats")
def stats():
    s = S["session"]
    st = dict(s.dee.stats) if s else {}
    fc = getattr(s.dee.client, "stats", None) if s else None
    import resource
    return {"dee": st, "faults": fc, "rss_max_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "active": s.dee.active.uri if s and s.dee.active else None,
            "standby": s.dee.standby.uri if s and s.dee.standby else None, "outbox": len(s.dee.outbox) if s else 0,
            "daaas_backlog": len(s.backlog) if s else 0, "daaas_dropped": s.backlog_dropped if s else 0,
            "client_resets": getattr(S.get("client"), "resets", None),
            "flush_log": list(s.dee.flush_log) if s else []}


@app.post("/bench")
def bench(body: dict):
    """In-DEE inference latency of the active model on n single windows (preprocessing included for UC1)."""
    s = S["session"]
    act = s.dee.active
    n = int(body.get("n", 1000))
    X, _ = s.get_window(0)
    lat = []
    for i in range(n + 50):
        x = np.ascontiguousarray(X[i % len(X): i % len(X) + 1], dtype=np.float32)
        t = time.perf_counter(); act.sess.run(None, {act.input: x})
        if i >= 50:
            lat.append((time.perf_counter() - t) * 1e3)
    return {"n": n, "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)), "model_uri": act.uri, "memory_mb": act.memory_mb,
            "raw_ms": [round(v, 4) for v in lat]}


@app.post("/bench_service")
def bench_service(body: dict):
    """Inference through an inference service (sidecar: localhost in the shared network namespace; remote: another
    container over the bridge). Same preprocessing and model as /bench."""
    s = S["session"]
    n = int(body.get("n", 1000))
    X, _ = s.get_window(0)
    lat = []
    with httpx.Client(base_url=body["url"], timeout=30, trust_env=False) as c:
        for i in range(n + 50):
            x = np.ascontiguousarray(X[i % len(X): i % len(X) + 1], dtype=np.float32)
            t = time.perf_counter()
            r = c.post("/infer", content=x.tobytes(), headers={"content-type": "application/octet-stream"})
            np.frombuffer(r.content, np.float32)
            if i >= 50:
                lat.append((time.perf_counter() - t) * 1e3)
            hv = r.http_version
    return {"n": n, "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)), "http_version": hv, "url": body["url"],
            "raw_ms": [round(v, 4) for v in lat]}


@app.post("/export_model")
def export_model():
    """Write the active ONNX artifact to the shared model volume (so co-located services use the identical artifact)."""
    s = S["session"]
    a = s.dee.active
    r = s.client.get(f"/mep/artifacts/{a.manifest['sha256']}", headers=s.h)
    path = f"/models/{a.manifest['sha256']}.onnx"
    open(path, "wb").write(r.content)
    tmp = "/models/active.onnx.tmp"
    open(tmp, "wb").write(r.content); os.replace(tmp, "/models/active.onnx")
    return {"path": path, "model_uri": a.uri, "sha256": a.manifest["sha256"]}


@app.post("/logical")
def logical(body: dict):
    """Admit n logical consumers multiplexed on this container (identities '<prefix>-i')."""
    from dee import loadgen
    r = loadgen.admit_logical(int(body["n"]), body.get("prefix", os.environ["CONSUMER_ID"] + "-lc"))
    S["logical"] = r
    return {"n": len(r["tokens"]), "model_uris": r["model_uris"], "job_states": r["job_states"]}


@app.post("/load")
def load(body: dict):
    """Open-loop MEP-Report load from the admitted logical consumers (first n)."""
    from dee import loadgen
    lg = S["logical"]
    toks = dict(list(lg["tokens"].items())[: int(body["n"])])
    return loadgen.load(toks, lg["model_uris"][0], float(body["hz"]), float(body["duration_s"]), int(body.get("batch", 1)),
                        int(body.get("w0", 0)), int(body.get("connections", 1)))


@app.post("/bench_reports")
def bench_reports(body: dict):
    """Closed-loop MEP-Report cost decomposition with this container's own consumer identity."""
    from dee import loadgen
    s = S["session"]
    tok = s.h["Authorization"].split()[1]
    return loadgen.bench_reports(s.cid, tok, s.dee.active.uri, int(body.get("n", 200)), int(body.get("batch", 1)),
                                 int(body.get("extra", 0)), int(body.get("w0", 10 ** 6)))


@app.post("/bench_health")
def bench_health(body: dict):
    """Transport floor: GET /health RTT over the same HTTP/2 + mTLS connection type (no auth, no body)."""
    from dee import loadgen
    lat = []
    with loadgen.client() as c:
        for i in range(int(body.get("n", 300)) + 20):
            t = time.perf_counter(); r = c.get("/health"); d = (time.perf_counter() - t) * 1e3
            if i >= 20:
                lat.append(d)
    return {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "http_version": r.http_version,
            "raw_ms": [round(v, 4) for v in lat]}


@app.post("/telemetry")
def telemetry(body: dict):
    """Sample an NF interface (V3: the UPF's ogstun, from the UPF network namespace) and the NF metrics endpoint.

    Synchronous: returns the normalised series, per-sample counter rates and the metrics before/after.
    """
    from dee import telemetry as tm
    murl = body.get("metrics_url")
    m0 = tm.scrape_metrics(murl) if murl else None
    out = body.get("out")
    load = tm.collect(body.get("iface", "ogstun"), float(body.get("period_s", 1.0)), int(body["samples"]),
                      float(body["capacity_bps"]), out, float(body.get("clip", 1.5)))
    m1 = tm.scrape_metrics(murl) if murl else None
    return {"iface": body.get("iface", "ogstun"), "load": [round(float(v), 6) for v in load],
            "metrics_before": m0, "metrics_after": m1, "out": out}


@app.get("/manager")
def manager():
    from nwdaf import nrf
    return {"url": manager_url(), "via": nrf._resolved.get("via", "config")}


@app.get("/health")
def health():
    return {"ok": True, "consumer": os.environ.get("CONSUMER_ID")}
