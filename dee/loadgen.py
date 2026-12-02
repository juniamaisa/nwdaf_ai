"""Container-side MEP load generation (testbed tooling shipped in the DEE image).

Logical consumers are multiplexed over the DEE container's HTTP/2 + mTLS connection(s) to the management service.
Each logical consumer is a distinct authorised identity with its own admitted intent (MTCP-Request served by model
reuse), so FA attribution, deduplication and authorisation run exactly as for a real consumer. Logical consumers are
NOT network functions; they model report traffic only.
"""
from __future__ import annotations

import asyncio
import json
import os
import ssl
import time

import httpx
import numpy as np

from nwdaf.common import make_intent
from nwdaf.nrf import manager_url

TERMINAL = ("PUBLISHED", "REUSED", "REJECTED", "FAILED")


def _ctx():
    ctx = ssl.create_default_context(cafile=os.environ["TLS_CA"])
    ctx.load_cert_chain(os.environ["TLS_CERT"], os.environ["TLS_KEY"])
    return ctx


def client(**kw) -> httpx.Client:
    return httpx.Client(base_url=manager_url(), http2=True, verify=_ctx(), timeout=120, trust_env=False, **kw)


def token(c: httpx.Client, cid: str, scope="nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep") -> str:
    secret = open(os.environ["CLIENT_SECRET_FILE"]).read().strip()
    r = c.post("/oauth2/token", json={"client_id": cid, "client_secret": secret, "scope": scope})
    r.raise_for_status()
    return r.json()["access_token"]


def admit_logical(n: int, prefix: str) -> dict:
    """Admit n logical UC3 consumers (served by reuse of an existing validated model). Returns tokens and model URI."""
    toks, uris, states = {}, set(), {}
    with client() as c:
        for i in range(n):
            cid = f"{prefix}-{i}"
            tok = token(c, cid)
            h = {"Authorization": f"Bearer {tok}"}
            it = make_intent("load", cid).model_dump()
            r = c.post("/mtcp/requests", json=it, headers=h | {"Idempotency-Key": f"lg-{cid}"})
            rid, st = r.json()["request_id"], r.json()["state"]
            t0 = time.time()
            while st not in TERMINAL and time.time() - t0 < 300:
                time.sleep(0.05); st = c.get(f"/mtcp/requests/{rid}", headers=h).json()["state"]
            m = c.post("/mep/requests", json={"consumer_id": cid, "service": "load_prediction"}, headers=h)
            if m.status_code == 200:
                uris.add(m.json()["manifest"]["model_uri"])
            toks[cid] = tok; states[st] = states.get(st, 0) + 1
    return {"tokens": toks, "model_uris": sorted(uris), "job_states": states}


def _reports(cid, uri, w0, batch, extra=0):
    """Runtime reports with the model's 10-bin histogram; 'extra' raw latency samples enlarge the payload (stored
    by FA, not interpreted), which isolates the payload-size effect from report semantics."""
    m = {"samples": 60, "p95_latency_ms": 0.05, "memory_mb": 1.0, "histogram": [1] * 10}
    if extra:
        m["latency_samples_ms"] = [0.0513] * extra
    return [{"consumer_id": cid, "service": "load_prediction", "model_uri": uri, "window_id": w0 + i, "kind": "runtime",
             "role": "active", "metrics": m} for i in range(batch)]


def server_timing(h: str) -> dict:
    out = {}
    for part in (h or "").split(","):
        if ";dur=" in part:
            k, v = part.strip().split(";dur=")
            out[k] = float(v)
    return out


def bench_reports(cid: str, tok: str, uri: str, n: int, batch: int, extra: int, w0: int) -> list[dict]:
    """Sequential MEP-Report requests (closed loop, one outstanding request): per-request client RTT, request
    size and the server-side Server-Timing decomposition."""
    rows = []
    with client() as c:
        h = {"Authorization": f"Bearer {tok}"}
        for k in range(n + 20):
            body = {"reports": _reports(cid, uri, w0 + k * batch, batch, extra)}
            t = time.perf_counter(); data = json.dumps(body).encode(); enc = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            r = c.post("/mep/reports", content=data, headers=h | {"content-type": "application/json"})
            rtt = (time.perf_counter() - t) * 1e3
            if k >= 20:
                if r.status_code != 200:
                    raise RuntimeError(f"MEP-Report rejected: {r.status_code} {r.text[:300]}")
                rows.append({"batch": batch, "extra_values": extra, "bytes": len(data), "client_encode_ms": enc, "rtt_ms": rtt,
                             "http_version": r.http_version, "accepted": r.json()["accepted"],
                             **{"st_" + a: b for a, b in server_timing(r.headers.get("server-timing")).items()}})
    return rows


async def _consumer(c, tok, cid, uri, hz, duration, lat, ok, err, batch, w0):
    period, t_next = 1.0 / hz, time.perf_counter()
    end, w = t_next + duration, 0
    while time.perf_counter() < end:
        t = time.perf_counter()
        try:
            r = await c.post("/mep/reports", json={"reports": _reports(cid, uri, w0 + w * batch, batch)},
                             headers={"Authorization": f"Bearer {tok}"})
            (ok if r.status_code == 200 else err).append(1)
            lat.append((time.perf_counter() - t) * 1e3)
        except Exception:  # noqa: BLE001
            err.append(1)
        w += 1; t_next += period
        await asyncio.sleep(max(0.0, t_next - time.perf_counter()))


async def _load(tokens, uri, hz, duration, batch, w0, connections):
    lat, ok, err = [], [], []
    clients = [httpx.AsyncClient(base_url=manager_url(), http2=True, verify=_ctx(), timeout=30,
                                 trust_env=False) for _ in range(connections)]
    t0 = time.perf_counter()
    try:
        await asyncio.gather(*[_consumer(clients[i % connections], tok, cid, uri, hz, duration, lat, ok, err, batch, w0)
                               for i, (cid, tok) in enumerate(tokens.items())])
    finally:
        for c in clients:
            await c.aclose()
    wall = time.perf_counter() - t0
    p = (lambda q: float(np.percentile(lat, q)) if lat else None)
    return {"ok": len(ok), "errors": len(err), "wall_s": wall, "achieved_rps": len(ok) / wall,
            "lat_p50_ms": p(50), "lat_p95_ms": p(95), "lat_p99_ms": p(99)}


def load(tokens, uri, hz, duration, batch=1, w0=0, connections=1):
    return asyncio.run(_load(tokens, uri, hz, duration, batch, w0, connections))
