"""Distributed Execution Engine (DEE): MEP client and local inference runtime.

Verifies artifact integrity (SHA-256), MRV signature and manifest validity before loading; checks input
schema and runtime compatibility; performs local ONNX Runtime inference; runs shadow/canary candidates;
replaces models atomically and keeps the previous version as in-memory standby for rollback; separates
inference from asynchronous, batched, bounded-buffer feedback; continues authorized local execution while
the management services are unreachable.
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections import deque

import numpy as np
import onnx
import onnxruntime as ort
import psutil

import use_cases
from nwdaf.common import sha256_bytes, verify_signature

MAX_RUNTIME_OPSET = 21


class LoadError(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class Loaded:
    def __init__(self, manifest: dict, onnx_bytes: bytes, load_ms: float):
        self.manifest, self.uri, self.load_ms = manifest, manifest["model_uri"], load_ms
        rss0 = psutil.Process().memory_info().rss
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
        self.uc = use_cases.get(manifest["service"])
        self.input = self.sess.get_inputs()[0].name
        self.sess.run(None, {self.input: np.zeros((1, *self.uc.INPUT_SHAPE), np.float32)})
        # model memory footprint: artifact bytes + resident increase of session creation/first run (approximate)
        self.memory_mb = len(onnx_bytes) / 2 ** 20 + max(psutil.Process().memory_info().rss - rss0, 0) / 2 ** 20

    def scores(self, X: np.ndarray) -> np.ndarray:
        out = [self.sess.run(None, {self.input: X[i:i + 4096]})[0] for i in range(0, len(X), 4096)]
        return self.uc.postprocess(np.concatenate(out)) if out else np.zeros(0)


class FaultyClient:
    """Wraps an HTTP client and injects message loss, duplication, delay and reordering on MEP-Report posts."""

    def __init__(self, client, loss=0.0, dup=0.0, delay_s=0.0, reorder=0.0, seed=0):
        self.c, self.loss, self.dup, self.delay, self.reorder = client, loss, dup, delay_s, reorder
        self.rng = random.Random(seed); self.held = None
        self.partitioned = False          # V3 E19: total DEE <-> management partition (every request fails)
        self.stats = {"sent": 0, "lost": 0, "duplicated": 0, "reordered": 0, "partitioned": 0}

    def get(self, *a, **k):
        if self.partitioned:
            self.stats["partitioned"] += 1
            raise ConnectionError("injected partition")
        return self.c.get(*a, **k)

    def post(self, path, **k):
        if self.partitioned:
            self.stats["partitioned"] += 1
            raise ConnectionError("injected partition")
        if not path.startswith("/mep/reports"):
            return self.c.post(path, **k)
        if self.delay:
            time.sleep(self.delay)
        if self.reorder and self.held is None and self.rng.random() < self.reorder:
            self.held = (path, k); self.stats["reordered"] += 1
            return _Fake(202, {"accepted": 0, "held": True})
        if self.rng.random() < self.loss:
            self.stats["lost"] += 1
            raise ConnectionError("injected message loss")
        r = self.c.post(path, **k); self.stats["sent"] += 1
        if self.rng.random() < self.dup:
            self.c.post(path, **k); self.stats["duplicated"] += 1
        if self.held:
            hp, hk = self.held; self.held = None
            self.c.post(hp, **hk)
        return r


class _Fake:
    def __init__(self, status, body):
        self.status_code, self._b = status, body

    def json(self):
        return self._b


class DEE:
    def __init__(self, consumer_id: str, service: str, client, token: str, cfg: dict, seed: int = 0,
                 lat_samples: int = 32, pinned_public_key: str | None = None):
        self.cid, self.svc, self.client = consumer_id, service, client
        self.h = {"Authorization": f"Bearer {token}"}
        self.cfg = cfg["dee"]
        self.rng = np.random.default_rng(seed)
        self.lat_samples = lat_samples
        self.active: Loaded | None = None
        self.standby: Loaded | None = None
        self.candidate: Loaded | None = None
        self.mode, self.fraction = None, 0.0
        self.after = 0
        self.pending: dict[int, dict] = {}
        self.outbox: deque = deque(maxlen=self.cfg["buffer_max_reports"])
        self.stats = {"reports_sent": 0, "reports_dropped": 0, "delivery_failures": 0, "load_failures": 0,
                      "events": 0, "swaps": 0, "posts": 0, "urgent_flushes": 0, "lease_denials": 0,
                      "report_payload_bytes": 0}
        # V3 revocation-consistency policy: the DEE serves a model only while its authorization lease is fresh, i.e.
        # at most `lease_syncs` consecutive failed MEP syncs (None = fail-open, unbounded; 0 = fail-closed).
        self.lease_syncs = self.cfg.get("lease_syncs")
        self.failed_syncs = 0
        # V3 feedback batching: flush when >= report_batch windows are queued, when the oldest queued report is
        # older than max_report_age_windows (freshness bound), or immediately for an urgent report (a ground-truth
        # report that violates the intent) when urgent_flush is enabled.
        self.report_batch = int(self.cfg.get("report_batch", 1))
        self.max_age = self.cfg.get("max_report_age_windows")
        self.urgent_flush = bool(self.cfg.get("urgent_flush", False))
        self.urgent_pending = False
        self.queued_windows: set = set()
        self.flush_log: list = []                 # windows at which queued feedback actually reached the manager
        self.public_key = pinned_public_key
        self.lock = threading.Lock()
        self.proc = psutil.Process()

    # ------------------------------------------------------------------ MEP-Subscribe / MEP-Request / MEP-Load
    def start(self):
        r = self.client.post("/mep/subscriptions", json={"consumer_id": self.cid, "service": self.svc}, headers=self.h)
        if r.status_code != 201:
            raise RuntimeError(f"subscription failed: {r.status_code} {r.json()}")
        # event cursor taken BEFORE the MEP-Request: events caused by this start (e.g. fallback activation after a
        # load failure reported during _install) are applied by the next sync; a replayed activation of the
        # already-installed model is ignored by sync().
        cursor = max([e["seq"] for e in self._events()] + [0])
        r = self.client.post("/mep/requests", json={"consumer_id": self.cid, "service": self.svc}, headers=self.h)
        if r.status_code != 200:
            raise RuntimeError(f"MEP-Request failed: {r.status_code} {r.json()}")
        self._install(r.json(), "active")
        self.after = cursor

    def _events(self):
        r = self.client.get(f"/mep/subscriptions/{self.cid}/events", params={"after": self.after}, headers=self.h)
        return r.json()["events"] if r.status_code == 200 else []

    def fetch_and_verify(self, signed: dict) -> Loaded:
        t0 = time.perf_counter()
        m, sig = signed["manifest"], signed["signature"]
        key = self.public_key or signed["public_key"]
        self.public_key = key                         # trust on first use, then pinned
        if not verify_signature(key, m, sig):
            raise LoadError("signature", m["model_uri"])
        if m.get("valid_until", 0) < time.time():
            raise LoadError("expired", m["model_uri"])
        if m["service"] != self.svc:
            raise LoadError("schema", f"service {m['service']}")
        r = self.client.get(f"/mep/artifacts/{m['sha256']}", headers=self.h)
        if r.status_code != 200:
            raise LoadError("unavailable", f"HTTP {r.status_code}")
        b = r.content
        if sha256_bytes(b) != m["sha256"]:
            raise LoadError("integrity", m["model_uri"])
        g = onnx.load_from_string(b)
        shape = [d.dim_value for d in g.graph.input[0].type.tensor_type.shape.dim][1:]
        if shape != list(use_cases.get(self.svc).INPUT_SHAPE) or m["input"]["shape"][1:] != shape:
            raise LoadError("schema", f"input shape {shape}")
        if m["opset"] > MAX_RUNTIME_OPSET:
            raise LoadError("runtime_incompatible", f"opset {m['opset']}")
        try:
            return Loaded(m, b, (time.perf_counter() - t0) * 1e3)
        except Exception as e:     # noqa: BLE001
            raise LoadError("runtime_incompatible", repr(e)[:200])

    def _install(self, signed: dict, role: str):
        try:
            mdl = self.fetch_and_verify(signed)
        except LoadError as e:
            self.stats["load_failures"] += 1
            self._queue({"kind": "load_failure", "model_uri": signed["manifest"]["model_uri"], "reason": e.reason,
                         "window_id": -1, "role": role})
            self.flush()
            return False
        with self.lock:                              # atomic replacement
            if role == "active":
                if self.active and self.active.uri != mdl.uri:
                    self.standby = self.active if self.cfg["keep_standby_in_memory"] else None
                self.active = mdl; self.stats["swaps"] += 1
                if self.candidate and self.candidate.uri == mdl.uri:
                    self.candidate, self.mode = None, None
            else:
                self.candidate = mdl
        self._queue({"kind": "load_ack", "model_uri": mdl.uri, "window_id": -1, "role": role,
                     "metrics": {"load_ms": mdl.load_ms}})
        return True

    def sync(self):
        """Poll MEP subscription events and apply them in order. Returns False if the manager is unreachable."""
        try:
            evs = self._events()
        except Exception:      # noqa: BLE001
            self.failed_syncs += 1
            return False
        self.failed_syncs = 0
        for e in evs:
            self.after = max(self.after, e["seq"]); self.stats["events"] += 1
            if e["kind"] == "activate":
                if self.active and self.active.uri == e["manifest"]["model_uri"]:
                    continue
                if self.standby and self.standby.uri == e["manifest"]["model_uri"]:
                    with self.lock:                  # in-memory rollback: no transfer needed
                        self.active, self.standby = self.standby, self.active
                        self.stats["swaps"] += 1
                    self._queue({"kind": "load_ack", "model_uri": self.active.uri, "window_id": -1, "role": "active",
                                 "metrics": {"load_ms": 0.0}})
                    continue
                self._install(e, "active")
            elif e["kind"] == "deploy":
                self.mode, self.fraction = e["mode"], e.get("fraction", 0.5)
                if not self._install(e, "candidate"):
                    self.mode = None
            elif e["kind"] == "revoke":
                with self.lock:
                    if self.candidate and self.candidate.uri == e["model_uri"]:
                        self.candidate, self.mode = None, None
                    if self.standby and self.standby.uri == e["model_uri"]:
                        self.standby = None
                    if self.active and self.active.uri == e["model_uri"]:
                        self.active = None           # a following 'activate' event installs the replacement
        return True

    # ------------------------------------------------------------------ MEP-Infer
    def infer(self, X: np.ndarray):
        """Local inference for one operational window. Returns served outputs and per-role bookkeeping."""
        with self.lock:
            act, cand, mode = self.active, self.candidate, self.mode
        if act is None:
            return None
        if self.lease_syncs is not None and self.failed_syncs > self.lease_syncs:
            self.stats["lease_denials"] += 1          # authorization lease expired: fail closed
            return None
        s_act = act.scores(X)
        served, s_cand, mask = s_act.copy(), None, None
        if cand is not None and mode in ("shadow", "canary"):
            if mode == "shadow":
                s_cand = cand.scores(X)
            else:
                mask = self.rng.random(len(X)) < self.fraction
                s_cand = np.full(len(X), np.nan)
                if mask.any():
                    s_cand[mask] = cand.scores(X[mask])
                served[mask] = s_cand[mask]
        return {"active": act, "candidate": cand if s_cand is not None else None, "mode": mode,
                "s_active": s_act, "s_candidate": s_cand, "mask": mask, "served": served}

    def latency_profile(self, X: np.ndarray) -> dict:
        idx = self.rng.choice(len(X), min(self.lat_samples, len(X)), replace=False)
        lat = []
        for i in idx:
            t = time.perf_counter(); self.active.sess.run(None, {self.active.input: X[i:i + 1]}); lat.append((time.perf_counter() - t) * 1e3)
        return {"p50_latency_ms": float(np.percentile(lat, 50)), "p95_latency_ms": float(np.percentile(lat, 95)),
                "p99_latency_ms": float(np.percentile(lat, 99))}

    def process_window(self, window_id: int, X: np.ndarray, measure_latency: bool = True):
        """MEP-Infer over a window + runtime MEP-Report (statistical proxies only; labels arrive later)."""
        out = self.infer(X)
        if out is None:
            return None
        act = out["active"]
        rng_ = act.manifest["histogram_range"]
        hist = np.histogram(np.clip(out["s_active"], *rng_), bins=10, range=rng_)[0].tolist()
        m = {"samples": int(len(X)), "histogram": hist, "memory_mb": act.memory_mb,
             "process_rss_mb": self.proc.memory_info().rss / 2 ** 20,
             "mean_score": float(np.mean(out["s_active"])), "max_score": float(np.max(out["s_active"]))}
        if measure_latency:
            m |= self.latency_profile(X)
        self._queue({"kind": "runtime", "model_uri": act.uri, "window_id": window_id, "role": "active", "metrics": m})
        out["runtime"] = {k: v for k, v in m.items() if k in ("p95_latency_ms", "memory_mb")}
        self.pending[window_id] = out
        while len(self.pending) > 8:
            self.pending.pop(min(self.pending))
        return out

    def ground_truth(self, window_id: int, y: np.ndarray):
        """Delayed ground-truth integration: task metrics for the model(s) that served the window."""
        out = self.pending.pop(window_id, None)
        if out is None:
            return
        act, cand = out["active"], out["candidate"]
        uc = act.uc
        thr = act.manifest["threshold"]
        if out["mode"] == "canary" and out["mask"] is not None:
            keep = ~out["mask"]
            m_act = uc.evaluate(y[keep], out["s_active"][keep], thr) if keep.any() else {}
        else:
            m_act = uc.evaluate(y, out["s_active"], thr)
        self._queue({"kind": "ground_truth", "model_uri": act.uri, "window_id": window_id, "role": "active",
                     "metrics": _clean(m_act), "ground_truth_available": True})
        if cand is not None:
            sel = out["mask"] if out["mode"] == "canary" else np.ones(len(y), bool)
            if sel.any():
                m_c = uc.evaluate(y[sel], out["s_candidate"][sel], cand.manifest["threshold"])
                self._queue({"kind": "ground_truth", "model_uri": cand.uri, "window_id": window_id,
                             "role": out["mode"], "metrics": _clean(m_c), "ground_truth_available": True})

    # ------------------------------------------------------------------ MEP-Report (async, batched, bounded)
    def _queue(self, r: dict):
        r = {"consumer_id": self.cid, "service": self.svc,
             "model_version": int(r["model_uri"].rsplit("/v", 1)[1]) if "/v" in r.get("model_uri", "") else None,
             "ts": time.time(), **r}
        if len(self.outbox) == self.outbox.maxlen:
            self.stats["reports_dropped"] += 1
        self.outbox.append(r)

    def mark_urgent(self):
        self.urgent_pending = True

    def maybe_flush(self, window_id: int) -> bool:
        """Batched, freshness-bounded feedback (V3 E18). With report_batch=1 this is identical to flush()."""
        self.queued_windows.add(window_id)
        due = len(self.queued_windows) >= self.report_batch
        if self.max_age is not None and self.queued_windows and window_id - min(self.queued_windows) >= self.max_age:
            due = True
        if self.urgent_flush and self.urgent_pending:
            due = True; self.stats["urgent_flushes"] += 1
        if not due:
            return True
        ok = self.flush()
        if ok:
            self.queued_windows.clear(); self.urgent_pending = False
            self.flush_log.append(window_id)
        return ok

    def flush(self) -> bool:
        if not self.outbox:
            return True
        batch = list(self.outbox)
        for _ in range(self.cfg["delivery_retries"]):
            try:
                self.stats["posts"] += 1
                self.stats["report_payload_bytes"] += len(json.dumps({"reports": batch}))
                r = self.client.post("/mep/reports", json={"reports": batch}, headers=self.h)
                if r.status_code == 200 or getattr(r, "status_code", 0) == 202:
                    for _ in batch:
                        self.outbox.popleft()
                    self.stats["reports_sent"] += len(batch)
                    return True
            except Exception:      # noqa: BLE001
                self.stats["delivery_failures"] += 1
        return False


def _clean(m: dict) -> dict:
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in m.items()}
