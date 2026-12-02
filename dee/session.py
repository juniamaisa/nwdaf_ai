"""One consumer's operational session: data source, MTCP admission, DEE start, per-window MEP loop and
independent SLA accounting. Used by the in-process testbed (L1) and by the DEE container agent (L2), so both
execution modes run identical consumer logic and differ only in transport and placement."""
from __future__ import annotations

import time

import numpy as np

import use_cases
from dee.runtime import DEE, FaultyClient
from nwdaf.common import make_intent, pack
from use_cases import check_constraints
from use_cases import cognitive_integrity as ci
from use_cases import load_prediction as lp

TERMINAL = ("PUBLISHED", "REUSED", "REJECTED", "FAILED")


class ConsumerSession:
    def __init__(self, client, token: str, cfg: dict, service: str, cid: str, scenario: str, seed: int,
                 n_windows: int = 168, history: int = 168, window_size: int = 500, intent_overrides=None,
                 faults=None, measure_every: int = 4):
        self.client, self.h, self.cfg = client, {"Authorization": f"Bearer {token}"}, cfg
        self.service, self.cid, self.scenario, self.seed = service, cid, scenario, seed
        self.n, self.history, self.measure_every = n_windows, history, measure_every
        self.uc = use_cases.get(service)
        self.rng = np.random.default_rng(seed)
        if service == "load_prediction":
            self.wins = lp.windows(scenario, n_windows, history, seed)
            ov = dict(intent_overrides or {})
            ov["training"] = {"window_count": history} | ov.get("training", {})
            self.intent = make_intent("load", cid, **ov).model_dump()
            self.get_window = lambda w: self.wins[w]
        else:
            mix = ci.mixture(scenario, n_windows)
            self.intent = make_intent("cim", cid, **(intent_overrides or {"training": {"nfs": ["upf"]}})).model_dump()
            self.get_window = lambda w: ci.operational_window(mix(w), window_size, self.rng)
        c = FaultyClient(client, **faults, seed=seed) if faults else client
        self.dee = DEE(cid, service, c, token, cfg, seed=seed)
        self.prev = None
        self.prev_violation = False
        self.backlog, self.max_backlog, self.backlog_dropped = [], 64, 0
        self.request_id = None

    # ------------------------------------------------------------------ DAaaS data collection over the API
    def deliver(self, items, strict=True):
        """Ship labelled windows to DAaaS. strict (admission): raise on failure. Operation: failed deliveries are kept
        in a backlog and retried at the next window (DEE keeps serving while the manager is unreachable)."""
        if not strict:
            items, self.backlog = self.backlog + list(items), []
            try:
                self.deliver(items, strict=True)
            except Exception:  # noqa: BLE001  (httpx transport errors, 5xx)
                self.backlog = items[-self.max_backlog:]
                self.backlog_dropped += max(0, len(items) - self.max_backlog)
                return False
            return True
        st = self.uc.STORAGE_DTYPE
        for i in range(0, len(items), 40):
            body = {"consumer_id": self.cid, "service": self.service,
                    "windows": [{"window_id": int(w), "X": pack(X.astype(st)), "y": pack(np.asarray(y))}
                                for w, X, y in items[i:i + 40]]}
            r = self.client.post("/daaas/windows", json=body, headers=self.h)
            if r.status_code != 200:
                raise RuntimeError(f"DAaaS ingestion failed: {r.status_code} {r.text[:200]}")

    # ------------------------------------------------------------------ MTCP admission + MEP start
    def admit(self, key="initial", poll_s=0.05, timeout_s=900):
        t0 = time.perf_counter()
        if self.service == "load_prediction":
            self.deliver([(w, *self.wins[w]) for w in range(-self.history + 2, 0)])
        r = self.client.post("/mtcp/requests", json=self.intent, headers=self.h | {"Idempotency-Key": key}, timeout=900)
        if r.status_code != 202:
            raise RuntimeError(f"MTCP-Request rejected: {r.status_code} {r.text[:300]}")
        self.request_id = r.json()["request_id"]
        state = r.json()["state"]
        while state not in TERMINAL and time.perf_counter() - t0 < timeout_s:
            time.sleep(poll_s)
            state = self.client.get(f"/mtcp/requests/{self.request_id}", headers=self.h).json()["state"]
        t_model = time.perf_counter() - t0
        self.dee.start()
        return {"request_id": self.request_id, "job_state": state, "time_to_model_s": t_model,
                "time_to_deploy_s": time.perf_counter() - t0, "model_uri": self.dee.active.uri if self.dee.active else None}

    # ------------------------------------------------------------------ one operational window
    def step(self, w: int) -> dict:
        t = {}
        a = time.perf_counter(); self.dee.sync(); t["sync_ms"] = (time.perf_counter() - a) * 1e3
        X, y = self.get_window(w)
        a = time.perf_counter()
        out = self.dee.process_window(w, X, measure_latency=(w % self.measure_every == 0))
        t["infer_ms"] = (time.perf_counter() - a) * 1e3
        row = {"window": w, "scenario": self.scenario, "seed": self.seed, "service": self.service, "consumer": self.cid}
        if out is None:
            row |= {"served": False, "sla_violation": True}
        else:
            m = self.uc.evaluate(y, out["served"], out["active"].manifest["threshold"])
            ok = check_constraints(m, self.intent["constraints"], ("quality",))
            row |= {"served": True, "sla_violation": any(v is False or v is None for v in ok.values()),
                    "active_uri": out["active"].uri, "candidate_uri": out["candidate"].uri if out["candidate"] else None,
                    "mode": out["mode"], **{k: m[k] for k in ("recall", "pr_auc", "fpr", "mae") if k in m}}
            rt = check_constraints(out.get("runtime", {}), self.intent["constraints"], ("runtime",))
            row["p95_latency_ms"] = out.get("runtime", {}).get("p95_latency_ms")
            row["memory_mb"] = out.get("runtime", {}).get("memory_mb")
            row["runtime_violation"] = any(v is False for v in rt.values())   # only when measured (every measure_every)
        a = time.perf_counter()
        if self.prev is not None:                    # labels of the previous window become available now
            row["daaas_ok"] = self.deliver([(w - 1, *self.prev)], strict=False)
            self.dee.ground_truth(w - 1, self.prev[1])
            if self.prev_violation:                 # the labelled window violated the intent: urgent feedback
                self.dee.mark_urgent()
        t["gt_ms"] = (time.perf_counter() - a) * 1e3
        a = time.perf_counter(); row["flush_ok"] = self.dee.maybe_flush(w); t["flush_ms"] = (time.perf_counter() - a) * 1e3
        self.prev = (X, y)
        self.prev_violation = bool(row.get("sla_violation")) and row.get("served", False)
        return row | t
