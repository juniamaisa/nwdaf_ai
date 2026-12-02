"""Feedback Aggregator (FA): MEP-Report reception, validation, deduplication, version attribution,
delayed ground-truth integration, SLA evaluation, drift monitoring and feedback freshness."""
from __future__ import annotations

import threading
import time

import numpy as np

import use_cases
from nwdaf.store import Store

REPORT_KINDS = {"runtime", "ground_truth", "load_ack", "load_failure"}


def psi(ref: list, cur: list, eps: float = 1e-4) -> float:
    """Population stability index between two histograms on the same bins (statistical drift proxy)."""
    r = np.asarray(ref, float) + eps; c = np.asarray(cur, float) + eps
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


class FA:
    def __init__(self, store: Store):
        self.store = store
        self.last_seen: dict[str, float] = {}
        self.status: dict[str, dict] = {}          # consumer -> latest aggregated status
        self.counters = {"received": 0, "duplicates": 0, "invalid": 0}
        self.tl = threading.local()               # per-thread cost decomposition of the last receive() call

    def cost(self) -> dict:
        return getattr(self.tl, "t", {})

    def receive(self, report: dict) -> dict:
        """Validate and aggregate one report. Returns {'accepted': bool, 'duplicate': bool}."""
        self.counters["received"] += 1
        t0 = time.perf_counter()
        self.tl.t = {}
        kind = report.get("kind")
        if kind not in REPORT_KINDS or not report.get("consumer_id") or "window_id" not in report:
            self.counters["invalid"] += 1
            return {"accepted": False, "duplicate": False, "error": "invalid report"}
        uri = report.get("model_uri", "")
        art = self.store.artifact(uri) if kind in ("runtime", "ground_truth") else None
        if kind in ("runtime", "ground_truth") and not art:
            self.counters["invalid"] += 1
            return {"accepted": False, "duplicate": False, "error": f"unknown model {uri}"}
        h = report.get("metrics", {}).get("histogram")
        if h is not None and (not isinstance(h, list) or len(h) != len(art["manifest"]["reference_histogram"])):
            self.counters["invalid"] += 1        # must use the model's reference bins (PSI drift statistic)
            return {"accepted": False, "duplicate": False, "error": "histogram does not match reference bins"}
        t1 = time.perf_counter()
        new = self.store.feedback_put(report["consumer_id"], uri, int(report["window_id"]),
                                      kind + ("/" + report.get("role", "active") if kind != "load_ack" else ""), report)
        t2 = time.perf_counter()
        self.tl.t = {"validate": t1 - t0, "db": t2 - t1, "t_agg0": t2}
        if not new:
            self.counters["duplicates"] += 1
            return {"accepted": True, "duplicate": True}
        cid = report["consumer_id"]
        self.last_seen[cid] = time.time()
        st = self.status.setdefault(cid, {"runtime": {}, "quality": {}, "candidate": {}, "drift": []})
        role = report.get("role", "active")
        m = report.get("metrics", {})
        if kind == "runtime":
            if role == "active":
                st["runtime"] = {"window_id": report["window_id"], "model_uri": uri, **m, "received_at": time.time()}
                if "histogram" in m:
                    st["drift"].append(psi(art["manifest"]["reference_histogram"], m["histogram"]))
                    st["drift"] = st["drift"][-20:]
            else:
                st["candidate"].setdefault(uri, {}).setdefault("runtime", []).append({**m, "window_id": report["window_id"]})
        elif kind == "ground_truth":
            if role == "active":
                st["quality"] = {"window_id": report["window_id"], "model_uri": uri, **m}
                st.setdefault("quality_hist", []).append({"window_id": report["window_id"], "model_uri": uri, **m})
                st["quality_hist"] = st["quality_hist"][-50:]
            else:
                st["candidate"].setdefault(uri, {}).setdefault("quality", []).append({**m, "window_id": report["window_id"]})
        if self.tl.t:
            self.tl.t["aggregate"] = time.perf_counter() - self.tl.t.pop("t_agg0")
        return {"accepted": True, "duplicate": False}

    def sla(self, consumer_id: str, constraints: dict) -> dict:
        """Per-constraint compliance of the active model. None = not observable yet (never 'satisfied')."""
        st = self.status.get(consumer_id, {})
        out = use_cases.check_constraints(st.get("quality", {}), constraints, kinds=("quality",))
        out.update(use_cases.check_constraints(st.get("runtime", {}), constraints, kinds=("runtime",)))
        return out

    def candidate_sla(self, consumer_id: str, model_uri: str, constraints: dict) -> list[dict]:
        c = self.status.get(consumer_id, {}).get("candidate", {}).get(model_uri, {})
        return [use_cases.check_constraints(q, constraints, kinds=("quality",)) for q in c.get("quality", [])]

    def candidate_quality(self, consumer_id: str, model_uri: str) -> list[dict]:
        return self.status.get(consumer_id, {}).get("candidate", {}).get(model_uri, {}).get("quality", [])

    def active_quality(self, consumer_id: str, window_ids) -> list[dict]:
        h = self.status.get(consumer_id, {}).get("quality_hist", [])
        return [q for q in h if q["window_id"] in set(window_ids)]

    def drift(self, consumer_id: str, last: int) -> list[float]:
        return self.status.get(consumer_id, {}).get("drift", [])[-last:]

    def reset_consumer_model(self, consumer_id: str):
        """Forget active-model observations after a model change (attribution to the new version starts clean)."""
        st = self.status.get(consumer_id)
        if st:
            st.update(runtime={}, quality={}, drift=[])

    def freshness_s(self, consumer_id: str) -> float | None:
        t = self.last_seen.get(consumer_id)
        return None if t is None else time.time() - t
