"""Model Registry and Validator (MRV): immutable versioned artifacts, validation gates, signed manifests,
publication, quarantine and retirement (governance beyond plain artifact storage)."""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch

import use_cases
from nwdaf.common import FRAMEWORK_VERSION, Signer, now_utc, sha256_bytes, sha256_file, verify_signature
from nwdaf.store import Store
from training.trainer import OPSET

SUPPORTED_ARCH = {"x86_64", "arm64"}


def runtime_profile(onnx_bytes: bytes, input_shape, n: int = 200, warmup: int = 20) -> dict:
    """Single-sample inference latency (p50/p95/p99, ms) and resident-memory increase of a fresh ORT session."""
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
    x = {sess.get_inputs()[0].name: np.random.default_rng(0).random((1, *input_shape), dtype=np.float32)}
    for _ in range(warmup):
        sess.run(None, x)
    lat = []
    for _ in range(n):
        t = time.perf_counter(); sess.run(None, x); lat.append((time.perf_counter() - t) * 1e3)
    mem = len(onnx_bytes) / 2 ** 20 + max(proc.memory_info().rss - rss0, 0) / 2 ** 20   # artifact + session (approx.)
    return {"p50_latency_ms": float(np.percentile(lat, 50)), "p95_latency_ms": float(np.percentile(lat, 95)),
            "p99_latency_ms": float(np.percentile(lat, 99)), "memory_mb": float(mem)}


def sbom() -> dict:
    """Minimal software bill of materials for the producing toolchain (SBOM-lite, not CycloneDX-complete)."""
    return {"format": "sbom-lite/1", "python": sys.version.split()[0], "platform": platform.platform(),
            "components": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                           "numpy": np.__version__, "nwdaf-aiaas": FRAMEWORK_VERSION}}


class MRV:
    def __init__(self, store: Store, runtime_dir: Path, manifest_validity_s: int = 86400):
        self.store = store
        self.dir = runtime_dir / "artifacts"; self.dir.mkdir(parents=True, exist_ok=True)
        self.signer = Signer(runtime_dir / "keys")
        self.validity = manifest_validity_s

    # ------------------------------------------------------------------ artifact storage (content addressed)
    def path(self, sha: str) -> Path:
        return self.dir / f"{sha}.onnx"

    def read(self, sha: str) -> bytes:
        return self.path(sha).read_bytes()

    def _put(self, b: bytes) -> str:
        sha = sha256_bytes(b)
        p = self.path(sha)
        if not p.exists():
            tmp = p.with_suffix(".tmp"); tmp.write_bytes(b); tmp.replace(p)
        return sha

    # ------------------------------------------------------------------ MTCP-Validate
    def validate(self, request_id: str, intent: dict, cand: dict, dataset: dict, gates_enabled: bool = True,
                 incumbent: dict | None = None, policy_version: str = "idlm-v1") -> dict:
        """Run the MRV gates. incumbent={'model_uri','X','y','min_gain'} enables the policy-controlled
        'improvement' quality gate: when the incumbent violates the intent, a candidate that does not reach the
        absolute thresholds still passes if it improves the primary metric on the same validation data by at
        least min_gain (relative). All other gates stay absolute."""
        uc = use_cases.get(intent["service"])
        sha = self._put(cand["onnx"])
        model_id = f"{intent['service']}.{intent['consumer_id']}"
        version = self.store.next_version(model_id)
        uri = f"nwdaf://mrv/{model_id}/v{version}"
        prof = intent["execution_profile"]
        rt = runtime_profile(cand["onnx"], uc.INPUT_SHAPE)
        m = onnx.load_from_string(cand["onnx"])
        in_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim][1:]
        opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        cons = intent["constraints"]
        q = use_cases.check_constraints(cand["val_metrics"], cons, kinds=("quality",))
        r = use_cases.check_constraints(rt, cons, kinds=("runtime",))
        q_res, q_basis = _res(q), "absolute"
        if q_res == "fail" and incumbent:
            metric, sign = {"binary_classification": ("recall", 1), "regression": ("mae", -1)}[intent["task"]]
            inc = self.evaluate(incumbent["model_uri"], incumbent["X"], incumbent["y"])[metric]
            cnd = cand["val_metrics"][metric]
            gain = sign * (cnd - inc) / max(abs(inc), 1e-9)
            q_basis = {"basis": "improvement", "metric": metric, "incumbent": inc, "candidate": cnd, "gain": gain}
            if gain >= incumbent.get("min_gain", 0.1):
                q_res = "pass"
        gates = [
            {"gate": "quality", "result": q_res, "basis": q_basis, "measured": {k: cand["val_metrics"].get(k) for k in
                                                                ("recall", "pr_auc", "precision", "fpr", "mae", "rmse", "nmae")
                                                                if k in cand["val_metrics"]}, "bound": {k: cons[k] for k in q}},
            {"gate": "latency", "result": _res({k: v for k, v in r.items() if "latency" in k}),
             "measured": {"p95_latency_ms": rt["p95_latency_ms"]}, "bound": {k: cons[k] for k in r if "latency" in k}},
            {"gate": "memory", "result": _res({k: v for k, v in r.items() if "memory" in k}),
             "measured": {"memory_mb": rt["memory_mb"]}, "bound": {k: cons[k] for k in r if "memory" in k}},
            {"gate": "compatibility", "result": "pass" if (in_shape == list(uc.INPUT_SHAPE) and opset <= OPSET and
                                                          cand["precision"] == prof["precision"] and
                                                          prof["architecture"] in SUPPORTED_ARCH) else "fail",
             "measured": {"input_shape": in_shape, "opset": opset, "precision": cand["precision"]},
             "bound": {"input_shape": list(uc.INPUT_SHAPE), "max_opset": OPSET, "precision": prof["precision"],
                       "architecture": prof["architecture"]}},
            {"gate": "integrity", "result": "pass" if sha256_file(self.path(sha)) == sha else "fail",
             "measured": {"sha256": sha}},
            {"gate": "provenance", "result": "pass" if dataset.get("sha256") and cand.get("seed") is not None else "fail",
             "measured": {"dataset_id": dataset.get("dataset_id")}},
            {"gate": "sbom", "result": "pass", "measured": sbom()},
        ]
        mandatory_failed = [g["gate"] for g in gates if g["result"] == "fail"] if gates_enabled else []
        manifest = {
            "model_uri": uri, "model_id": model_id, "version": version, "service": intent["service"],
            "task": intent["task"], "sha256": sha, "size": len(cand["onnx"]), "precision": cand["precision"],
            "family": cand["family"], "opset": opset, "input": {"name": "x", "shape": ["B", *uc.INPUT_SHAPE],
                                                               "dtype": "float32"},
            "output": {"name": "y", "transform": uc.OUTPUT_TRANSFORM}, "threshold": cand["threshold"],
            "validation": cand["val_metrics"], "runtime": rt, "reference_histogram": cand["reference_histogram"],
            "histogram_range": cand["histogram_range"], "execution_profile": prof,
            "provenance": {"dataset": dataset, "request_id": request_id, "intent_id": intent["intent_id"],
                           "training": {k: cand[k] for k in ("seed", "epochs", "family", "train_s", "train_samples")},
                           "software": sbom()["components"]},
            "created": now_utc(), "policy_version": policy_version,
            # absolute intent satisfaction vs relative improvement (transitional status, never reported as SLA-satisfying)
            "quality_status": "SATISFIES_INTENT" if q_basis == "absolute" and q_res == "pass" else
                              "DEGRADED_IMPROVEMENT" if q_res == "pass" else "NOT_SATISFIED",
        }
        row = {"model_uri": uri, "model_id": model_id, "version": version, "service": intent["service"],
               "sha256": sha, "size": len(cand["onnx"]), "state": "FAILED" if mandatory_failed else "VALIDATED",
               "manifest": manifest, "gates": gates, "request_id": request_id}
        inserted = self.store.artifact_insert(row)
        if not inserted:                      # duplicate MTCP-Validate for the same request: single effect
            prev = [a for a in self.store.artifacts() if a["request_id"] == request_id][0]
            return {"model_uri": prev["model_uri"], "passed": prev["state"] != "FAILED", "gates": prev["gates"],
                    "failed": [g["gate"] for g in prev["gates"] if g["result"] == "fail"], "duplicate": True}
        return {"model_uri": uri, "passed": not mandatory_failed, "gates": gates, "failed": mandatory_failed,
                "runtime": rt}

    # ------------------------------------------------------------------ MTCP-Publish
    def publish(self, model_uri: str) -> dict:
        a = self.store.artifact(model_uri)
        if a["state"] == "PUBLISHED":
            return a["manifest"] | {"signature": a["signature"]}      # idempotent
        manifest = a["manifest"] | {"valid_until": time.time() + self.validity}
        sig = self.signer.sign(manifest)
        if not verify_signature(self.signer.public_pem, manifest, sig):
            raise RuntimeError("signature self-check failed")
        self.store.artifact_set_signature(model_uri, manifest, sig)
        self.store.artifact_move(model_uri, "PUBLISHED")
        return manifest | {"signature": sig}

    def signed_manifest(self, model_uri: str) -> dict:
        a = self.store.artifact(model_uri)
        return {"manifest": a["manifest"], "signature": a["signature"], "public_key": self.signer.public_pem}

    def quarantine(self, model_uri: str, reason: str):
        a = self.store.artifact(model_uri)
        if a and a["state"] in ("VALIDATED", "PUBLISHED"):
            self.store.artifact_move(model_uri, "QUARANTINED")
        return a

    def retire(self, model_uri: str):
        self.store.artifact_move(model_uri, "RETIRED")

    def evaluate(self, model_uri: str, X, y) -> dict:
        """Offline evaluation of a registered artifact on labeled data (used for reuse and quality assessment)."""
        from training.trainer import onnx_scores
        a = self.store.artifact(model_uri)
        uc = use_cases.get(a["service"])
        s = onnx_scores(self.read(a["sha256"]), X, uc.postprocess)
        return uc.evaluate(y, s, a["manifest"]["threshold"])

    def storage_bytes(self) -> dict:
        files = list(self.dir.glob("*.onnx"))
        logical = sum(a["size"] for a in self.store.artifacts())
        return {"unique_artifacts": len(files), "physical_bytes": sum(f.stat().st_size for f in files),
                "logical_bytes": logical}


def _res(checks: dict) -> str:
    if not checks:
        return "inapplicable"
    if any(v is False for v in checks.values()):
        return "fail"
    if any(v is None for v in checks.values()):
        return "fail"            # an unavailable mandatory measurement never counts as a pass
    return "pass"
