"""Shared utilities: configuration, identifiers, hashing, signing, timing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
# Evidence root of the current execution. Reference (manuscript) evidence lives read-only in results/reference/;
# run_experiments.sh sets NWDAF_RESULTS to results/runs/<campaign> so that new runs never touch it.
RESULTS = Path(os.environ.get("NWDAF_RESULTS") or ROOT / "results" / "runs" / "manual").resolve()
# Compose project of the 5G testbed (container names <project>-<service>-1). run_framework.sh uses the default;
# run_experiments.sh uses a separate project so experiments never reuse operational state.
PROJECT = os.environ.get("NWDAF_PROJECT", "nwdaf5gc")
# Verified evidence of the final manuscript (read-only input; never written by new executions).
REFERENCE = ROOT / "results" / "reference"
FRAMEWORK_VERSION = "1.0.0"


# ----------------------------------------------------------------------------- configuration
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text())


class ExecutionProfile(BaseModel):
    placement: str = Field(pattern="^(local|remote)$")
    runtime: str = Field(pattern="^onnx$")
    precision: str = Field(pattern="^(fp32|int8)$")
    architecture: str


class Intent(BaseModel):
    """MTCP intent contract (task- and algorithm-independent)."""
    intent_id: str
    consumer_id: str
    service: str
    task: str = Field(pattern="^(binary_classification|regression|anomaly_detection)$")
    data_source: str
    execution_profile: ExecutionProfile
    constraints: dict[str, float]
    adaptation_policy: dict = {}
    training: dict = {}

    @field_validator("constraints")
    @classmethod
    def _known_constraints(cls, v):
        allowed = {"min_recall", "min_pr_auc", "min_precision", "max_fpr", "max_mae", "max_rmse",
                   "max_nmae", "max_p95_latency_ms", "max_memory_mb"}
        unknown = set(v) - allowed
        if unknown:
            raise ValueError(f"unknown constraints: {sorted(unknown)}")
        return v


def load_config(profile_overrides: dict | None = None) -> dict:
    cfg = deep_merge(load_yaml("framework.yaml"), profile_overrides or {})
    c = cfg["controller"]
    if c["rollout"] not in {"direct", "shadow", "canary"}:
        raise ValueError(f"controller.rollout must be direct|shadow|canary, got {c['rollout']}")
    for key in ("violation_windows", "cooldown_windows", "observation_windows", "adaptation_budget"):
        if int(c[key]) < 0:
            raise ValueError(f"controller.{key} must be >= 0")
    if not 0 < float(c["canary_fraction"]) < 1:
        raise ValueError("controller.canary_fraction must be in (0,1)")
    return cfg


def make_intent(template: str, consumer_id: str, intent_id: str | None = None, **overrides) -> Intent:
    base = load_yaml("intents.yaml")["intents"][template]
    body = deep_merge(base, overrides)
    return Intent(intent_id=intent_id or new_id("intent"), consumer_id=consumer_id, **body)


# ----------------------------------------------------------------------------- helpers
def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def mono_ms() -> float:
    return time.perf_counter() * 1000.0


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(arr) -> str:
    """ndarray -> base64(.npy) for JSON transport (dtype and shape preserved)."""
    import base64, io
    import numpy as np
    b = io.BytesIO(); np.save(b, arr, allow_pickle=False)
    return base64.b64encode(b.getvalue()).decode()


def unpack(s: str):
    import base64, io
    import numpy as np
    return np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


# ----------------------------------------------------------------------------- signing (Ed25519, MRV key)
class Signer:
    def __init__(self, key_dir: Path):
        key_dir.mkdir(parents=True, exist_ok=True)
        kp = key_dir / "mrv_ed25519.pem"
        if not kp.exists():
            pem = Ed25519PrivateKey.generate().private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
            kp.write_bytes(pem)
            os.chmod(kp, 0o600)
        self._key = serialization.load_pem_private_key(kp.read_bytes(), password=None)
        self.public_pem = self._key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()

    def sign(self, manifest: dict) -> str:
        return self._key.sign(canonical(manifest)).hex()


def verify_signature(public_pem: str, manifest: dict, signature_hex: str) -> bool:
    key = serialization.load_pem_public_key(public_pem.encode())
    assert isinstance(key, Ed25519PublicKey)
    try:
        key.verify(bytes.fromhex(signature_hex), canonical(manifest))
        return True
    except Exception:
        return False
