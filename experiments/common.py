"""Evidence preservation: one directory per experiment run, with configuration, manifest and raw data."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import sklearn
import torch
import yaml

from nwdaf.common import FRAMEWORK_VERSION, RESULTS, ROOT, sha256_file

STATUSES = {"IMPLEMENTED_AND_EXECUTED", "IMPLEMENTED_AND_PARTIALLY_EXECUTED", "IMPLEMENTED_NOT_EXECUTED",
            "BLOCKED_BY_INFRASTRUCTURE", "FAILED", "DEFERRED_WITH_JUSTIFICATION"}


def hardware() -> dict:
    cpu = ""
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:  # noqa: BLE001
        cpu = platform.processor()
    return {"architecture": platform.machine(), "cpu_model": cpu, "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 2), "os": platform.platform(),
            "kernel": platform.release(), "python": platform.python_version(), "accelerator": "none (CPU only)",
            "container_limits": _cgroup_limits()}


def _cgroup_limits():
    out = {}
    for k, p in {"cpu.max": "/sys/fs/cgroup/cpu.max", "memory.max": "/sys/fs/cgroup/memory.max"}.items():
        try:
            out[k] = open(p).read().strip()
        except OSError:
            pass
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unversioned"


CODE_DIRS = ("nwdaf", "dee", "training", "daaas", "use_cases", "experiments", "config", "deployment")
LEVELS = {"functional": "L1 native-process (in-process ASGI / loopback TCP)", "containerized": "L2 containerized distributed execution",
          "operational_network": "L3 virtualized 5G core + RAN NFs (Open5GS/UERANSIM containers, userspace SCTP/UPF)"}


def code_hash() -> str:
    """Hash of the tracked source tree that determines experimental behaviour (used for resume decisions)."""
    import hashlib
    h = hashlib.sha256()
    # Fetched third-party sources and generated testbed files (git-ignored) are excluded since the consolidation
    # (2026-12-02); on the paper host they were included, so reference code hashes are not comparable with new ones.
    skip = ("deployment/5gc/src/", "deployment/5gc/configs/", "deployment/5gc/run/")
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.relative_to(ROOT).as_posix().startswith(skip):
                continue
            if p.is_file() and "__pycache__" not in p.parts and "secrets" not in p.parts and "generated" not in p.parts \
                    and p.suffix in (".py", ".yaml", ".yml", ".txt", ".sh", ".mgmt", ".dee") or p.name.startswith("Dockerfile"):
                h.update(str(p.relative_to(ROOT)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def dataset_hashes() -> dict:
    return {p.name: sha256_file(p)[:16] for p in sorted((ROOT / "data").glob("cim_*.npz"))}


class Run:
    def __init__(self, exp_id: str, config: dict, profile: str, mode: str = "functional"):
        self.exp_id, self.mode, self.profile = exp_id, mode, profile
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{profile}"
        self.dir = RESULTS / mode / exp_id / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.config = config
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self.manifest = {
            "experiment_id": exp_id, "run_id": self.run_id, "profile": profile, "started_utc": _utc(self.t0),
            "execution_mode": mode, "environment_level": LEVELS[mode], "code_hash": code_hash(),
            "resolved_environment": _resolved_env(),
            "git_commit": git_commit(), "framework_version": FRAMEWORK_VERSION,
            "dependencies": {"torch": torch.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
            "container_images": "none (process-level testbed; see deployment/compose.yaml for the container variant)"
            if mode == "functional" else "recorded per stack in docker/*/docker_image_inspect.json or evidence/images.json",
            "hardware": hardware(), "datasets": dataset_hashes(), "config": config, "status": "RUNNING",
        }
        # Consolidated repository: image identifiers and campaign of every run (closes the provenance gap of E14,
        # E19-live, E20 and E21 in the reference evidence, docs/final_audit_v3.md section 1.1)
        if os.environ.get("NWDAF_IMAGE_IDS"):
            self.manifest["container_image_ids"] = json.loads(os.environ["NWDAF_IMAGE_IDS"])
        if os.environ.get("NWDAF_CAMPAIGN"):
            self.manifest["campaign_id"] = os.environ["NWDAF_CAMPAIGN"]

    def save_df(self, name: str, df: pd.DataFrame):
        if len(df):
            df.to_parquet(self.dir / f"{name}.parquet", index=False) if not name.endswith(".csv") else \
                df.to_csv(self.dir / name, index=False)

    def save_text(self, name: str, text: str):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def save_json(self, name: str, obj):
        (self.dir / name).parent.mkdir(parents=True, exist_ok=True)
        (self.dir / name).write_text(json.dumps(obj, indent=1, default=_np))

    def finish(self, status: str, summary: pd.DataFrame | dict | None = None, notes: str = "", **extra):
        assert status in STATUSES, status
        if isinstance(summary, dict):
            summary = pd.DataFrame([summary])
        if summary is not None and len(summary):
            summary.to_csv(self.dir / "summary.csv", index=False)
        self.manifest.update(status=status, finished_utc=_utc(time.time()), duration_s=round(time.time() - self.t0, 1),
                             notes=notes, **extra)
        self.save_json("manifest.json", self.manifest)
        return self.dir


def _resolved_env():
    p = RESULTS / "environment" / "environment.json"
    return json.loads(p.read_text()) if p.exists() else "not discovered (run python main.py --mode discover)"


def _utc(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def latest(exp_id: str, mode: str = "functional", profile: str | None = None, completed: bool = True) -> Path | None:
    base = RESULTS / mode / exp_id
    runs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []   # run ids are timestamps
    out = []
    for r in runs:
        m = r / "manifest.json"
        if not m.exists():
            continue
        st = json.loads(m.read_text()).get("status")
        if profile and not r.name.endswith(profile):
            continue
        if completed and st not in ("IMPLEMENTED_AND_EXECUTED", "IMPLEMENTED_AND_PARTIALLY_EXECUTED"):
            continue
        out.append(r)
    return out[-1] if out else None
