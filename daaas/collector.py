"""DAaaS: dataset registration/versioning/provenance and training-data provisioning (MTCP-DataCollect).

Base datasets are registered with content hashes. Operational ground-truth windows (delivered after their
labels become available) are kept in a bounded per-consumer buffer and are versioned by content hash when
they are used for (re)training, so every model remains traceable to the exact data it saw.
"""
from __future__ import annotations

import hashlib
from collections import deque

import numpy as np

import use_cases


class DAaaS:
    def __init__(self, recent_windows: int = 48):
        self.recent_windows = recent_windows
        self.operational: dict[tuple, deque] = {}
        self.registry: dict[str, dict] = {}

    # ------------------------------------------------------------------ operational ground truth
    def ingest(self, consumer_id: str, service: str, window_id: int, X: np.ndarray, y: np.ndarray):
        buf = self.operational.setdefault((consumer_id, service), deque(maxlen=max(self.recent_windows, 1) * 4))
        buf.append((window_id, X.astype(use_cases.get(service).STORAGE_DTYPE), y))

    def recent(self, consumer_id: str, service: str, k: int | None = None):
        buf = list(self.operational.get((consumer_id, service), []))
        return [(w, X.astype(np.float32), y) for w, X, y in buf[-(k or self.recent_windows):]]

    # ------------------------------------------------------------------ provisioning
    def _register(self, name: str, arrays: dict, provenance: dict) -> dict:
        h = hashlib.sha256()
        for k in sorted(arrays):
            h.update(np.ascontiguousarray(arrays[k]).tobytes())
        ds = {"dataset_id": f"{name}@{h.hexdigest()[:16]}", "sha256": h.hexdigest(),
              "samples": int(len(next(iter(arrays.values())))), **provenance}
        self.registry[ds["dataset_id"]] = ds
        return ds

    def collect(self, intent: dict, seed: int = 0):
        """Return train/validation arrays and the registered dataset record (provenance)."""
        svc, tr = intent["service"], intent.get("training", {})
        uc = use_cases.get(svc)
        recent = self.recent(intent["consumer_id"], svc, tr.get("window_count"))
        if svc == "cognitive_integrity":
            nfs = tr.get("nfs", ["upf"])
            Xtr, ytr = uc.dataset(nfs, "train", limit=tr.get("train_limit", 20000), seed=seed)
            Xva, yva = uc.dataset(nfs, "validation", limit=tr.get("val_limit", 5000), seed=seed)
            if recent:                       # chronological: newest windows validate
                cut = max(1, len(recent) - (tr.get("validation_windows") or max(1, int(len(recent) * 0.2))))
                Xtr = np.concatenate([Xtr] + [r[1] for r in recent[:cut]]); ytr = np.concatenate([ytr] + [r[2] for r in recent[:cut]])
                if len(recent) > cut:
                    Xva = np.concatenate([Xva] + [r[1] for r in recent[cut:]]); yva = np.concatenate([yva] + [r[2] for r in recent[cut:]])
            prov = {"base": {"nfs": nfs, "source": "data/cim_<nf>.npz (Free5GC recorded traces)"},
                    "operational_windows": [r[0] for r in recent]}
        elif svc == "load_prediction":
            if recent:
                series = [r for r in recent]
            else:
                series = tr["history"]          # [(window_id, X, y)] provided by the testbed at admission
            nv = tr.get("validation_windows") or max(1, int(len(series) * 0.2))
            cut = max(1, len(series) - nv)          # chronological: the newest windows validate
            Xtr = np.concatenate([r[1] for r in series[:cut]]); ytr = np.concatenate([r[2] for r in series[:cut]])
            va = series[cut:] or series[-1:]
            Xva = np.concatenate([r[1] for r in va]); yva = np.concatenate([r[2] for r in va])
            prov = {"base": "operational history", "operational_windows": [r[0] for r in series]}
        else:
            raise KeyError(svc)
        ds = self._register(f"{svc}-{intent['consumer_id']}", {"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva}, prov)
        return (Xtr, ytr, Xva, yva), ds
