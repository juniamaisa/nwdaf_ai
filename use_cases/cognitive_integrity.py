"""UC1 - Cognitive Integrity Monitoring (CIM): code-reuse-attack detection on fixed-size execution windows.

Data: recorded execution traces of nine Free5GC network functions (NOMS 2026 pipeline, bit40 compact encoding,
S=32 instructions per window, grouped/leakage-audited splits). The repository ships balanced subsets
(data/cim_<nf>.npz, provenance in data/cim_<nf>.json). This is recorded-data replay, not live trace acquisition.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from nwdaf.common import ROOT
from use_cases import classification_metrics

SERVICE = "cognitive_integrity"
TASK = "binary_classification"
INPUT_SHAPE = [40, 32]
STORAGE_DTYPE = np.uint8          # compact DAaaS storage of operational windows
OUTPUT_TRANSFORM = "sigmoid"
NFS = ["amf", "ausf", "nrf", "nssf", "pcf", "smf", "udm", "udr", "upf"]
SPLITS = {"train": 0, "validation": 1, "test": 2}


@lru_cache(maxsize=16)
def load_nf(nf: str):
    d = np.load(ROOT / "data" / f"cim_{nf}.npz")
    return {k: d[k] for k in d.files}


def encode(words: np.ndarray, nf: str = "amf") -> np.ndarray:
    """uint64 40-bit instruction words [B,32] -> float32 bit planes [B,40,32] (NOMS 2026 representation)."""
    shifts = load_nf(nf)["bit_shifts"].astype(np.uint64)
    return ((words[:, None, :] >> shifts[None, :, None]) & np.uint64(1)).astype(np.float32)


def split(nf: str, name: str):
    d = load_nf(nf)
    m = d["split"] == SPLITS[name]
    return d["X"][m], d["y"][m].astype(np.int64)


def dataset(nfs, name: str, limit: int | None = None, seed: int = 0):
    xs, ys = zip(*(split(nf, name) for nf in nfs))
    X, y = np.concatenate(xs), np.concatenate(ys)
    if limit and len(y) > limit:
        idx = np.random.default_rng(seed).choice(len(y), limit, replace=False)
        X, y = X[idx], y[idx]
    return encode(X), y


def build_model(family: str, seed: int):
    from training.models import build_cim
    return build_cim(family, seed)


def loss_fn():
    from training.models import cim_loss
    return cim_loss()


def postprocess(raw: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-raw.reshape(-1)))


def select_threshold(y, score):
    """Validation threshold maximizing MCC (as in the NOMS 2026 pipeline)."""
    best, best_t = -2, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        p = score >= t
        tp = np.sum(p & (y == 1)); tn = np.sum(~p & (y == 0)); fp = np.sum(p & (y == 0)); fn = np.sum(~p & (y == 1))
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))) or 1.0
        mcc = (tp * tn - fp * fn) / den
        if mcc > best:
            best, best_t = mcc, float(t)
    return best_t


def evaluate(y, score, threshold):
    return classification_metrics(y, score, threshold)


def operational_window(nf_mix: dict, n: int, rng: np.random.Generator):
    """Draw one operational window of n execution windows from the test split with NF mixture weights."""
    nfs, w = list(nf_mix), np.array(list(nf_mix.values()), float)
    counts = rng.multinomial(n, w / w.sum())
    xs, ys = [], []
    for nf, c in zip(nfs, counts):
        if c:
            X, y = split(nf, "test")
            idx = rng.choice(len(y), c, replace=False)
            xs.append(X[idx]); ys.append(y[idx])
    X, y = np.concatenate(xs), np.concatenate(ys)
    perm = rng.permutation(len(y))
    return encode(X[perm]), y[perm]


def mixture(scenario: str, n_windows: int):
    """UC1 operational workload: NF mixture observed by an O-CU/edge DEE (recorded traces replay)."""
    others = {nf: 1.0 for nf in NFS if nf != "upf"}
    if scenario == "stationary":
        return lambda w: {"upf": 1.0}
    if scenario.startswith("nf:"):           # single-NF consumer (heterogeneous lifecycle, E02/E10)
        nf = scenario[3:]
        assert nf in NFS, nf
        return lambda w: {nf: 1.0}
    if scenario == "abrupt":                 # co-located NF workload change at n/3
        return lambda w: {"upf": 1.0} if w < n_windows // 3 else others
    if scenario == "gradual":
        return lambda w: {"upf": 1.0 - min(w / n_windows, 1) * 0.9, **{k: min(w / n_windows, 1) * 0.9 / 8 for k in others}}
    raise KeyError(scenario)
