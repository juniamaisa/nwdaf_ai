"""UC3 - UPF network load prediction (time-series regression).

Data: SYNTHETIC, seeded per-UPF load traces (1 sample = 1 min, 1 operational window = 60 samples).
The generator reproduces diurnal/weekly seasonality, AR(1) noise and bursts, and injects controlled regime
changes (gradual, abrupt, recurring) or frequent bursts without a regime change (bursty) towards a regime with 2-hour periodic bulk transfers. It is a controlled workload, not operational Free5GC telemetry.
"""
from __future__ import annotations

import numpy as np

from use_cases import regression_metrics

SERVICE = "load_prediction"
TASK = "regression"
LAGS, HORIZON, WINDOW = 120, 60, 60
INPUT_SHAPE = [LAGS]
STORAGE_DTYPE = np.float32          # compact DAaaS storage of operational windows
OUTPUT_TRANSFORM = "identity"
SCENARIOS = ("stationary", "gradual", "abrupt", "recurring", "bursty")
DAY = 1440
BULK_PERIOD = 120


def regime_params(scenario: str, w: int, n_windows: int):
    """Workload parameters for operational window w (negative w = pre-deployment history)."""
    a = dict(level=1.0, amp=0.45, batch=0.0)          # regime A: diurnal traffic only
    b = dict(level=1.4, amp=0.30, batch=0.35)         # regime B: + 2-hour periodic bulk transfers
    if scenario == "gradual" and w > 0:
        f = min(w / n_windows, 1.0)
        return {k: a[k] + f * (b[k] - a[k]) for k in a}
    if scenario == "abrupt" and w >= n_windows // 3:
        return b
    if scenario == "recurring" and w > 0 and (w // 36) % 2 == 1:
        return b
    return a


def generate(scenario: str, n_windows: int, history_windows: int, seed: int):
    """Return (t, load) for windows [-history_windows, n_windows)."""
    rng = np.random.default_rng(seed)
    t0, t1 = -history_windows * WINDOW, n_windows * WINDOW
    t = np.arange(t0, t1)
    load = np.empty(len(t))
    ar = 0.0
    burst = 0.0
    for i, ti in enumerate(t):
        p = regime_params(scenario, int(np.floor(ti / WINDOW)), n_windows)
        ar = 0.9 * ar + rng.normal(0, 0.012)
        # bursty: frequent short traffic bursts without a regime change (tests false triggering); other scenarios
        # keep the v1 random stream unchanged
        pb, sb = (0.02, 0.35) if scenario == "bursty" else (0.002, 0.15)
        burst = burst * 0.85 + (rng.exponential(sb) if rng.random() < pb else 0.0)
        season = 1 + p["amp"] * np.sin(2 * np.pi * ti / DAY) + 0.08 * np.sin(2 * np.pi * ti / (7 * DAY))
        bulk = p["batch"] * np.sin(2 * np.pi * ti / BULK_PERIOD)
        load[i] = max(p["level"] * (season + bulk) + ar + burst, 0.01)
    return t, load


def supervised(series: np.ndarray):
    """Sliding windows: X[i] = series[i:i+LAGS], y[i] = series[i+LAGS-1+HORIZON]."""
    n = len(series) - LAGS - HORIZON + 1
    if n <= 0:
        return np.zeros((0, LAGS), np.float32), np.zeros(0, np.float32)
    idx = np.arange(LAGS)[None, :] + np.arange(n)[:, None]
    return series[idx].astype(np.float32), series[np.arange(n) + LAGS - 1 + HORIZON].astype(np.float32)


def build_model(family: str, seed: int):
    from training.models import LAGS as _L, build_load
    assert _L == LAGS
    return build_load(family, seed)


def loss_fn():
    from training.models import load_loss
    return load_loss()


def postprocess(raw: np.ndarray) -> np.ndarray:
    return raw.reshape(-1)


def evaluate(y, yhat, threshold=None):
    return regression_metrics(y, yhat)


def persistence(X):
    """Naive baseline: last observed value."""
    return X[:, -1]


def windows(scenario, n_windows, history, seed):
    """Operational windows {w: (X, y)} for w in [-history+2, n_windows) of a synthetic scenario, or of a MEASURED
    series when scenario = 'series:<path.npy>' (normalised load produced by dee/telemetry.py)."""
    if scenario.startswith("series:"):
        load = np.load(scenario.split(":", 1)[1]).astype(np.float64)
        need = (history + n_windows) * WINDOW
        if len(load) < need:
            raise ValueError(f"measured series has {len(load)} samples; {need} required")
        load = load[-need:]
    else:
        _, load = generate(scenario, n_windows, history, seed)
    return windows_from_series(load, n_windows, history)


def windows_from_series(load: np.ndarray, n_windows: int, history: int):
    W, pad = WINDOW, LAGS + HORIZON - 1
    out = {}
    for w in range(-history + 2, n_windows):
        i0 = (w + history) * W
        seg = load[max(i0 - pad, 0): i0 + W]
        X, y = supervised(seg)
        out[w] = (X, y)
    return out
