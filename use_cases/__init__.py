"""AI-service use cases sharing the same MTCP/MEP contracts.

Each use case provides: input schema, model families, task metrics, and a quality check against intent
constraints. The lifecycle code never branches on the algorithm, only on the task.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics(y, score, threshold):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    m = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "samples": int(len(y))}
    m["recall"] = tp / (tp + fn) if tp + fn else float("nan")
    m["precision"] = tp / (tp + fp) if tp + fp else float("nan")
    m["fpr"] = fp / (fp + tn) if fp + tn else float("nan")
    m["f1"] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    both = len(np.unique(y)) == 2
    m["pr_auc"] = float(average_precision_score(y, score)) if both else float("nan")
    m["roc_auc"] = float(roc_auc_score(y, score)) if both else float("nan")
    return m


def regression_metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    return {"mae": mae, "rmse": float(np.sqrt(np.mean(err ** 2))),
            "nmae": mae / max(float(np.mean(np.abs(y))), 1e-9), "samples": int(len(y))}


# Mapping intent constraint -> (metric, direction). Latency/memory are runtime constraints checked by MRV/FA.
QUALITY_CONSTRAINTS = {
    "min_recall": ("recall", "ge"), "min_pr_auc": ("pr_auc", "ge"), "min_precision": ("precision", "ge"),
    "max_fpr": ("fpr", "le"), "max_mae": ("mae", "le"), "max_rmse": ("rmse", "le"), "max_nmae": ("nmae", "le"),
}
RUNTIME_CONSTRAINTS = {"max_p95_latency_ms": ("p95_latency_ms", "le"), "max_memory_mb": ("memory_mb", "le")}


def check_constraints(metrics: dict, constraints: dict, kinds=("quality", "runtime")):
    """Return {constraint: True/False/None}; None means the metric is unavailable (never counted as satisfied)."""
    table = {}
    if "quality" in kinds:
        table.update(QUALITY_CONSTRAINTS)
    if "runtime" in kinds:
        table.update(RUNTIME_CONSTRAINTS)
    out = {}
    for c, bound in constraints.items():
        if c not in table:
            continue
        metric, op = table[c]
        v = metrics.get(metric)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[c] = None
        else:
            out[c] = bool(v >= bound) if op == "ge" else bool(v <= bound)
    return out


def get(service: str):
    if service == "cognitive_integrity":
        from use_cases import cognitive_integrity as m
    elif service == "load_prediction":
        from use_cases import load_prediction as m
    else:
        raise KeyError(f"unknown service {service}")
    return m
