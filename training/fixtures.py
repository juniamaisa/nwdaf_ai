"""Governance-test fixtures: candidates with a known, controlled quality difference from the incumbent.

A fixture appends a Mul node to the ACTIVE model's ONNX graph (y' = (1+gain) * y). Its true quality relative to the
incumbent is then determined by an oracle on the full observation period (not by the canary sample), which makes
false-rejection and false-acceptance rates of rollout decision rules measurable. Regression (UC3) only.
"""
from __future__ import annotations

import onnx
from onnx import helper, numpy_helper
import numpy as np

from nwdaf.common import new_id


def with_gain(onnx_bytes: bytes, gain: float) -> bytes:
    m = onnx.load_from_string(onnx_bytes)
    g = m.graph
    out = g.output[0].name
    g.initializer.append(numpy_helper.from_array(np.array(1.0 + gain, np.float32), "fixture_gain"))
    for n in g.node:                                       # rename the producer of the graph output
        n.output[:] = [f"{out}_pre" if o == out else o for o in n.output]
    g.node.append(helper.make_node("Mul", [f"{out}_pre", "fixture_gain"], [out], name="fixture_mul"))
    onnx.checker.check_model(m)
    return m.SerializeToString()


def inject(fw, cid: str, svc: str, gain: float, mode: str) -> dict:
    with fw.mlo.lock:
        cur = fw.mlo._active(cid, svc)
        a = fw.store.artifact(cur)
        man = a["manifest"]
        intent = fw.store.intent_get(consumer_id=cid, service=svc)
        cand = {"onnx": with_gain(fw.mrv.read(a["sha256"]), gain), "precision": man["precision"], "family": man["family"],
                "threshold": man["threshold"], "val_metrics": man["validation"],
                "reference_histogram": man["reference_histogram"], "histogram_range": man["histogram_range"],
                "seed": 0, "epochs": 0, "train_s": 0.0, "train_samples": 0}
        ds = dict(man["provenance"]["dataset"], fixture={"base": cur, "gain": gain})
        rid = new_id("fixture")
        v = fw.mrv.validate(rid, intent, cand, ds, gates_enabled=False, policy_version=fw.mlo.c["policy_version"])
        fw.mrv.publish(v["model_uri"])
        fw.mlo.deploy(cid, svc, v["model_uri"], mode=mode)
        return {"model_uri": v["model_uri"], "base": cur, "gain": gain, "mode": mode,
                "sha256": fw.store.artifact(v["model_uri"])["sha256"]}
