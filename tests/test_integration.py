"""Integration and end-to-end tests over the real MTCP/MEP API (in-process ASGI transport).

E2E path: Intent -> Admission -> DataCollect -> Train -> Validate -> Publish -> MEP-Request/Load -> Infer ->
Report -> degradation detection -> adaptation -> candidate validation -> controlled deployment -> promotion
or rollback.
"""
import numpy as np
import pytest

from experiments.testbed import Testbed, run_adaptation, uc3_windows
from nwdaf.api import Framework
from nwdaf.common import make_intent


@pytest.fixture
def uc3(tmp_path):
    tb = Testbed(seed=5, runtime_dir=tmp_path)
    wins = uc3_windows("abrupt", 60, 168, 5)
    for w in range(-166, 0):
        tb.fw.daaas.ingest("upf-t", "load_prediction", w, *wins[w])
    it = make_intent("load", "upf-t", training={"window_count": 168}).model_dump()
    yield tb, wins, it
    tb.client.close()


def test_mtcp_lifecycle_and_mep_load(uc3):
    tb, wins, it = uc3
    r = tb.admit(it)
    assert r.status_code == 202
    job = tb.fw.store.job(r.json()["request_id"])
    assert [s for s, _ in job["history"]] == ["REQUESTED", "DATA_COLLECTION", "TRAINING", "VALIDATION", "PUBLISHED"]
    art = tb.fw.store.artifacts(states=["PUBLISHED"])[0]
    assert {g["gate"] for g in art["gates"]} >= {"quality", "latency", "memory", "compatibility", "integrity", "provenance"}
    assert art["manifest"]["provenance"]["dataset"]["sha256"] and art["signature"]
    d = tb.dee("upf-t", "load_prediction"); d.start()
    out = d.process_window(0, wins[0][0])
    assert out["served"].shape == wins[0][1].shape
    d.ground_truth(0, wins[0][1])
    assert d.flush() and not d.outbox
    assert tb.fw.fa.status["upf-t"]["quality"]["model_uri"] == art["model_uri"]


def test_e2e_adaptation_promotion(tmp_path):
    df, s, tb, dec = run_adaptation("load_prediction", "proposed", "abrupt", seed=2, n_windows=90, history=168)
    acts = set(dec.action)
    assert {"RETRAIN_MODEL"} & acts or {"FINE_TUNE_MODEL"} & acts
    assert "DEPLOY_MODEL" in acts                              # shadow promotion happened
    assert s["model_updates"] >= 1 and s["served_fraction"] == 1.0
    late = df[df.window >= 70].sla_violation.mean()
    mid = df[(df.window >= 30) & (df.window < 40)].sla_violation.mean()
    assert late < mid                                          # adaptation restored service quality
    tb.close()


def test_static_policy_never_adapts():
    df, s, tb, dec = run_adaptation("load_prediction", "static", "abrupt", seed=2, n_windows=50, history=168)
    assert s["trainings"] == 1 and s["model_updates"] == 0
    tb.close()


def test_rollback_to_standby_after_bad_promotion(uc3):
    tb, wins, it = uc3
    tb.fw.mlo.c["rollout"] = "direct"
    tb.admit(it)
    d = tb.dee("upf-t", "load_prediction"); d.start()
    v1 = d.active.uri
    # a deliberately poor candidate (shuffled targets) bypassing gates, deployed directly
    def poison(c):
        return c
    data, ds = tb.fw.daaas.collect(it)
    X, y, Xv, yv = data
    bad = ((X, np.random.default_rng(0).permutation(y), Xv, yv), ds)
    rid, _ = tb.fw.mlo.submit(it, "bad", trigger="feedback", opts={"data": bad, "skip_gates": True})
    v2 = tb.fw.store.job(rid)["result"]["model_uri"]
    d.sync(); assert d.active.uri == v2 and d.standby.uri == v1
    prev = None
    for w in range(0, 6):
        d.sync(); X, y = wins[w]; d.process_window(w, X)
        if prev is not None:
            tb.fw.daaas.ingest("upf-t", "load_prediction", w - 1, *prev); d.ground_truth(w - 1, prev[1])
        d.flush(); prev = (X, y)
    d.sync()
    assert d.active.uri == v1                                  # authorized rollback, in-memory standby
    assert tb.fw.store.deploy_state("upf-t", v2) == "FAILED"
    assert any(x["action"] == "ROLLBACK_MODEL" for x in tb.fw.store.decisions("upf-t"))


def test_restart_recovery(uc3, tmp_path):
    tb, wins, it = uc3
    tb.admit(it)
    before = tb.fw.store.deployments(states=["ACTIVE"])
    fw2 = Framework(tb.cfg, tb.tmp)                            # new management process, same persistent state
    assert fw2.store.deployments(states=["ACTIVE"]) == before
    assert fw2.store.artifacts(states=["PUBLISHED"])[0]["signature"]


def test_uc1_lifecycle_int8(tmp_path):
    tb = Testbed(seed=1, runtime_dir=tmp_path)
    it = make_intent("cim", "ocu-1", training={"nfs": ["upf"], "epochs": 3, "train_limit": 6000}).model_dump()
    r = tb.admit(it)
    job = tb.fw.store.job(r.json()["request_id"])
    assert job["state"] in ("PUBLISHED", "REJECTED")
    if job["state"] == "PUBLISHED":
        a = tb.fw.store.artifacts(states=["PUBLISHED"])[0]
        assert a["manifest"]["precision"] == "int8" and a["manifest"]["runtime"]["p95_latency_ms"] < 0.5
    tb.client.close()


def test_histogram_bins_must_match_reference(uc3):
    """Regression (found in containerized E04): a report histogram with bins different from the model's reference
    histogram is rejected as invalid instead of raising inside the PSI computation (HTTP 500)."""
    tb, wins, it = uc3
    tb.admit(it)
    uri = tb.fw.store.artifacts(states=["PUBLISHED"])[0]["model_uri"]
    rep = {"consumer_id": "upf-t", "service": "load_prediction", "model_uri": uri, "window_id": 7, "kind": "runtime",
           "role": "active", "metrics": {"histogram": [1] * 100}}
    r = tb.client.post("/mep/reports", json={"reports": [rep]}, headers={"Authorization": f"Bearer {tb.token('upf-t')}"})
    assert r.status_code == 200 and r.json()["rejected"] == 1


def test_start_applies_fallback_after_load_failure(uc3):
    """Regression (found in containerized E07): when the active artifact is corrupted, DEE.start() reports the load
    failure, the MLO quarantines it and activates the standby; the activation must not be skipped by the event cursor."""
    tb, wins, it = uc3
    tb.fw.mlo.c["rollout"] = "direct"
    tb.admit(it)
    data, ds = tb.fw.daaas.collect(it)
    rid, _ = tb.fw.mlo.submit(it, "second", trigger="feedback", opts={"data": (data, ds), "skip_gates": True})
    v2 = tb.fw.store.job(rid)["result"]["model_uri"]
    a2 = tb.fw.store.artifact(v2)
    p = tb.fw.mrv.path(a2["sha256"]); b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF; p.write_bytes(b)
    d = tb.dee("upf-t", "load_prediction"); d.start()
    assert d.active is None                                   # corrupted artifact refused
    d.flush(); d.sync()
    assert tb.fw.store.artifact(v2)["state"] == "QUARANTINED"
    assert d.active is not None and d.active.uri != v2         # standby (v1) activated and loaded


def test_session_backlogs_daaas_delivery_when_manager_unreachable(uc3):
    from dee.session import ConsumerSession

    class Down:
        def post(self, *a, **k):
            raise ConnectionError("unreachable")
    tb, wins, it = uc3
    s = ConsumerSession(tb.client, tb.token("upf-t"), tb.cfg, "load_prediction", "upf-t", "abrupt", 5, 4, 168)
    s.client = Down()
    assert s.deliver([(0, *wins[0])], strict=False) is False and len(s.backlog) == 1
    s.client = tb.client
    assert s.deliver([(1, *wins[1])], strict=False) is True and s.backlog == []
