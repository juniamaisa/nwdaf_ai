"""Unit tests: configuration, intents, state machines, selection, SLA evaluation, gates, FA, drift, idempotency."""
import numpy as np
import pytest

import use_cases
from nwdaf.common import Intent, load_config, make_intent, verify_signature, Signer
from nwdaf.fa import FA, psi
from nwdaf.store import Store, TransitionError


def test_config_validation_rejects_bad_rollout():
    with pytest.raises(ValueError):
        load_config({"controller": {"rollout": "yolo"}})
    with pytest.raises(ValueError):
        load_config({"controller": {"canary_fraction": 1.5}})
    assert load_config()["controller"]["policy_version"] == "idlm-v1"


def test_intent_schema():
    it = make_intent("cim", "c1")
    assert it.task == "binary_classification" and it.constraints["min_recall"] == 0.98
    with pytest.raises(Exception):
        Intent(**(it.model_dump() | {"constraints": {"max_banana": 1}}))
    with pytest.raises(Exception):
        Intent(**(it.model_dump() | {"task": "clustering"}))


def test_check_constraints_unavailable_is_not_satisfied():
    c = {"min_recall": 0.9, "max_mae": 0.1}
    assert use_cases.check_constraints({"recall": 0.95}, c) == {"min_recall": True, "max_mae": None}
    assert use_cases.check_constraints({"recall": float("nan"), "mae": 0.2}, c) == {"min_recall": None, "max_mae": False}


def test_metrics():
    m = use_cases.classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1) and m["recall"] == 0.5
    r = use_cases.regression_metrics([1, 2, 3], [1, 2, 4])
    assert abs(r["mae"] - 1 / 3) < 1e-9


def _store(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    for v in (1, 2):
        s.artifact_insert({"model_uri": f"m/v{v}", "model_id": "m", "version": v, "service": "svc", "sha256": f"h{v}",
                           "size": 1, "state": "VALIDATED", "manifest": {}, "gates": [], "request_id": f"r{v}"})
    return s


def test_publication_is_idempotent(tmp_path):
    s = _store(tmp_path)
    again = s.artifact_insert({"model_uri": "m/v9", "model_id": "m", "version": 9, "service": "svc", "sha256": "x",
                               "size": 1, "state": "VALIDATED", "manifest": {}, "gates": [], "request_id": "r1"})
    assert again is False and len(s.artifacts()) == 2


def test_deployment_guards(tmp_path):
    s = _store(tmp_path)
    with pytest.raises(TransitionError):                 # not published -> no activation
        s.deploy_move("c", "svc", "m/v1", "ACTIVE")
    s.artifact_move("m/v1", "PUBLISHED"); s.artifact_move("m/v2", "PUBLISHED")
    s.deploy_move("c", "svc", "m/v1", "ACTIVE")
    with pytest.raises(TransitionError):                 # at most one ACTIVE
        s.deploy_move("c", "svc", "m/v2", "ACTIVE")
    s.deploy_move("c", "svc", "m/v1", "STANDBY"); s.deploy_move("c", "svc", "m/v2", "ACTIVE")
    s.artifact_move("m/v1", "QUARANTINED")
    with pytest.raises(TransitionError):                 # quarantined standby cannot be rolled back to
        s.deploy_move("c", "svc", "m/v1", "ACTIVE")
    with pytest.raises(TransitionError):                 # quarantine is terminal
        s.artifact_move("m/v1", "PUBLISHED")
    s.deploy_move("c", "svc", "m/v1", "RETIRED")
    with pytest.raises(TransitionError):                 # superseded deployment of a quarantined artifact: refused
        s.deploy_move("c", "svc", "m/v1", "SHADOW")


def test_reuse_of_superseded_published_version(tmp_path):
    s = _store(tmp_path)
    s.artifact_move("m/v1", "PUBLISHED"); s.artifact_move("m/v2", "PUBLISHED")
    s.deploy_move("c", "svc", "m/v1", "ACTIVE"); s.deploy_move("c", "svc", "m/v1", "STANDBY")
    s.deploy_move("c", "svc", "m/v2", "ACTIVE"); s.deploy_move("c", "svc", "m/v1", "RETIRED")
    assert s.deploy_move("c", "svc", "m/v1", "SHADOW") == "RETIRED"     # reuse of a still-published version


def test_job_state_machine(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    rid, new = s.job_create("r1", "k", "i", "consumer")
    rid2, new2 = s.job_create("r2", "k", "i", "consumer")
    assert new and not new2 and rid2 == "r1"
    for st in ("DATA_COLLECTION", "TRAINING", "VALIDATION", "PUBLISHED"):
        s.job_move("r1", st)
    with pytest.raises(TransitionError):
        s.job_move("r1", "TRAINING")


def test_signature_roundtrip(tmp_path):
    sg = Signer(tmp_path)
    m = {"model_uri": "u", "sha256": "abc"}
    sig = sg.sign(m)
    assert verify_signature(sg.public_pem, m, sig)
    assert not verify_signature(sg.public_pem, m | {"sha256": "abd"}, sig)


def test_psi_detects_shift():
    ref = [10] * 10
    assert psi(ref, ref) < 1e-6
    assert psi(ref, [0] * 9 + [100]) > 0.25


def test_fa_dedup_and_attribution(tmp_path):
    s = _store(tmp_path); s.artifact_move("m/v1", "PUBLISHED")
    fa = FA(s)
    r = {"consumer_id": "c", "service": "svc", "model_uri": "m/v1", "window_id": 3, "kind": "ground_truth",
         "role": "active", "metrics": {"recall": 0.5}}
    assert fa.receive(r) == {"accepted": True, "duplicate": False}
    assert fa.receive(r)["duplicate"] is True
    assert fa.receive(r | {"model_uri": "ghost/v1"})["accepted"] is False
    assert fa.receive({"kind": "nonsense"})["accepted"] is False
    assert fa.sla("c", {"min_recall": 0.9}) == {"min_recall": False}


def test_selection_feasible_set(tmp_path):
    from experiments.testbed import Testbed
    tb = Testbed(seed=0, runtime_dir=tmp_path)
    s = tb.fw.store
    base = {"precision": "fp32", "execution_profile": {"architecture": "x86_64"}}
    for v, (mae, lat) in enumerate([(0.10, 1.0), (0.12, 0.3), (0.30, 0.1)], start=1):
        s.artifact_insert({"model_uri": f"u/v{v}", "model_id": "u", "version": v, "service": "load_prediction",
                           "sha256": f"h{v}", "size": 1, "state": "VALIDATED", "gates": [], "request_id": f"r{v}",
                           "manifest": base | {"validation": {"mae": mae}, "runtime": {"p95_latency_ms": lat, "memory_mb": 1}}})
        s.artifact_move(f"u/v{v}", "PUBLISHED")
    prof = {"precision": "fp32", "architecture": "x86_64"}
    # v3 violates quality; among v1, v2 the lowest p95 latency wins
    assert tb.fw.mlo.select("c", "load_prediction", prof, {"max_mae": 0.15, "max_p95_latency_ms": 2}) == "u/v2"
    assert tb.fw.mlo.select("c", "load_prediction", prof, {"max_mae": 0.15, "max_p95_latency_ms": 0.2}) is None
    assert tb.fw.mlo.select("c", "load_prediction", prof | {"precision": "int8"}, {"max_mae": 0.15}) is None
    tb.client.close()


def test_uc3_generator_regimes():
    from use_cases import load_prediction as lp
    _, a = lp.generate("stationary", 10, 0, 1)
    _, b = lp.generate("abrupt", 30, 0, 1)
    assert a.shape == (600,) and b[1500:].mean() > 1.2 * b[:500].mean()
    X, y = lp.supervised(np.arange(300, dtype=float))
    assert X.shape[1] == lp.LAGS and y[0] == lp.LAGS - 1 + lp.HORIZON


def test_uc1_encoding_matches_bitplanes():
    from use_cases import cognitive_integrity as ci
    X, y = ci.split("upf", "test")
    e = ci.encode(X[:2], "upf")
    assert e.shape == (2, 40, 32) and set(np.unique(e)) <= {0.0, 1.0}
