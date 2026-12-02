"""E01 - MTCP/MEP protocol conformance. Each case maps to a formal property of protocols/formal/NWDAF_AIaaS.tla."""
from __future__ import annotations

import threading
import time

import jwt
import pandas as pd

from dee.runtime import LoadError
from experiments.testbed import Testbed, uc3_windows
from nwdaf.api import SCOPES, Framework, create_app
from nwdaf.common import make_intent
from nwdaf.store import TransitionError


def _uc3_tb(seed=1):
    tb = Testbed("proposed", seed=seed)
    wins = uc3_windows("stationary", 4, 168, seed)
    return tb, wins


def _admit_uc3(tb, wins, cid, key="k1", **kw):
    for w in range(-166, 0):
        tb.fw.daaas.ingest(cid, "load_prediction", w, *wins[w])
    it = make_intent("load", cid, training={"window_count": 168}, **kw).model_dump()
    return it, tb.admit(it, key)


def run(run_ctx, P):
    rows = []

    def case(name, prop, expected, observed, ok):
        rows.append({"case": name, "property": prop, "expected": str(expected), "observed": str(observed)[:300],
                     "pass": bool(ok)})

    tb, wins = _uc3_tb()
    H = lambda sub, scopes=("mtcp", "mep"): {"Authorization": f"Bearer {tb.token(sub, scopes)}"}
    # 1 valid lifecycle
    it, r = _admit_uc3(tb, wins, "upf-1")
    job = tb.fw.store.job(r.json()["request_id"])
    dep = tb.fw.store.deployments(consumer_id="upf-1", states=["ACTIVE"])
    case("valid lifecycle request", "L1 EventualPublication", "202, PUBLISHED, ACTIVE",
         (r.status_code, job["state"], len(dep)), r.status_code == 202 and job["state"] == "PUBLISHED" and len(dep) == 1)
    uri = dep[0]["model_uri"]
    # 2 duplicate requests (same Idempotency-Key) issued concurrently
    res = []
    th = [threading.Thread(target=lambda: res.append(tb.admit(it, "dup").json())) for _ in range(5)]
    [t.start() for t in th]; [t.join() for t in th]
    n_jobs = len({x["request_id"] for x in res}); created = sum(x["created"] for x in res)
    pubs = tb.fw.store.q("SELECT COUNT(*) FROM artifacts WHERE request_id=?", (res[0]["request_id"],))[0][0]
    case("5 concurrent duplicate requests", "S1 ExactlyOncePublication", "1 job, 1 creation, <=1 artifact",
         (n_jobs, created, pubs), n_jobs == 1 and created == 1 and pubs <= 1)
    # 3 replay after completion
    r2 = tb.admit(it, "k1")
    case("replayed completed request", "S1 ExactlyOncePublication", "same request_id, created=False",
         r2.json(), r2.json()["request_id"] == r.json()["request_id"] and not r2.json()["created"])
    # 4 invalid intents
    bad = dict(it, task="clustering")
    r3 = tb.client.post("/mtcp/requests", json=bad, headers=H("upf-1") | {"Idempotency-Key": "b1"})
    case("invalid task", "TypeOK", 400, r3.status_code, r3.status_code == 400)
    bad = dict(it, constraints={"max_banana": 1})
    r3 = tb.client.post("/mtcp/requests", json=bad, headers=H("upf-1") | {"Idempotency-Key": "b2"})
    case("unknown constraint", "TypeOK", 400, r3.status_code, r3.status_code == 400)
    r3 = tb.client.post("/mtcp/requests", json=it, headers=H("upf-1"))
    case("missing Idempotency-Key", "Idempotency", 400, r3.status_code, r3.status_code == 400)
    un = dict(it, constraints={"max_mae": -1.0}, intent_id="intent-unsat")
    r3 = tb.admit(un, "u1"); j = tb.fw.store.job(r3.json()["request_id"])
    case("unsatisfiable intent", "Terminal rejection", "REJECTED", j["state"], j["state"] == "REJECTED")
    # 5 authorization
    r4 = tb.client.post("/mtcp/requests", json=it, headers={"Idempotency-Key": "a1"})
    case("no token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    r4 = tb.client.post("/mtcp/requests", json=it, headers=H("upf-1", ("mep",)) | {"Idempotency-Key": "a2"})
    case("wrong scope", "AuthorizedOnly", 403, r4.status_code, r4.status_code == 403)
    r4 = tb.client.post("/mtcp/requests", json=it, headers=H("smf-9") | {"Idempotency-Key": "a3"})
    case("subject/consumer mismatch", "AuthorizedOnly", 403, r4.status_code, r4.status_code == 403)
    expired = jwt.encode({"sub": "upf-1", "scope": SCOPES["mtcp"], "iss": tb.fw.issuer, "exp": int(time.time()) - 5},
                         tb.fw.secret, algorithm="HS256")
    r4 = tb.client.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {expired}", "Idempotency-Key": "a4"})
    case("expired token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    forged = jwt.encode({"sub": "upf-1", "scope": SCOPES["mtcp"], "iss": tb.fw.issuer, "exp": int(time.time()) + 60},
                        "attacker-secret", algorithm="HS256")
    r4 = tb.client.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {forged}", "Idempotency-Key": "a5"})
    case("forged token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    r4 = tb.client.post("/mep/reports", json={"reports": [{"consumer_id": "smf-9", "kind": "runtime", "window_id": 1,
                                                           "model_uri": uri}]}, headers=H("upf-1"))
    case("report on behalf of another consumer", "AuthorizedOnly / FeedbackAttribution", 403, r4.status_code,
         r4.status_code == 403)
    # 6 MEP retrieval, feedback attribution, deduplication
    dee = tb.dee("upf-1", "load_prediction")
    dee.start()
    case("MEP-Request/Load of ACTIVE model", "AuthorizedActivation", uri, dee.active.uri, dee.active.uri == uri)
    X, y = wins[0]
    dee.process_window(0, X); dee.ground_truth(0, y)
    batch = list(dee.outbox)
    r5 = tb.client.post("/mep/reports", json={"reports": batch}, headers=H("upf-1"))
    r6 = tb.client.post("/mep/reports", json={"reports": batch}, headers=H("upf-1"))
    dee.outbox.clear()
    case("duplicate MEP-Report batch", "FeedbackDedup", "second batch all duplicates", (r5.json(), r6.json()),
         r6.json()["accepted"] == 0 and r6.json()["duplicates"] == r5.json()["accepted"] + r5.json()["duplicates"])
    r7 = tb.client.post("/mep/reports", json={"reports": [{"consumer_id": "upf-1", "service": "load_prediction",
                                                           "kind": "runtime", "window_id": 9,
                                                           "model_uri": "nwdaf://mrv/ghost/v9"}]}, headers=H("upf-1"))
    case("report for unknown model version", "FeedbackAttribution", "rejected", r7.json(), r7.json()["rejected"] == 1)
    r8 = tb.client.post("/mep/reports", json={"reports": [{}] * 600}, headers=H("upf-1"))
    case("oversized report batch", "Bounded resources", 413, r8.status_code, r8.status_code == 413)
    # 7 incompatible model request: consumer with int8 profile, only fp32 models exist, no admitted model
    it8 = make_intent("load", "upf-2", execution_profile={"precision": "int8"}).model_dump()
    tb.fw.store.intent_put(it8)
    r9 = tb.client.post("/mep/requests", json={"consumer_id": "upf-2", "service": "load_prediction"}, headers=H("upf-2"))
    case("incompatible execution profile", "Compatibility", "404 MODEL_NOT_AVAILABLE", (r9.status_code, r9.json().get("cause")),
         r9.status_code == 404)
    # 8 tampered manifest (schema/metadata) -> signature verification fails at DEE
    sm = tb.fw.mrv.signed_manifest(uri)
    tampered = {"manifest": dict(sm["manifest"], threshold=0.01), "signature": sm["signature"], "public_key": sm["public_key"]}
    try:
        dee.fetch_and_verify(tampered); res_t = "loaded"
    except LoadError as e:
        res_t = e.reason
    case("tampered manifest metadata", "AuthorizedActivation", "signature", res_t, res_t == "signature")
    # 9 invalid transitions
    try:
        tb.fw.store.job_move(job["request_id"], "TRAINING"); obs = "allowed"
    except TransitionError:
        obs = "refused"
    case("PUBLISHED job -> TRAINING", "ValidTransitions", "refused", obs, obs == "refused")
    # 10 decommission guard, retired-model loading
    rD = tb.client.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1},
                        headers=H("admin", ("admin",)))
    case("decommission last model in use (no force)", "DeadlockFreedom guard", 409, rD.status_code, rD.status_code == 409)
    rD = tb.client.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1, "force": True},
                        headers=H("admin", ("admin",)))
    ra = tb.client.get(f"/mep/artifacts/{sm['manifest']['sha256']}", headers=H("upf-1"))
    try:
        tb.fw.store.deploy_move("upf-1", "load_prediction", uri, "ACTIVE"); obs = "allowed"
    except TransitionError:
        obs = "refused"
    case("load/activate RETIRED model", "S2 NoStaleLoad", "410 + activation refused", (ra.status_code, obs),
         ra.status_code == 410 and obs == "refused")
    rD2 = tb.client.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1, "force": True},
                         headers=H("admin", ("admin",)))
    case("decommission twice", "ValidTransitions", 409, rD2.status_code, rD2.status_code == 409)
    tb.close()

    # 11 quarantine: corrupted artifact detected at DEE -> MRV quarantine -> blocked everywhere
    tb, wins = _uc3_tb(seed=2)
    it, r = _admit_uc3(tb, wins, "upf-3")
    uri = tb.fw.store.deployments(consumer_id="upf-3", states=["ACTIVE"])[0]["model_uri"]
    sha = tb.fw.store.artifact(uri)["sha256"]
    p = tb.fw.mrv.path(sha); b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF; p.write_bytes(bytes(b))
    dee = tb.dee("upf-3", "load_prediction")
    try:
        dee.start()
    except Exception:  # noqa: BLE001
        pass
    st = tb.fw.store.artifact(uri)["state"]
    ra = tb.client.get(f"/mep/artifacts/{sha}", headers=H("upf-3"))
    try:
        tb.fw.store.deploy_move("upf-3", "load_prediction", uri, "ACTIVE"); obs = "allowed"
    except TransitionError:
        obs = "refused"
    case("corrupted artifact -> quarantine", "S2' NoQuarantinedLoad", "QUARANTINED, 410, activation refused",
         (st, ra.status_code, obs, dee.active), st == "QUARANTINED" and ra.status_code == 410 and obs == "refused"
         and dee.active is None)
    tb.close()

    # 12 concurrent lifecycle requests from independent consumers (asynchronous MLO)
    tb = Testbed("proposed", seed=3)
    fw = Framework(tb.cfg, tb.tmp / "async", sync=False, seed=3)
    from fastapi.testclient import TestClient
    client = TestClient(create_app(fw), raise_server_exceptions=False)
    rids = []
    for i in range(4):
        wins = uc3_windows("stationary", 2, 168, 10 + i)
        cid = f"upf-c{i}"
        for w in range(-166, 0):
            fw.daaas.ingest(cid, "load_prediction", w, *wins[w])
        it = make_intent("load", cid, training={"window_count": 168}).model_dump()
        rr = client.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {fw.token(cid, [SCOPES['mtcp']])}",
                                                              "Idempotency-Key": "c"})
        rids.append(rr.json()["request_id"])
    t0 = time.time()
    while time.time() - t0 < 120 and any(fw.store.job(r)["state"] not in ("PUBLISHED", "REUSED", "REJECTED", "FAILED") for r in rids):
        time.sleep(0.2)
    states = [fw.store.job(r)["state"] for r in rids]
    case("4 concurrent consumers (async MLO, 2 workers)", "ProgressForEachNF", "all terminal", states,
         all(s in ("PUBLISHED", "REUSED") for s in states))
    # 13 restart recovery: a new management process on the same persistent state
    fw2 = Framework(tb.cfg, tb.tmp / "async", sync=True, seed=3)
    rec = [fw2.store.job(r)["state"] for r in rids]
    act = fw2.store.deployments(states=["ACTIVE"])
    case("management restart recovers lifecycle state", "Persistence", "jobs+deployments preserved", (rec, len(act)),
         rec == states and len(act) == 4)
    client.close(); tb.close()

    df = pd.DataFrame(rows)
    run_ctx.save_df("cases.csv", df)
    summ = {"cases": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum())}
    return df, summ
