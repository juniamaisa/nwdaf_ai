"""Containerized experiments (environment level L2).

The management service (MLO, MRV, FA, DAaaS, training) and the DEEs run in separate Docker containers. All MTCP/MEP
traffic is HTTP/2 over TLS with mutual authentication on the Compose network 'sbi'. The experiment runner (host)
controls operational time through each DEE agent's testbed-control port and observes lifecycle state through the
management service's admin API (runner identity, admin scope). Final evaluations use the 'final' seed partition only.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from experiments.adaptation import adaptation_metrics, frozen_v2, load_seed_partition
from experiments.cluster import Stack, cgroup_cpu_seconds, sh
from nwdaf.common import ROOT

UC3, UC1 = "load_prediction", "cognitive_integrity"
DEE_OF = {UC3: "dee-upf-1", UC1: "dee-ocu-1"}
ADAPT = {"RETRAIN_MODEL", "FINE_TUNE_MODEL", "PREDICTIVE_RETRAIN", "REUSE_MODEL", "CHANGE_MODEL_VARIANT"}


def C(P):
    return P.get("containerized", {})


def fresh(project="nwdaf", env=None, extra_dees=None) -> Stack:
    st = Stack(project, extra_dees=extra_dees, env=env)
    st.down()
    return st.up()


def policies_under_test():
    """Baselines and proposed controllers (ids follow docs/methodology.md)."""
    pols = {"B1_static": ("static", None), "B2_periodic": ("periodic", None), "B4_adaptive_direct": ("adaptive_direct", None),
            "B5_threshold": ("threshold", None), "P_idlm-v1": ("proposed", None)}
    fz = frozen_v2()
    if fz:
        pols["P_idlm-v2"] = (fz[0], fz[1])
    return pols, (fz[2] if fz else None)


# =================================================================================================== one operational run
def op_run(st: Stack, service, label, policy, overrides, scenario, seed, n, history, cpu_limit=None):
    """One adaptation run against a deployed stack. Returns (summary, windows df, decisions df)."""
    svc_name = DEE_OF[service]
    data_scenario = "stationary" if scenario == "resource_constrained" else scenario
    st.admin("POST", "/admin/reset", json={"policy": policy, "overrides": overrides, "seed": seed})
    cid = st.cid(svc_name)
    rows, constrained_from = [], None
    try:
        with st.agent(svc_name) as a:
            adm = a.post("/setup", json={"scenario": data_scenario, "seed": seed, "n_windows": n, "history": history}).json()
            if "job_state" not in adm:
                raise RuntimeError(f"setup failed: {str(adm)[:400]}")
            step = 8
            for w0 in range(0, n, step):
                if cpu_limit and constrained_from is None and w0 >= n // 3:
                    sh(["docker", "update", "--cpus", str(cpu_limit), cid]); constrained_from = w0
                r = a.post("/run", json={"start": w0, "stop": min(w0 + step, n)})
                r.raise_for_status(); rows += r.json()
            stats = a.get("/stats").json()
    finally:
        if constrained_from is not None:
            sh(["docker", "update", "--cpus", str(st.env.get("DEE_CPUS", "0.5")), cid], check=False)
    state = st.admin("GET", "/admin/state")
    df = pd.DataFrame(rows).assign(policy=policy, label=label, scenario=scenario)
    dec = pd.DataFrame(state["decisions"])
    if len(dec):
        dec = dec[dec.action != "CONTINUE_EXECUTION"].assign(label=label, scenario=scenario, seed=seed, service=service)
    tim = pd.DataFrame(state["timings"])
    v = df.sla_violation.astype(bool).to_numpy()
    rv = df.get("runtime_violation", pd.Series(False, index=df.index)).fillna(False).astype(bool).to_numpy()
    acts = dec.action.value_counts().to_dict() if len(dec) else {}
    arts = state["artifacts"]
    s = {"service": service, "label": label, "policy": policy, "scenario": scenario, "seed": seed, "windows": len(df),
         "svr": float(v.mean()), "violation_windows": int(v.sum()),
         "runtime_violation_windows": int(rv.sum()), "svr_any": float((v | rv).mean()),
         "trainings": int(len(tim)), "rejected_candidates": int((tim.outcome == "REJECTED").sum()) if len(tim) else 0,
         "promotions": int(acts.get("DEPLOY_MODEL", 0)), "rollbacks": int(acts.get("ROLLBACK_MODEL", 0)),
         "predictive_actions": int(acts.get("PREDICTIVE_RETRAIN", 0)),
         "variant_changes": int(acts.get("CHANGE_MODEL_VARIANT", 0)),
         "model_updates": int(stats["dee"].get("swaps", 1)) - 1,
         "train_cpu_s": float(tim.train_cpu_s.sum()) if len(tim) else 0.0,
         "train_wall_s": float(tim.T_training.sum() / 1e3) if len(tim) else 0.0,
         "served_fraction": float(df.served.mean()),
         "degraded_models_published": sum(1 for a_ in arts if a_.get("quality_status") == "DEGRADED_IMPROVEMENT"),
         "reports_sent": stats["dee"].get("reports_sent"), "reports_dropped": stats["dee"].get("reports_dropped"),
         "time_to_model_s": adm.get("time_to_model_s"), "http_version": adm.get("http_version"),
         "constrained_from_window": constrained_from, "dee_host": adm.get("hostname")}
    s |= adaptation_metrics(df, dec if len(dec) else pd.DataFrame(columns=["action", "window_id"]),
                            service, "stationary" if scenario in ("bursty", "resource_constrained") else scenario, n)
    return s, df, dec


# =================================================================================================== E06 adaptation
def adaptation(run, P):
    A = C(P).get("adaptation", {})
    seeds = load_seed_partition("final")[: A.get("n_seeds", 10)]
    pols, v2sha = policies_under_test()
    pols = {k: v for k, v in pols.items() if k in A.get("labels", pols)}
    scen = A.get("uc3_scenarios", ["stationary", "gradual", "abrupt", "recurring", "bursty", "resource_constrained"])
    jobs = [(UC3, lab, pol, ov, sc, sd, A.get("windows", 168), 168) for sc in scen for sd in seeds for lab, (pol, ov) in pols.items()]
    uc1_labels = A.get("uc1_labels", ["B1_static", "B5_threshold", "P_idlm-v1", "P_idlm-v2"])
    jobs += [(UC1, lab, *pols[lab], sc, sd, A.get("uc1_windows", 36), 0)
             for sc in A.get("uc1_scenarios", ["stationary", "abrupt"]) for sd in seeds[: A.get("uc1_n_seeds", 3)]
             for lab in uc1_labels if lab in pols]
    S, D, W = _parallel(run, jobs, A.get("stacks", 2), cpu_limit=A.get("constrained_cpus", 0.05))
    g = S.groupby(["service", "scenario", "label"])[["svr", "svr_any", "trainings", "model_updates"]].mean().round(3)
    return S, {"runs": len(S), "final_seeds": seeds, "idlm_v2_frozen_sha256": v2sha,
               "table": g.to_dict(orient="index").__repr__()[:2500]}


def ablations(run, P):
    from experiments.adaptation import ABLATIONS
    A = C(P).get("ablations", {})
    seeds = load_seed_partition("final")[: A.get("n_seeds", 5)]
    jobs = [(UC3, name, pol, ov, sc, sd, A.get("windows", 168), 168) for name, (pol, ov) in ABLATIONS.items()
            for sc in A.get("scenarios", ["abrupt", "recurring"]) for sd in seeds]
    fz = frozen_v2()
    if fz:   # v2 component ablations: predictive trigger only / urgent rollout only
        jobs += [(UC3, "A_v2_no_predictive", fz[0], fz[1] | {"predictive_trigger": False}, sc, sd, A.get("windows", 168), 168)
                 for sc in A.get("scenarios", ["abrupt", "recurring"]) + ["gradual"] for sd in seeds]
        jobs += [(UC3, "A_v2_no_urgent_rollout", fz[0], fz[1] | {"urgent_rollout": None}, sc, sd, A.get("windows", 168), 168)
                 for sc in A.get("scenarios", ["abrupt", "recurring"]) + ["gradual"] for sd in seeds]
    S, D, W = _parallel(run, jobs, A.get("stacks", 2))
    return S, {"runs": len(S), "table": S.groupby(["label", "scenario"])[["svr", "trainings"]].mean().round(3)
               .to_dict(orient="index").__repr__()[:2000],
               "_notes": "Reference runs (P_idlm-v1, P_idlm-v2) are taken from E06 with identical final seeds."}


def _parallel(run, jobs, n_stacks, cpu_limit=0.05):
    stacks = [fresh(f"nwdaf-{chr(97 + i)}", env={"MGMT_PORT": 8444 + i}) for i in range(n_stacks)]
    Sx, Dx, Wx, lock = [], [], [], threading.Lock()
    queue = list(enumerate(jobs))
    t0 = time.time()

    def worker(st):
        while True:
            with lock:
                if not queue:
                    return
                i, j = queue.pop(0)
            svc, lab, pol, ov, sc, sd, n, h = j
            recovered = []
            for attempt in range(2):
                try:
                    s, df, dec = op_run(st, svc, lab, pol, ov, sc, sd, n, h,
                                        cpu_limit=cpu_limit if sc == "resource_constrained" else None)
                    s["attempt"], s["stack_recovered"] = attempt + 1, ";".join(recovered)
                    break
                except Exception as e:  # noqa: BLE001  (recorded; one retry after restoring stopped containers)
                    s, df, dec = {"service": svc, "label": lab, "scenario": sc, "seed": sd, "error": repr(e)[:300]}, None, None
                    states = json.loads(sh(["docker", "inspect", *sh(["docker", "ps", "-aq", "--filter",
                                       f"label=com.docker.compose.project={st.project}"]).stdout.split()]).stdout)
                    dead = [f"{c['Name']}:{c['State']['Status']}:oom={c['State']['OOMKilled']}" for c in states
                            if c["State"]["Status"] != "running"]
                    if dead:
                        recovered += dead
                        st.compose("up", "-d", "--wait", timeout=600)
            with lock:
                Sx.append(s | {"stack": st.project})
                if df is not None:
                    Wx.append(df.assign(seed=sd)); Dx.append(dec)
                done = len(Sx)
            print(f"  [{done}/{len(jobs)} {time.time() - t0:5.0f}s] {svc[:4]} {lab:22s} {sc:20s} seed={sd} "
                  f"svr={s.get('svr', float('nan')):.3f} trainings={s.get('trainings')} {s.get('error', '')}", flush=True)

    with ThreadPoolExecutor(n_stacks) as ex:
        list(ex.map(worker, stacks))
    for st in stacks:
        st.evidence(run.dir / "docker" / st.project)
        st.down()
    S = pd.DataFrame(Sx)
    run.save_df("runs.csv", S)
    run.save_df("windows", pd.concat(Wx, ignore_index=True))
    run.save_df("decisions", pd.concat([d for d in Dx if d is not None and len(d)], ignore_index=True))
    if "error" in S and S.error.notna().any():
        raise RuntimeError(f"{int(S.error.notna().sum())} run(s) failed: {S[S.error.notna()].error.iloc[0]}")
    return S, Dx, Wx


# =================================================================================================== E01 conformance
def conformance(run, P):
    """Protocol conformance against the deployed endpoint (network-observable properties). Store-internal
    transition checks remain L1 evidence (unit level)."""
    import ssl
    import tempfile
    from pathlib import Path

    import httpx
    import jwt

    from dee.runtime import DEE, LoadError
    from dee.session import ConsumerSession
    from experiments.cluster import SECRETS
    from nwdaf.common import load_config, make_intent

    st = fresh()
    cfg = load_config()
    rows = []

    def case(name, prop, expected, observed, ok):
        rows.append({"case": name, "property": prop, "expected": str(expected), "observed": str(observed)[:300], "pass": bool(ok)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)

    secret = (SECRETS / "client_secret").read_text().strip()
    c = st.mgmt()

    def tok(cid, scope="nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep"):
        return c.post("/oauth2/token", json={"client_id": cid, "client_secret": secret, "scope": scope}).json()["access_token"]

    def H(cid, scope="nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep"):
        return {"Authorization": f"Bearer {tok(cid, scope)}"}

    def state():
        return st.admin("GET", "/admin/state")

    def wait(rid, cid, t=300):
        t0 = time.time()
        while time.time() - t0 < t:
            s = c.get(f"/mtcp/requests/{rid}", headers=H(cid)).json()["state"]
            if s in ("PUBLISHED", "REUSED", "REJECTED", "FAILED"):
                return s
            time.sleep(0.1)
        return "TIMEOUT"

    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": 1})
    # --- transport security
    r = c.get("/health")
    case("HTTP/2 negotiated via ALPN", "Transport", "HTTP/2", r.http_version, r.http_version == "HTTP/2")
    nocert = ssl.create_default_context(cafile=str(SECRETS / "ca.crt"))
    try:
        httpx.get(st.base + "/health", verify=nocert, trust_env=False); obs = "accepted"
    except (httpx.HTTPError, ssl.SSLError) as e:
        obs = type(e).__name__
    case("TLS without client certificate", "mTLS", "rejected", obs, obs != "accepted")
    # --- valid lifecycle through a consumer session (runner acts as consumer upf-1)
    sess = ConsumerSession(c, tok("upf-1"), cfg, UC3, "upf-1", "stationary", 1, 4, 168)
    adm = sess.admit("k1")
    s0 = state()
    act = [d for d in s0["deployments"] if d["consumer_id"] == "upf-1" and d["state"] == "ACTIVE"]
    case("valid lifecycle request", "L1 EventualPublication", "PUBLISHED + ACTIVE + MEP load", (adm["job_state"], len(act), adm["model_uri"]),
         adm["job_state"] == "PUBLISHED" and len(act) == 1 and adm["model_uri"] == act[0]["model_uri"])
    uri = act[0]["model_uri"]
    it = sess.intent
    # duplicates
    res = []
    th = [threading.Thread(target=lambda: res.append(c.post("/mtcp/requests", json=it, headers=H("upf-1") | {"Idempotency-Key": "dup"}).json()))
          for _ in range(5)]
    [t.start() for t in th]; [t.join() for t in th]
    rid = {x.get("request_id") for x in res}
    wait(next(iter(rid)), "upf-1")
    n_art = sum(1 for a in state()["artifacts"])
    case("5 concurrent duplicate requests (HTTP/2 streams)", "S1 ExactlyOncePublication", "1 job, 1 creation",
         (len(rid), sum(bool(x.get("created")) for x in res), n_art), len(rid) == 1 and sum(bool(x.get("created")) for x in res) == 1)
    r2 = c.post("/mtcp/requests", json=it, headers=H("upf-1") | {"Idempotency-Key": "k1"}).json()
    case("replayed completed request", "S1 ExactlyOncePublication", "same request_id, created=False", r2,
         r2["request_id"] == sess.request_id and not r2["created"])
    for nm, bad, key in (("invalid task", dict(it, task="clustering"), "b1"), ("unknown constraint", dict(it, constraints={"max_banana": 1}), "b2")):
        r3 = c.post("/mtcp/requests", json=bad, headers=H("upf-1") | {"Idempotency-Key": key})
        case(nm, "TypeOK", 400, r3.status_code, r3.status_code == 400)
    r3 = c.post("/mtcp/requests", json=it, headers=H("upf-1"))
    case("missing Idempotency-Key", "Idempotency", 400, r3.status_code, r3.status_code == 400)
    un = dict(it, constraints={"max_mae": -1.0}, intent_id="intent-unsat")
    r3 = c.post("/mtcp/requests", json=un, headers=H("upf-1") | {"Idempotency-Key": "u1"})
    case("unsatisfiable intent", "Terminal rejection", "REJECTED", wait(r3.json()["request_id"], "upf-1"),
         wait(r3.json()["request_id"], "upf-1") == "REJECTED")
    # --- authorization
    r4 = c.post("/mtcp/requests", json=it, headers={"Idempotency-Key": "a1"})
    case("no token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    r4 = c.post("/mtcp/requests", json=it, headers=H("upf-1", "nnwdaf-aiaas-mep") | {"Idempotency-Key": "a2"})
    case("wrong scope", "AuthorizedOnly", 403, r4.status_code, r4.status_code == 403)
    r4 = c.post("/mtcp/requests", json=it, headers=H("smf-9") | {"Idempotency-Key": "a3"})
    case("subject/consumer mismatch", "AuthorizedOnly", 403, r4.status_code, r4.status_code == 403)
    iss = cfg["framework"]["auth"]["issuer"]
    exp = jwt.encode({"sub": "upf-1", "scope": "nnwdaf-aiaas-mtcp", "iss": iss, "exp": int(time.time()) - 5},
                     (SECRETS / "jwt_secret").read_text().strip(), algorithm="HS256")
    r4 = c.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {exp}", "Idempotency-Key": "a4"})
    case("expired token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    forged = jwt.encode({"sub": "upf-1", "scope": "nnwdaf-aiaas-mtcp", "iss": iss, "exp": int(time.time()) + 60},
                        "attacker-secret", algorithm="HS256")
    r4 = c.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {forged}", "Idempotency-Key": "a5"})
    case("forged token", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    r4 = c.post("/oauth2/token", json={"client_id": "upf-1", "client_secret": "guess", "scope": "nnwdaf-aiaas-mtcp"})
    case("token request with wrong client secret", "AuthorizedOnly", 401, r4.status_code, r4.status_code == 401)
    r4 = c.post("/mep/reports", json={"reports": [{"consumer_id": "smf-9", "kind": "runtime", "window_id": 1, "model_uri": uri}]},
                headers=H("upf-1"))
    case("report on behalf of another consumer", "FeedbackAttribution", 403, r4.status_code, r4.status_code == 403)
    # --- MEP feedback
    X, y = sess.get_window(0)
    sess.dee.process_window(0, X); sess.dee.ground_truth(0, y)
    batch = list(sess.dee.outbox); sess.dee.outbox.clear()
    r5 = c.post("/mep/reports", json={"reports": batch}, headers=H("upf-1")).json()
    r6 = c.post("/mep/reports", json={"reports": batch}, headers=H("upf-1")).json()
    case("duplicate MEP-Report batch", "FeedbackDedup", "second batch all duplicates", (r5, r6),
         r6["accepted"] == 0 and r6["duplicates"] == r5["accepted"] + r5["duplicates"])
    r7 = c.post("/mep/reports", json={"reports": [{"consumer_id": "upf-1", "service": UC3, "kind": "runtime", "window_id": 9,
                                                    "model_uri": "nwdaf://mrv/ghost/v9"}]}, headers=H("upf-1")).json()
    case("report for unknown model version", "FeedbackAttribution", "rejected", r7, r7["rejected"] == 1)
    r8 = c.post("/mep/reports", json={"reports": [{}] * 600}, headers=H("upf-1"))
    case("oversized report batch", "Bounded resources", 413, r8.status_code, r8.status_code == 413)
    r9 = c.post("/mep/requests", json={"consumer_id": "upf-2", "service": UC3}, headers=H("upf-2"))
    case("MEP-Request without admitted intent", "AuthorizedActivation", 404, (r9.status_code, r9.json().get("cause")), r9.status_code == 404)
    sm = c.post("/mep/requests", json={"consumer_id": "upf-1", "service": UC3}, headers=H("upf-1")).json()
    tampered = {"manifest": dict(sm["manifest"], threshold=0.01), "signature": sm["signature"], "public_key": sm["public_key"]}
    try:
        sess.dee.fetch_and_verify(tampered); res_t = "loaded"
    except LoadError as e:
        res_t = e.reason
    case("tampered manifest metadata", "AuthorizedActivation", "signature", res_t, res_t == "signature")
    # --- decommission
    adm_h = {"Authorization": f"Bearer {st.admin_token()}"}
    rD = c.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1}, headers=adm_h)
    case("decommission last model in use (no force)", "DeadlockFreedom guard", 409, rD.status_code, rD.status_code == 409)
    c.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1, "force": True}, headers=adm_h)
    ra = c.get(f"/mep/artifacts/{sm['manifest']['sha256']}", headers=H("upf-1"))
    case("artifact retrieval after decommission", "S2 NoStaleLoad", 410, ra.status_code, ra.status_code == 410)
    rD2 = c.post("/mtcp/models/load_prediction.upf-1/decommission", json={"version": 1, "force": True}, headers=adm_h)
    case("decommission twice", "ValidTransitions", 409, rD2.status_code, rD2.status_code == 409)
    # --- corrupted artifact in the repository container -> integrity failure at a DEE -> quarantine
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": 2})
    s2 = ConsumerSession(c, tok("upf-3"), cfg, UC3, "upf-3", "stationary", 2, 4, 168)
    s2.intent["intent_id"] = "intent-upf3"
    r = c.post("/daaas/windows", json={"consumer_id": "upf-3", "service": UC3, "windows": []}, headers=H("upf-3"))
    s2.deliver([(w, *s2.wins[w]) for w in range(-166, 0)])
    rq = c.post("/mtcp/requests", json=s2.intent, headers=H("upf-3") | {"Idempotency-Key": "q"}).json()
    wait(rq["request_id"], "upf-3")
    a3 = [a for a in state()["artifacts"] if "upf-3" in a["model_uri"]][0]
    sh(["docker", "exec", st.cid("nwdaf-aiaas"), "python", "-c",
        f"p='/data/artifacts/{a3['sha256']}.onnx';b=bytearray(open(p,'rb').read());b[len(b)//2]^=0xFF;open(p,'wb').write(b)"])
    try:
        s2.dee.start()
    except Exception:  # noqa: BLE001
        pass
    s2.dee.flush()
    a3b = [a for a in state()["artifacts"] if a["model_uri"] == a3["model_uri"]][0]
    ra = c.get(f"/mep/artifacts/{a3['sha256']}", headers=H("upf-3"))
    case("corrupted artifact (docker exec) -> quarantine", "S2' NoQuarantinedLoad", "QUARANTINED, 410, not loaded",
         (a3b["state"], ra.status_code, s2.dee.active), a3b["state"] == "QUARANTINED" and ra.status_code == 410 and s2.dee.active is None)
    # --- concurrent independent consumers over separate HTTP/2 connections
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": 3})
    out = {}

    def consumer(i):
        with st.mgmt() as ci:
            t = ci.post("/oauth2/token", json={"client_id": f"upf-c{i}", "client_secret": secret,
                                                "scope": "nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep"}).json()["access_token"]
            s = ConsumerSession(ci, t, cfg, UC3, f"upf-c{i}", "stationary", 10 + i, 2, 168)
            out[i] = s.admit("c")["job_state"]
    th = [threading.Thread(target=consumer, args=(i,)) for i in range(4)]
    [t.start() for t in th]; [t.join() for t in th]
    case("4 concurrent consumers, separate connections", "ProgressForEachNF", "all terminal PUBLISHED/REUSED", out,
         len(out) == 4 and all(v in ("PUBLISHED", "REUSED") for v in out.values()))
    before = state()
    sh(["docker", "restart", st.cid("nwdaf-aiaas")])
    for _ in range(120):
        try:
            if st.mgmt().get("/health").status_code == 200:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    c = st.mgmt()
    after = state()
    case("management container restart recovers lifecycle state", "Persistence", "jobs/artifacts/deployments preserved",
         [(len(before[k]), len(after[k])) for k in ("jobs", "artifacts", "deployments")],
         all(len(before[k]) == len(after[k]) for k in ("jobs", "artifacts", "deployments")))
    st.evidence(run.dir / "docker")
    df = pd.DataFrame(rows)
    run.save_df("cases.csv", df)
    return df, {"cases": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()),
                "failed_cases": df[~df["pass"]].case.tolist(),
                "_notes": "Internal state-machine transition refusals are verified at L1 (unit/E01-functional) and by TLC."}


# =================================================================================================== E02 heterogeneous lifecycle
def lifecycle(run, P):
    L = C(P).get("lifecycle", {})
    nfs = L.get("extra_nfs", ["amf", "smf", "nrf"])
    extra = {f"dee-{nf}-1": (f"{nf}-1", UC1) for nf in nfs}
    st = fresh(extra_dees=extra)
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": 3001})
    consumers = [("dee-upf-1", UC3, "stationary", {}), ("dee-ocu-1", UC1, "stationary", {})] + \
                [(f"dee-{nf}-1", UC1, f"nf:{nf}", {"intent_overrides": {"training": {"nfs": [nf]}}}) for nf in nfs]
    rows = []

    def one(svc, service, scen, extra_body):
        t0 = time.time()
        with st.agent(svc) as a:
            adm = a.post("/setup", json={"scenario": scen, "seed": 3001, "n_windows": L.get("windows", 6),
                                          "history": 168 if service == UC3 else 0} | extra_body).json()
            wins = a.post("/run", json={"start": 0, "stop": L.get("windows", 6)}).json()
            b = a.post("/bench", json={"n": 200}).json(); b.pop("raw_ms", None)
        return {"dee": svc, "service": service, "scenario": scen, "job_state": adm.get("job_state"),
                "time_to_model_s": adm.get("time_to_model_s"), "model_uri": adm.get("model_uri"),
                "http_version": adm.get("http_version"), "windows": len(wins),
                "svr": float(np.mean([w["sla_violation"] for w in wins])), "p95_infer_ms": b.get("p95_ms"),
                "model_memory_mb": b.get("memory_mb"), "wall_s": time.time() - t0,
                "domain": "Core (emulated UPF consumer)" if service == UC3 else "RAN/edge (emulated consumer of NF traces)"}
    with ThreadPoolExecutor(len(consumers)) as ex:           # concurrent admissions (heterogeneous)
        rows = list(ex.map(lambda x: one(*x), consumers))
    state = st.admin("GET", "/admin/state")
    sizes = {a["model_uri"]: a["size"] for a in state["artifacts"]}
    for r in rows:
        r["artifact_bytes"] = sizes.get(r["model_uri"])
    stats = sh(["docker", "stats", "--no-stream", "--format", "{{json .}}"]).stdout.splitlines()
    run.save_text("docker_stats.jsonl", "\n".join(stats))
    st.evidence(run.dir / "docker"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("consumers.csv", df)
    return df, {"consumers": len(df), "all_published": bool(df.job_state.isin(["PUBLISHED", "REUSED"]).all()),
                "time_to_model_s": df.set_index("dee").time_to_model_s.round(2).to_dict(),
                "artifact_bytes": df.set_index("dee").artifact_bytes.to_dict(),
                "_notes": "E10 (multi-domain) is EMULATED: Core/RAN domains are consumer roles in containers, not NFs."}


# =================================================================================================== E03/E11 placement
def placement(run, P):
    Pl = C(P).get("placement", {})
    n = Pl.get("requests", 2000)
    st = fresh()
    rows, raw = [], {}
    for service in (UC1, UC3):
        for prec in ("fp32", "int8"):
            st.admin("POST", "/admin/reset", json={"policy": "static", "seed": 3001})
            svc = DEE_OF[service]
            body = {"scenario": "stationary", "seed": 3001, "n_windows": 2, "history": 168 if service == UC3 else 0,
                    "intent_overrides": ({"training": {"nfs": ["upf"]}} if service == UC1 else {}) |
                                        {"execution_profile": {"precision": prec}}}
            try:
                with st.agent(svc) as a:
                    adm = a.post("/setup", json=body).json()
                    ex = a.post("/export_model").json()
            except RuntimeError as e:          # e.g. candidate rejected by MRV gates: an observed outcome, not a crash
                arts = st.admin("GET", "/admin/state")["artifacts"]
                rows.append({"service": service, "precision": prec, "placement": "not_deployable", "error": str(e)[-300:],
                             "mrv_outcome": json.dumps([{k: x.get(k) for k in ("state", "precision", "validation")} for x in arts])})
                continue
            if service == UC1:
                st.compose("--profile", "placement", "up", "-d", "--wait", "--force-recreate", "infer-sidecar", "infer-remote", timeout=600)
            for rep in range(Pl.get("repetitions", 3)):
                with st.agent(svc) as a:
                    res = {"in_process": a.post("/bench", json={"n": n}).json()}
                    if service == UC1:
                        res["sidecar"] = a.post("/bench_service", json={"n": n, "url": "http://localhost:9100"}).json()
                        res["remote"] = a.post("/bench_service", json={"n": n, "url": "http://infer-remote:9100"}).json()
                for pl, r in res.items():
                    raw[f"{service}/{prec}/{pl}/{rep}"] = r.pop("raw_ms", [])
                    rows.append({"service": service, "precision": prec, "placement": pl, "rep": rep, "model_uri": ex["model_uri"],
                                 "artifact_sha256": ex["sha256"], **{k: v for k, v in r.items() if k != "model_uri"}})
    st.evidence(run.dir / "docker"); st.down()
    run.save_text("raw_latency_ms.json", json.dumps(raw))
    df = pd.DataFrame(rows)
    run.save_df("latency.csv", df)
    g = df.groupby(["service", "precision", "placement"])[["p50_ms", "p95_ms"]].median().round(4)
    return df, {"table": g.to_dict(orient="index").__repr__()[:1500],
                "_notes": "Sidecar = separate container sharing the DEE network namespace (localhost HTTP/1.1); remote = "
                          "separate container over the bridge network. Same ONNX artifact (sha256 recorded) in all placements."}


# =================================================================================================== E04 overhead
def overhead(run, P):
    O = C(P).get("overhead", {})
    st = fresh()
    st.admin("POST", "/admin/reset", json={"policy": "static", "seed": 3001})
    mg = st.cid("nwdaf-aiaas")
    with st.agent("dee-upf-1") as a:
        a.post("/setup", json={"scenario": "stationary", "seed": 3001, "n_windows": 2, "history": 168}).raise_for_status()
    c0, t0 = cgroup_cpu_seconds(mg), time.time(); time.sleep(O.get("idle_s", 20))
    idle = (cgroup_cpu_seconds(mg) - c0) / (time.time() - t0)
    rows, w0 = [], 10 ** 6
    with st.agent("dee-upf-1") as a:
        floor = a.post("/bench_health", json={"n": O.get("n", 300)}).json(); floor.pop("raw_ms")
        for extra in O.get("extra_values", [0, 100]):
            for batch in O.get("batches", [1, 10, 50]):
                c0 = cgroup_cpu_seconds(mg)
                r = a.post("/bench_reports", json={"n": O.get("n", 300), "batch": batch, "extra": extra, "w0": w0}).json()
                cpu = cgroup_cpu_seconds(mg) - c0
                w0 += (O.get("n", 300) + 20) * batch
                d = pd.DataFrame(r)
                rows.append({"batch": batch, "extra_values": extra, "requests": len(d), "bytes_per_request": d.bytes.mean(),
                             "rtt_p50_ms": d.rtt_ms.median(), "rtt_p95_ms": d.rtt_ms.quantile(.95),
                             "http_version": d.http_version.iloc[0],
                             **{f"{k}_median_ms": d[k].median() for k in d.columns if k.startswith("st_")},
                             "client_encode_ms": d.client_encode_ms.median(),
                             "transport_and_queueing_ms": (d.rtt_ms - d.st_handler).median(),
                             "container_cpu_ms_per_request": cpu * 1e3 / max(len(d) + 20, 1),
                             "container_cpu_ms_per_report": cpu * 1e3 / max((len(d) + 20) * batch, 1)})
                run.save_df(f"requests_b{batch}_x{extra}.csv", d)
    st.evidence(run.dir / "docker"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("decomposition.csv", df)
    return df, {"idle_mgmt_cores": idle, "transport_floor_p50_ms": floor["p50_ms"],
                "cpu_ms_per_report": df.set_index(["batch", "extra_values"]).container_cpu_ms_per_report.round(4).to_dict().__repr__(),
                "_notes": "CPU from the management container's cgroup (all threads, incl. TLS and HTTP/2 framing); "
                          "Server-Timing from inside the handler; transport+queueing = client RTT - handler time."}


# =================================================================================================== E07 distributed faults
def faults(run, P):
    F = C(P).get("faults", {})
    seeds = load_seed_partition("final")[: F.get("n_seeds", 3)]
    n = F.get("windows", 120)
    st = fresh()
    rows = []
    kinds = F.get("kinds", ["none", "mgmt_restart", "mgmt_kill", "dee_partition", "dee_kill", "loss_0.05", "loss_0.10"])
    for seed in seeds:
        for kind in kinds:
            rows.append(_fault_run(st, kind, seed, n, F.get("at", 60), F.get("outage_windows", 8)) | {"seed": seed})
            print(f"  E07 {kind:15s} seed={seed} svr={rows[-1].get('svr', float('nan')):.3f} served={rows[-1].get('served_fraction')} "
                  f"lost={rows[-1].get('reports_dropped')} {rows[-1].get('error', '')}", flush=True)
    rows.append(_corruption_run(st, seeds[0]))
    st.evidence(run.dir / "docker"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("faults.csv", df)
    return df, {"table": df.groupby("fault")[["svr", "served_fraction", "reports_dropped"]].mean().round(4)
                .to_dict(orient="index").__repr__()[:2000]}


def _wait_mgmt(st, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if st.mgmt().get("/health").status_code == 200:
                return time.time() - t
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.25)
    raise TimeoutError("management not reachable")


def _fault_run(st, kind, seed, n, at, outage):
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": seed})
    faults = {"loss": float(kind.split("_")[1])} if kind.startswith("loss") else None
    rows, ev = [], {"fault": kind}
    dee = st.cid("dee-upf-1")
    try:
        with st.agent("dee-upf-1") as a:
            a.post("/setup", json={"scenario": "abrupt", "seed": seed, "n_windows": n, "history": 168, "faults": faults}).raise_for_status()
            rows += a.post("/run", json={"start": 0, "stop": at}).json()
            t_f = time.time()
            if kind == "mgmt_restart":
                sh(["docker", "restart", st.cid("nwdaf-aiaas")])
            elif kind == "mgmt_kill":
                mg = st.cid("nwdaf-aiaas")          # resolve before the kill: a killed container is not 'running'
                sh(["docker", "kill", "-s", "KILL", mg]); sh(["docker", "start", mg])
            elif kind == "dee_partition":       # DEE loses the SBI network (management unreachable); runner keeps ctl
                net = f"{st.project}_sbi"
                sh(["docker", "network", "disconnect", net, dee])
                rows += a.post("/run", json={"start": at, "stop": at + outage}).json()       # DEE operates disconnected
                ev["outbox_during_partition"] = a.get("/stats").json()["outbox"]
                sh(["docker", "network", "connect", "--alias", "dee-upf-1", net, dee])
                ev["partition_s"] = time.time() - t_f
            if kind.startswith("mgmt"):
                ev["mgmt_unavailable_s"] = (time.time() - t_f) + _wait_mgmt(st)
        if kind == "dee_kill":
            sh(["docker", "kill", "-s", "KILL", dee]); sh(["docker", "start", dee])
            t1 = time.time()
            while sh(["docker", "inspect", "-f", "{{.State.Health.Status}}", dee]).stdout.strip() != "healthy":
                time.sleep(0.25)
            with st.agent("dee-upf-1") as a:      # state lost in the DEE: re-admission (idempotent / reuse)
                r = a.post("/setup", json={"scenario": "abrupt", "seed": seed, "n_windows": n, "history": 168}).json()
            ev |= {"dee_recovery_s": time.time() - t1, "readmission_state": r.get("job_state"), "readmitted_model": r.get("model_uri")}
            rows += [{"window": w, "served": False, "sla_violation": True} for w in range(at, at + 1)]   # window lost while down
        start = len(rows)
        with st.agent("dee-upf-1") as a:
            rows += a.post("/run", json={"start": len(rows) if kind != "dee_kill" else at + 1, "stop": n}).json()
            stats = a.get("/stats").json()
        df = pd.DataFrame(rows)
        state = st.admin("GET", "/admin/state")
        return ev | {"svr": float(df.sla_violation.mean()), "served_fraction": float(df.served.mean()),
                     "svr_after_fault": float(df.sla_violation.iloc[at:].mean()),
                     "reports_sent": stats["dee"].get("reports_sent"), "reports_dropped": stats["dee"].get("reports_dropped"),
                     "delivery_failures": stats["dee"].get("delivery_failures"), "outbox_end": stats["outbox"],
                     "daaas_backlog_end": stats.get("daaas_backlog"), "daaas_dropped": stats.get("daaas_dropped"),
                     "faults_injected": stats.get("faults"), "artifacts": len(state["artifacts"]),
                     "trainings": len(state["timings"]), "fa_counters": state["fa"], "windows_after_fault": len(rows) - start}
    except Exception as e:  # noqa: BLE001
        return ev | {"error": repr(e)[:400]}


def _corruption_run(st, seed):
    """Corrupt the ACTIVE artifact in the repository volume (docker exec), restart the DEE: integrity check at load,
    MRV quarantine, fallback to a retained version (if any)."""
    ev = {"fault": "artifact_corruption", "seed": seed}
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "overrides": {"rollout": "direct"}, "seed": seed})
    with st.agent("dee-upf-1") as a:
        a.post("/setup", json={"scenario": "abrupt", "seed": seed, "n_windows": 120, "history": 168}).raise_for_status()
        a.post("/run", json={"start": 0, "stop": 100}).json()
    s0 = st.admin("GET", "/admin/state")
    act = [d for d in s0["deployments"] if d["state"] == "ACTIVE"][0]["model_uri"]
    sha = [a for a in s0["artifacts"] if a["model_uri"] == act][0]["sha256"]
    sh(["docker", "exec", st.cid("nwdaf-aiaas"), "python", "-c",
        f"p='/data/artifacts/{sha}.onnx';b=bytearray(open(p,'rb').read());b[len(b)//2]^=0xFF;open(p,'wb').write(b)"])
    dee = st.cid("dee-upf-1"); sh(["docker", "restart", dee])
    while sh(["docker", "inspect", "-f", "{{.State.Health.Status}}", dee]).stdout.strip() != "healthy":
        time.sleep(0.25)
    t = time.time()
    try:
        with st.agent("dee-upf-1") as a:
            r = a.post("/setup", json={"scenario": "abrupt", "seed": seed, "n_windows": 120, "history": 168}).json()
            rows = a.post("/run", json={"start": 100, "stop": 120}).json()
        s1 = st.admin("GET", "/admin/state")
        ev |= {"corrupted": act, "corrupted_state_after": [a["state"] for a in s1["artifacts"] if a["model_uri"] == act][0],
               "loaded_after": r.get("model_uri"), "readmission": r.get("job_state"), "recovery_s": time.time() - t,
               "served_fraction": float(np.mean([w["served"] for w in rows])), "svr": float(np.mean([w["sla_violation"] for w in rows]))}
    except Exception as e:  # noqa: BLE001
        s1 = st.admin("GET", "/admin/state")
        ev |= {"corrupted": act, "error": repr(e)[:300],
               "corrupted_state_after": [a["state"] for a in s1["artifacts"] if a["model_uri"] == act][0]}
    return ev


# =================================================================================================== E08 governance
def governance(run, P):
    """Rollout decision rules against fixtures of known quality: old 2-window canary (history), shadow, canary_v2
    (sequential paired non-inferiority). Truth: oracle relative MAE of candidate vs incumbent over the full observation
    horizon (all samples), acceptable iff <= 1 + delta. FRR/FAR estimated per design."""
    import onnxruntime as ort

    from experiments.cluster import SECRETS
    from nwdaf.common import load_config
    from use_cases import load_prediction as lp
    G = C(P).get(P.get("_governance_key", "governance"), {})
    seeds = load_seed_partition("final")[: G.get("n_seeds", 10)]
    gains = G.get("gains", [0.0, 0.03, 0.06, 0.15, 0.30])
    designs = G.get("designs", ["canary", "shadow", "canary_v2"])
    pre, horizon = G.get("pre_windows", 6), G.get("horizon", 16)
    delta = load_config()["controller"]["ni_margin"]
    st = fresh()
    secret = (SECRETS / "client_secret").read_text().strip()
    rows = []
    for seed in seeds:
        wins = lp.windows("stationary", pre + horizon, 168, seed)
        for gain in gains:
            for design in designs:
                st.admin("POST", "/admin/reset", json={"policy": "static", "seed": seed})
                with st.agent("dee-upf-1") as a:
                    a.post("/setup", json={"scenario": "stationary", "seed": seed, "n_windows": pre + horizon, "history": 168}).raise_for_status()
                    a.post("/run", json={"start": 0, "stop": pre})
                    fx = st.admin("POST", "/admin/fixture", json={"consumer_id": "upf-1", "service": UC3, "gain": gain, "mode": design})
                    dec, w_dec = None, None
                    if design == "direct":            # ungated direct activation: accepted at injection by construction
                        dec, w_dec, obs = "DEPLOY_MODEL", pre - 1, {"design": "direct"}
                    for w in range(pre, pre + horizon if design != "direct" else pre):
                        a.post("/run", json={"start": w, "stop": w + 1})
                        ds = [d for d in st.admin("GET", "/admin/state")["decisions"]
                              if d["action"] in ("DEPLOY_MODEL", "ROLLBACK_MODEL") and d["outcome"] == fx["model_uri"]]
                        if ds:
                            dec, w_dec = ds[0]["action"], w; obs = ds[0]["observations"]; break
                # oracle on all samples of the observation horizon
                with st.mgmt() as c:
                    t = c.post("/oauth2/token", json={"client_id": "upf-1", "client_secret": secret, "scope": "nnwdaf-aiaas-mep"}).json()["access_token"]
                    sm = st.admin("GET", "/admin/state")["artifacts"]
                    base_sha = [x["sha256"] for x in sm if x["model_uri"] == fx["base"]][0]
                    onx = {k: c.get(f"/mep/artifacts/{s}", headers={"Authorization": f"Bearer {t}"}).content
                           for k, s in (("inc", base_sha), ("cand", fx["sha256"]))}
                X = np.concatenate([wins[w][0] for w in range(pre, pre + horizon)]); y = np.concatenate([wins[w][1] for w in range(pre, pre + horizon)])
                mae = {}
                for k, b in onx.items():
                    if len(b) < 100:          # candidate may already be retired (410) -> rebuild offline from the base
                        from training.fixtures import with_gain
                        b = with_gain(onx["inc"], gain)
                    s_ = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
                    mae[k] = float(np.mean(np.abs(s_.run(None, {s_.get_inputs()[0].name: X})[0].reshape(-1) - y)))
                ratio = mae["cand"] / mae["inc"]
                rows.append({"seed": seed, "gain": gain, "design": design, "decision": dec or "UNDECIDED",
                             "windows_to_decision": (w_dec - pre + 1) if w_dec is not None else None,
                             "oracle_mae_ratio": ratio, "truth_acceptable": ratio <= 1 + delta, "observations": obs if dec else None})
                print(f"  E08 seed={seed} gain={gain:.2f} {design:9s} -> {dec} after {rows[-1]['windows_to_decision']} w; "
                      f"oracle ratio={ratio:.3f}", flush=True)
    st.evidence(run.dir / "docker"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("decisions.csv", df)
    out = {}
    for d, g in df.groupby("design"):
        acc = g.decision == "DEPLOY_MODEL"
        good, bad = g.truth_acceptable, ~g.truth_acceptable
        out[d] = {"FRR": float((~acc & good).sum() / max(good.sum(), 1)), "FAR": float((acc & bad).sum() / max(bad.sum(), 1)),
                  "n_good": int(good.sum()), "n_bad": int(bad.sum()), "undecided": int((g.decision == "UNDECIDED").sum()),
                  "median_windows_to_decision": float(g.windows_to_decision.median())}
    run.save_text("frr_far.json", json.dumps(out, indent=1))
    return df, {"frr_far": json.dumps(out), "delta": delta}


# =================================================================================================== E09 scalability
def scalability(run, P):
    S = C(P).get("scalability", {})
    st = fresh()
    st.admin("POST", "/admin/reset", json={"policy": "static", "seed": 3001})
    mg = st.cid("nwdaf-aiaas")
    hosts = ["dee-upf-1", "dee-ocu-1"]
    with st.agent("dee-upf-1") as a:
        a.post("/setup", json={"scenario": "stationary", "seed": 3001, "n_windows": 2, "history": 168}).raise_for_status()
    nmax = max(S.get("consumers", [1, 4, 16, 64, 128, 256]))
    adm = {}
    for i, h in enumerate(hosts):
        with st.agent(h) as a:
            adm[h] = a.post("/logical", json={"n": (nmax + 1) // 2, "prefix": f"lc{i}"}).json()
    rows = []
    c0, t0 = cgroup_cpu_seconds(mg), time.time(); time.sleep(10)
    idle = (cgroup_cpu_seconds(mg) - c0) / (time.time() - t0)
    w0 = 0
    for rep in range(S.get("repetitions", 3)):
        for hz in S.get("report_hz", [1, 10]):
            for n in S.get("consumers", [1, 4, 16, 64, 128, 256]):
                per = [n // 2 + n % 2, n // 2]
                dur = S.get("duration_s", 10)
                res = {}
                c0 = cgroup_cpu_seconds(mg)
                with ThreadPoolExecutor(2) as ex:
                    futs = {h: ex.submit(lambda h=h, k=k: st.agent(h).post("/load", json={"n": k, "hz": hz, "duration_s": dur, "w0": w0}).json())
                            for h, k in zip(hosts, per) if k}
                    res = {h: f.result() for h, f in futs.items()}
                cpu = cgroup_cpu_seconds(mg) - c0
                w0 += int(hz * dur * 2) + 10
                ok = sum(r["ok"] for r in res.values()); wall = max(r["wall_s"] for r in res.values())
                lat95 = max(r["lat_p95_ms"] or 0 for r in res.values())
                rows.append({"rep": rep, "consumers": n, "report_hz": hz, "offered_rps": n * hz, "achieved_rps": ok / wall,
                             "errors": sum(r["errors"] for r in res.values()), "mgmt_cpu_cores": cpu / wall,
                             "cpu_ms_per_report": cpu * 1e3 / max(ok, 1), "lat_p95_ms_max_host": lat95, "idle_cores": idle,
                             "dee_containers": len(res)})
                print(f"  E09 n={n:3d} hz={hz:3d} rep={rep} offered={n * hz:6d} achieved={ok / wall:7.1f} cpu={cpu / wall:.2f} "
                      f"p95={lat95:.1f}ms", flush=True)
    stats = sh(["docker", "stats", "--no-stream", "--format", "{{json .}}"]).stdout
    run.save_text("docker_stats.jsonl", stats)
    st.evidence(run.dir / "docker"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("throughput.csv", df)
    lin = df[df.achieved_rps >= 0.95 * df.offered_rps]
    c_rep, c_base = np.polyfit(lin.achieved_rps, lin.mgmt_cpu_cores, 1) if len(lin) >= 2 else (np.nan, np.nan)
    sat = df[df.achieved_rps < 0.95 * df.offered_rps]
    return df, {"fit_c_report_ms": c_rep * 1e3, "fit_C_base_cores": c_base, "idle_cores": idle,
                "saturation_offered_rps_min": float(sat.offered_rps.min()) if len(sat) else None,
                "max_achieved_rps": float(df.achieved_rps.max()), "logical_consumer_admission": json.dumps(adm),
                "_notes": "Logical consumers multiplexed over 2 DEE containers' HTTP/2+mTLS connections (distinct identities "
                          "and intents); not network functions. CPU = management container cgroup."}


def saturation(run, P):
    """E09B: attribution of the E09 saturation point. Offered load fixed above saturation; the management and
    load-host (DEE) CPU quotas are varied independently. Throughput that follows the load-host quota indicates a
    client-side bound; throughput that follows the management quota indicates a server-side bound."""
    S = C(P).get("saturation", {})
    rows = []
    for mg_cpus in S.get("mgmt_cpus", [0.5, 1.0, 2.0]):
        for dee_cpus in S.get("dee_cpus", [0.25, 0.5, 1.0]):
            st = fresh(env={"MGMT_CPUS": mg_cpus, "DEE_CPUS": dee_cpus})
            st.admin("POST", "/admin/reset", json={"policy": "static", "seed": 3001})
            mg = st.cid("nwdaf-aiaas")
            with st.agent("dee-upf-1") as a:
                a.post("/setup", json={"scenario": "stationary", "seed": 3001, "n_windows": 2, "history": 168})
            n, hz, dur = S.get("consumers", 128), S.get("report_hz", 10), S.get("duration_s", 10)
            for i, h in enumerate(("dee-upf-1", "dee-ocu-1")):
                with st.agent(h) as a:
                    a.post("/logical", json={"n": n // 2, "prefix": f"lc{i}"})
            w0 = 0
            for rep in range(S.get("repetitions", 3)):
                c0 = cgroup_cpu_seconds(mg)
                dc0 = {h: cgroup_cpu_seconds(st.cid(h)) for h in ("dee-upf-1", "dee-ocu-1")}
                with ThreadPoolExecutor(2) as ex:
                    futs = [ex.submit(lambda h=h: st.agent(h).post("/load", json={"n": n // 2, "hz": hz, "duration_s": dur, "w0": w0}).json())
                            for h in ("dee-upf-1", "dee-ocu-1")]
                    res = [f.result() for f in futs]
                wall = max(r["wall_s"] for r in res)
                ok = sum(r["ok"] for r in res)
                rows.append({"mgmt_cpus": mg_cpus, "dee_cpus": dee_cpus, "rep": rep, "offered_rps": n * hz, "achieved_rps": ok / wall,
                             "mgmt_cpu_cores": (cgroup_cpu_seconds(mg) - c0) / wall,
                             "load_host_cpu_cores_each": float(np.mean([(cgroup_cpu_seconds(st.cid(h)) - dc0[h]) / wall for h in dc0])),
                             "lat_p95_ms": max(r["lat_p95_ms"] or 0 for r in res), "errors": sum(r["errors"] for r in res)})
                w0 += int(hz * dur * 2) + 10
                print(f"  E09B mgmt={mg_cpus} dee={dee_cpus} rep={rep} achieved={rows[-1]['achieved_rps']:.0f} "
                      f"mgmt_cpu={rows[-1]['mgmt_cpu_cores']:.2f} host_cpu={rows[-1]['load_host_cpu_cores_each']:.2f}", flush=True)
            st.evidence(run.dir / "docker" / f"m{mg_cpus}_d{dee_cpus}"); st.down()
    df = pd.DataFrame(rows)
    run.save_df("saturation.csv", df)
    g = df.groupby(["mgmt_cpus", "dee_cpus"])[["achieved_rps", "mgmt_cpu_cores", "load_host_cpu_cores_each"]].mean().round(2)
    return df, {"table": g.to_dict(orient="index").__repr__()[:2000],
                "_notes": "Host has 2 vCPUs: quota combinations whose sum exceeds 2 contend for physical CPU."}


def governance_margin(run, P):
    """E08B (supplementary, added after observing that gain >= 0.03 exceeds the 10% margin): fixtures near the
    non-inferiority margin. Decision rules and their parameters are unchanged."""
    return governance(run, P | {"_governance_key": "governance_margin"})
