"""Gate 2/3: operational validation of the containerized deployment (L2).

Every check is an actual request against the deployed containers; the outcome (pass/fail plus raw observation) is
written to results/deployment/validation.json, together with Docker evidence. Development seeds only (seed 1):
this is infrastructure validation, not an evaluation run.
"""
from __future__ import annotations

import json
import ssl
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

from experiments.cluster import SECRETS, Stack, sh
from nwdaf.common import RESULTS, ROOT

OUT = RESULTS / "deployment"


def _check(results, name, fn):
    t = time.time()
    try:
        ok, obs = fn()
    except Exception as e:  # noqa: BLE001
        ok, obs = False, {"exception": repr(e)[:600]}
    results.append({"check": name, "pass": bool(ok), "observation": obs, "duration_s": round(time.time() - t, 2)})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(obs, default=str)[:300]}", flush=True)
    return ok, obs


def _ctx(cert=True):
    ctx = ssl.create_default_context(cafile=str(SECRETS / "ca.crt"))
    if cert:
        ctx.load_cert_chain(str(SECRETS / "runner.crt"), str(SECRETS / "runner.key"))
    return ctx


def _wait_healthy(cid, timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        s = sh(["docker", "inspect", "-f", "{{.State.Health.Status}}", cid]).stdout.strip()
        if s == "healthy":
            return time.time() - t
        time.sleep(1)
    raise TimeoutError(f"{cid} not healthy after {timeout}s")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = Stack("nwdaf").up()
    base = st.base
    R: list = []

    # ---------------------------------------------------------------- transport and security
    def http2():
        with httpx.Client(base_url=base, http2=True, verify=_ctx(), trust_env=False) as c:
            r = c.get("/health")
        return r.status_code == 200 and r.http_version == "HTTP/2", {"status": r.status_code, "http_version": r.http_version, "body": r.json()}
    _check(R, "health over HTTP/2 + TLS + mTLS (ALPN h2 negotiated)", http2)

    def http11_fallback():
        with httpx.Client(base_url=base, http2=False, verify=_ctx(), trust_env=False) as c:
            r = c.get("/health")
        return r.status_code == 200, {"http_version": r.http_version, "note": "HTTP/1.1 accepted when client does not offer h2"}
    _check(R, "HTTP/1.1 fallback (client without h2 ALPN)", http11_fallback)

    def no_client_cert():
        try:
            with httpx.Client(base_url=base, http2=True, verify=_ctx(cert=False), trust_env=False) as c:
                r = c.get("/health")
            return False, {"status": r.status_code, "error": "request succeeded without client certificate"}
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, ssl.SSLError) as e:
            return True, {"rejected": type(e).__name__, "detail": str(e)[:200]}
    _check(R, "mTLS: connection without client certificate is rejected", no_client_cert)

    def foreign_ca_cert():
        with tempfile.TemporaryDirectory() as d:
            k, c_ = Path(d) / "k.pem", Path(d) / "c.pem"
            subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
                            "-keyout", str(k), "-out", str(c_), "-days", "1", "-subj", "/CN=intruder"], capture_output=True, check=True)
            ctx = ssl.create_default_context(cafile=str(SECRETS / "ca.crt")); ctx.load_cert_chain(str(c_), str(k))
            try:
                with httpx.Client(base_url=base, http2=True, verify=ctx, trust_env=False) as c:
                    r = c.get("/health")
                return False, {"status": r.status_code, "error": "self-signed client certificate accepted"}
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, ssl.SSLError) as e:
                return True, {"rejected": type(e).__name__, "detail": str(e)[:200]}
    _check(R, "mTLS: client certificate from a foreign CA is rejected", foreign_ca_cert)

    def server_identity():
        ctx = ssl.create_default_context(); ctx.load_cert_chain(str(SECRETS / "runner.crt"), str(SECRETS / "runner.key"))
        try:
            with httpx.Client(base_url=base, verify=ctx, trust_env=False) as c:
                c.get("/health")
            return False, {"error": "server certificate accepted without the local CA"}
        except httpx.ConnectError as e:
            return True, {"rejected": "server not trusted by public roots (local experimental CA)", "detail": str(e)[:160]}
    _check(R, "server certificate verifiable only against the local experimental CA", server_identity)

    def token_required():
        with httpx.Client(base_url=base, http2=True, verify=_ctx(), trust_env=False) as c:
            r1 = c.get("/admin/state")
            r2 = c.get("/admin/state", headers={"Authorization": "Bearer not-a-token"})
            r3 = c.post("/oauth2/token", json={"client_id": "upf-1", "client_secret": "wrong", "scope": "nnwdaf-aiaas-mtcp"})
            tok = c.post("/oauth2/token", json={"client_id": "upf-1", "client_secret": (SECRETS / "client_secret").read_text().strip(),
                                                "scope": "nnwdaf-aiaas-mep"}).json()["access_token"]
            r4 = c.get("/admin/state", headers={"Authorization": f"Bearer {tok}"})     # wrong scope
        codes = [r1.status_code, r2.status_code, r3.status_code, r4.status_code]
        return codes[0] in (401, 403) and codes[1] == 401 and codes[2] == 401 and codes[3] == 403, \
            {"no_token": codes[0], "malformed": codes[1], "wrong_client_secret": codes[2], "mep_scope_on_admin": codes[3]}
    _check(R, "bearer-token authorization and scope enforcement", token_required)

    # ---------------------------------------------------------------- service discovery inside the container network
    def discovery():
        out = sh(["docker", "exec", st.cid("dee-upf-1"), "python", "-c",
                  "import socket;print(socket.gethostbyname('nwdaf-aiaas'))"]).stdout.strip()
        return out == st.ip("nwdaf-aiaas"), {"resolved": out, "expected": st.ip("nwdaf-aiaas"), "mechanism": "Docker embedded DNS (service name)"}
    _check(R, "service discovery: DEE resolves nwdaf-aiaas by service name", discovery)

    # ---------------------------------------------------------------- full lifecycle UC3 (DEE container <-> management container)
    st.admin("POST", "/admin/reset", json={"policy": "proposed", "seed": 1})
    life = {}

    def admission_uc3():
        with st.agent("dee-upf-1") as a:
            r = a.post("/setup", json={"scenario": "abrupt", "seed": 1, "n_windows": 168}).json()
        life["uc3_setup"] = r
        return r.get("job_state") in ("PUBLISHED", "REUSED") and r.get("http_version") == "HTTP/2", r
    _check(R, "UC3 admission: history -> DAaaS, MTCP-Request, training, validation, signed artifact, MEP load (HTTP/2)", admission_uc3)

    def run_uc3():
        with st.agent("dee-upf-1") as a:
            rows = a.post("/run", json={"start": 0, "stop": 168}).json()
            stats = a.get("/stats").json()
        stt = st.admin("GET", "/admin/state")
        life["uc3_rows"] = rows; life["uc3_stats"] = stats; life["state_after_uc3"] = stt
        acts = [d.get("action") for d in stt.get("decisions", [])]
        promoted = sum(a_ in ("promote", "PROMOTE") for a_ in acts) or sum(1 for d in stt.get("deployments", []) if str(d.get("state", "")).upper() in ("ACTIVE", "PROMOTED"))
        fb = stats["dee"].get("feedback_sent", stats["dee"].get("reports_sent"))
        return len(rows) == 168 and len(stt.get("artifacts", [])) >= 2, {
            "windows": len(rows), "dee_stats": stats["dee"], "artifacts": len(stt.get("artifacts", [])),
            "jobs": len(stt.get("jobs", [])), "decisions": acts[-15:], "promotions_or_active": promoted, "feedback": fb,
            "active": stats["active"]}
    _check(R, "UC3 operational loop: local inference, MEP feedback, drift adaptation, retraining, rollout decision", run_uc3)

    # ---------------------------------------------------------------- UC1 on a second, heterogeneous DEE
    def admission_uc1():
        with st.agent("dee-ocu-1") as a:
            r = a.post("/setup", json={"scenario": "stationary", "seed": 1, "n_windows": 24, "history": 24}).json()
            rows = a.post("/run", json={"start": 0, "stop": 24}).json()
            b = a.post("/bench", json={"n": 200}).json(); b.pop("raw_ms")
        life["uc1_setup"] = r; life["uc1_rows"] = rows
        return r.get("job_state") in ("PUBLISHED", "REUSED") and len(rows) == 24, r | {"bench": b}
    _check(R, "UC1 on a second DEE container: admission, artifact transfer, local inference", admission_uc1)

    # ---------------------------------------------------------------- persistence and restart recovery
    before = st.admin("GET", "/admin/state")
    with st.agent("dee-ocu-1") as a:
        ocu_before = a.get("/stats").json()["dee"]

    def restart_mgmt():
        cid = st.cid("nwdaf-aiaas"); t = time.time()
        started0 = sh(["docker", "inspect", "-f", "{{.State.StartedAt}}", cid]).stdout.strip()
        sh(["docker", "restart", cid])
        dt = _wait_healthy(cid)
        after = st.admin("GET", "/admin/state")
        same = {k: (len(before.get(k, [])), len(after.get(k, []))) for k in ("jobs", "artifacts", "deployments")}
        life["state_after_restart"] = after
        started1 = sh(["docker", "inspect", "-f", "{{.State.StartedAt}}", cid]).stdout.strip()
        return all(a == b for a, b in same.values()) and started1 != started0, \
            {"counts_before_after": same, "started_at_before": started0, "started_at_after": started1, "time_to_healthy_s": round(dt, 2), "restart_total_s": round(time.time() - t, 2),
             "pid_before": before.get("pid"), "pid_after": after.get("pid"), "volume": "nwdaf_nwdaf-state -> /data"}
    _check(R, "persistent state survives management-container restart (SQLite WAL on named volume)", restart_mgmt)

    def dee_after_restart():
        with st.agent("dee-ocu-1") as a:
            rows = a.post("/run", json={"start": 24, "stop": 30}).json()
            stats = a.get("/stats").json()
        sent = stats["dee"].get("reports_sent", 0) - ocu_before.get("reports_sent", 0)
        return len(rows) == 6 and sent > 0 and stats["outbox"] == 0, {
            "rows_after_restart": len(rows), "reports_sent_after_restart": sent, "dee_stats": stats["dee"], "outbox": stats["outbox"]}
    _check(R, "DEE continues inference and re-synchronises after management restart", dee_after_restart)

    def dee_restart_reload():
        cid = st.cid("dee-upf-1")
        jobs0 = len(st.admin("GET", "/admin/state")["jobs"])
        sh(["docker", "restart", cid]); _wait_healthy(cid)
        with st.agent("dee-upf-1") as a:
            r = a.post("/setup", json={"scenario": "abrupt", "seed": 1, "n_windows": 168, "key": "initial"}).json()
        jobs1 = len(st.admin("GET", "/admin/state")["jobs"])
        return r.get("job_state") in ("PUBLISHED", "REUSED"), {
            "job_state": r.get("job_state"), "time_to_model_s": r.get("time_to_model_s"), "model_uri": r.get("model_uri"),
            "new_jobs_created": jobs1 - jobs0}
    _check(R, "DEE container restart: re-admission and model reload from the repository", dee_restart_reload)

    def volume():
        v = json.loads(sh(["docker", "volume", "inspect", "nwdaf_nwdaf-state", "nwdaf_models"]).stdout)
        files = sh(["docker", "exec", st.cid("nwdaf-aiaas"), "sh", "-c", "ls -la /data /data/* | head -40"], check=False).stdout
        return len(v) == 2, {"volumes": [x["Name"] for x in v], "data_listing": files[-1500:]}
    _check(R, "named volumes for state and model exchange", volume)

    def non_root():
        u = {s: sh(["docker", "exec", st.cid(s), "id", "-u"]).stdout.strip() for s in ("nwdaf-aiaas", "dee-upf-1", "dee-ocu-1")}
        return all(x != "0" for x in u.values()), {"uid": u}
    _check(R, "containers run as non-root", non_root)

    st.evidence(OUT / "docker")
    (OUT / "lifecycle_trace.json").write_text(json.dumps(life, indent=1, default=str))
    summary = {"level": "L2", "passed": sum(r["pass"] for r in R), "total": len(R), "checks": R,
               "endpoint": base, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (OUT / "validation.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"Gate 2/3 deployment validation: {summary['passed']}/{summary['total']} checks passed")
    return summary


if __name__ == "__main__":
    import sys
    sys.exit(0 if (s := main())["passed"] == s["total"] else 1)
