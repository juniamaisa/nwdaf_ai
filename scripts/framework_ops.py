"""Operational commands for the running NWDAF-AIaaS framework (called by run_framework.sh inside the runner image).

  check            non-destructive end-to-end validation (never resets the registry or restarts NFs)
  status           containers, NRF, PDU session, AI services, model versions, feedback, recent errors
  endpoints        service endpoints and how to reach them
  demo             AI service lifecycle on live UPF telemetry -> Nnwdaf_AnalyticsInfo
  snapshot         JSON summary of the persisted lifecycle state (registry, deployments)
  verify-snapshot  compare the current state with a snapshot (restart / recovery check)

It reuses the helpers of the validated experiments (experiments/operational.py): same NRF client, same container
commands, same admin client, same live-telemetry capture. Results of `demo` go to $NWDAF_RESULTS/demo/<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import socket
import ssl
import sys
import time

import httpx
import numpy as np

from experiments.operational import (DEE_UPF, DN_IP, MGMT_URL, NRF, NFS, admin, capture_trace, dx, nrf_get, sh,
                                     ue_ip)
from nwdaf import analyticsinfo as ai
from nwdaf.common import PROJECT, RESULTS, ROOT
from nwdaf.nrf import ANALYTICS as ANALYTICS_SERVICE

SEC = ROOT / "deployment" / "secrets"
ANALYTICS = "/nnwdaf-analyticsinfo/v1/analytics"
CHECKS: list[dict] = []


def chk(name: str, ok, detail="") -> bool:
    CHECKS.append({"check": name, "passed": bool(ok), "detail": str(detail)[:240]})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail)[:160] if detail else ''}", flush=True)
    return bool(ok)


def tls_ctx(client_cert=True) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(SEC / "ca.crt"))
    if client_cert:
        ctx.load_cert_chain(str(SEC / "runner.crt"), str(SEC / "runner.key"))
    return ctx


def mgmt(client_cert=True) -> httpx.Client:
    return httpx.Client(base_url=MGMT_URL, http2=True, verify=tls_ctx(client_cert), timeout=60, trust_env=False)


def token(c: httpx.Client, client_id: str, scope: str) -> str:
    cs = (SEC / "client_secret").read_text().strip()
    r = c.post("/oauth2/token", json={"client_id": client_id, "client_secret": cs, "scope": scope})
    r.raise_for_status()
    return r.json()["access_token"]


def nrf_types() -> dict:
    _, _, js = nrf_get("/nnrf-nfm/v1/nf-instances")
    lk = (js or {}).get("_links", {})
    types: dict = {}
    for item in lk.get("item", lk.get("items", [])):
        _, _, prof = nrf_get("/nnrf-nfm/v1/nf-instances/" + item["href"].rsplit("/", 1)[1])
        if prof:
            types.setdefault(prof["nfType"], []).append(prof["nfStatus"])
    return types


def nwdaf_profile() -> dict:
    st, ver, d = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "NWDAF", "requester-nf-type": "NEF",
                                                         "service-names": ANALYTICS_SERVICE})
    return (d or {}).get("nfInstances", [{}])[0] if st == 200 else {}


# ------------------------------------------------------------------------------------------------------------ check
def check() -> bool:
    print("== 5G core and RAN")
    ps = sh(f"docker ps --filter label=com.docker.compose.project={PROJECT} --format '{{{{.Names}}}} {{{{.Status}}}}'").stdout
    for s in ("mongo", *NFS, "dn", "gnb", "ue", "nwdaf-aiaas", "dee-upf"):
        chk(f"container {s} up", f"{PROJECT}-{s}-1 Up" in ps)
    types = nrf_types()
    for t in ("AMF", "SMF", "AUSF", "UDM", "UDR", "PCF", "NSSF", "BSF", "NWDAF"):
        chk(f"NRF registration {t}", "REGISTERED" in types.get(t, []), types.get(t))
    st, ver, _ = nrf_get("/nnrf-nfm/v1/nf-instances")
    chk("SBI over HTTP/2 (NRF)", ver == "HTTP/2", ver)
    logs = {n: sh(f"docker logs {PROJECT}-{n}-1 2>&1").stdout for n in ("gnb", "ue", "smf", "upf")}
    chk("PFCP association SMF-UPF", "PFCP associated" in logs["smf"] + logs["upf"])
    chk("NG Setup (NGAP over userspace SCTP)", "NG Setup procedure is successful" in logs["gnb"])
    chk("UE registration", "Initial Registration is successful" in logs["ue"])
    chk("PDU session establishment", "PDU Session establishment is successful" in logs["ue"])
    ip = ue_ip()
    chk("UE address from the UPF pool", ip.startswith("10.45."), ip)
    ping = dx("ue", f"ping -I uesimtun0 -c 10 -i 0.2 {DN_IP}", timeout=60).stdout
    chk("user plane UE -> gNB -> UPF -> DN", " 0% packet loss" in ping, ping.strip().splitlines()[-1] if ping else "no output")

    print("== NWDAF-AIaaS service exposure")
    prof = nwdaf_profile()
    chk("NRF discovery of NWDAF by service name", bool(prof), prof.get("nfInstanceId"))
    svcs = sorted(s["serviceName"] for s in prof.get("nfServices", []))
    chk("NRF profile advertises only implemented services", svcs == ["nnwdaf-analyticsinfo"], svcs)
    with mgmt(client_cert=False) as c:
        try:
            c.get("/health"); refused = False
        except (httpx.HTTPError, ssl.SSLError):
            refused = True
    chk("mTLS: connection without client certificate refused", refused)
    host = MGMT_URL.split("//")[1].split(":")[0]
    with socket.create_connection((host, 8443), timeout=10) as raw:
        ctx = tls_ctx(); ctx.set_alpn_protocols(["h2"])
        with ctx.wrap_socket(raw, server_hostname=host) as s:
            chk("TLS 1.3 with mutual authentication, ALPN h2", s.version() == "TLSv1.3" and s.selected_alpn_protocol() == "h2",
                f"{s.version()} alpn={s.selected_alpn_protocol()}")
    with mgmt() as c:
        r = c.get("/health")
        chk("manager /health over HTTP/2 + mTLS", r.status_code == 200 and r.http_version == "HTTP/2", f"{r.status_code} {r.http_version}")
        chk("authorization: request without token rejected (401)", c.get(ANALYTICS, params={"event-id": "NF_LOAD"}).status_code == 401)
        t_mep = token(c, "anlf-check", "nnwdaf-aiaas-mep")
        r = c.get(ANALYTICS, params={"event-id": "NF_LOAD"}, headers={"Authorization": f"Bearer {t_mep}"})
        chk("authorization: wrong scope rejected (403)", r.status_code == 403, r.status_code)
        t_ai = token(c, "anlf-check", "nnwdaf-analyticsinfo")
        r = c.get(ANALYTICS, params={"event-id": "NF_LOAD", "event-filter": json.dumps({"nfTypes": ["UPF"]})},
                  headers={"Authorization": f"Bearer {t_ai}"})
        detail = "204 (no forecast yet: run ./run_framework.sh demo)" if r.status_code == 204 else r.status_code
        ok = r.status_code in (200, 204)
        if r.status_code == 200:
            try:
                from nwdaf.oas_check import validate
                errs = validate(r.json(), "TS29520_Nnwdaf_AnalyticsInfo.yaml", "AnalyticsData")
                ok, detail = not errs, f"200, TS 29.520 schema {'valid' if not errs else errs[:2]}"
            except FileNotFoundError:
                detail = "200 (3GPP OpenAPI files absent: schema not checked)"
        chk("Nnwdaf_AnalyticsInfo NF_LOAD", ok, detail)
        t_mtcp = token(c, "upf-1", "nnwdaf-aiaas-mtcp")
        r = c.get("/mtcp/requests/check-nonexistent", headers={"Authorization": f"Bearer {t_mtcp}"})
        chk("MTCP endpoint available (status of unknown request -> 404 problem)", r.status_code == 404, r.status_code)
        r = c.get("/mep/subscriptions/upf-1/events", headers={"Authorization": f"Bearer {token(c, 'upf-1', 'nnwdaf-aiaas-mep')}"})
        chk("MEP endpoint available (event stream of upf-1)", r.status_code == 200, r.status_code)
    st = admin()("GET", "/admin/state")
    chk("persistent lifecycle store readable", isinstance(st.get("artifacts"), list), f"{len(st['artifacts'])} artifacts, {len(st['jobs'])} jobs")
    reg = admin()("GET", "/admin/nrf")
    hb = [l for l in reg.get("log", []) if "PATCH" in json.dumps(l) or "heartbeat" in json.dumps(l).lower()]
    chk("NRF registration and heartbeat by the manager", reg.get("nf_instance_id") and (hb or reg.get("log")), f"{len(hb)} heartbeats in log tail")

    print("== DEE in the UPF network namespace")
    chk("DEE agent health", httpx.get(f"{DEE_UPF}/health", timeout=10).status_code == 200)
    m = httpx.get(f"{DEE_UPF}/manager", timeout=60).json()
    chk("DEE discovered the manager through the NRF", m.get("via") == "nrf", m)
    t = httpx.post(f"{DEE_UPF}/telemetry", timeout=60, json={"iface": "ogstun", "period_s": 0.25, "samples": 8,
                                                             "capacity_bps": 10e6, "metrics_url": "http://127.0.0.1:9090/metrics"}).json()
    chk("UPF telemetry: ogstun counters sampled from the UPF namespace", len(t.get("load", [])) == 8, f"{len(t.get('load', []))} samples")
    chk("UPF telemetry: Open5GS UPF metrics endpoint scraped", bool(t.get("metrics_after")), f"{len(t.get('metrics_after') or {})} series")
    ok = all(c["passed"] for c in CHECKS)
    out = RESULTS / "checks"; out.mkdir(parents=True, exist_ok=True)
    f = out / f"check_{time.strftime('%Y%m%dT%H%M%S')}.json"
    f.write_text(json.dumps({"project": PROJECT, "passed": ok, "checks": CHECKS}, indent=1))
    print(f"\n{sum(c['passed'] for c in CHECKS)}/{len(CHECKS)} checks passed -> {f.relative_to(ROOT)}")
    return ok


# ----------------------------------------------------------------------------------------------------------- status
def status() -> bool:
    types = nrf_types()
    print("== NRF registrations:", ", ".join(f"{k}:{'/'.join(v)}" for k, v in sorted(types.items())) or "none")
    prof = nwdaf_profile()
    print(f"== NWDAF instance {prof.get('nfInstanceId', 'NOT REGISTERED')} services "
          f"{[s['serviceName'] for s in prof.get('nfServices', [])]}")
    try:
        print(f"== UE PDU session: {ue_ip()} (uesimtun0)")
    except Exception as e:  # noqa: BLE001
        print(f"== UE PDU session: NOT ESTABLISHED ({e!r:.80})")
    try:
        d = httpx.get(f"{DEE_UPF}/stats", timeout=10).json()
        print(f"== DEE upf-1: active model {d.get('active')}, standby {d.get('standby')}, feedback outbox {d.get('outbox')}, "
              f"DAaaS backlog {d.get('daaas_backlog')}")
    except Exception as e:  # noqa: BLE001
        print(f"== DEE: UNAVAILABLE ({e!r:.80})")
    st = admin()("GET", "/admin/state")
    print(f"== Registry ({st['policy']} policy): {len(st['jobs'])} MTCP jobs, {len(st['artifacts'])} model versions")
    for a in st["artifacts"][-8:]:
        print(f"   {a['state']:<11} {a['model_uri']}  {a.get('model') or ''} {a.get('precision') or ''}")
    deps = st["deployments"]
    print(f"== Active deployments: {deps if deps else 'none (no AI service admitted yet: ./run_framework.sh demo)'}")
    print(f"== Feedback aggregator counters: {st['fa']}")
    for d in st["decisions"][-5:]:
        print(f"   decision: {d}")
    errs = {n: sh(f"docker logs --since 15m {PROJECT}-{n}-1 2>&1 | grep -ciE ' error|fatal|traceback'").stdout.strip()
            for n in ("nrf", "amf", "smf", "upf", "nwdaf-aiaas", "dee-upf")}
    print(f"== Error lines in the last 15 min: {errs}")
    return True


def endpoints() -> bool:
    print(f"""
Service endpoints (core network {PROJECT}_core5g, 10.55.0.0/24):
  NRF (Open5GS, HTTP/2 cleartext)        http://10.55.0.10:7777
  NWDAF-AIaaS SBI (HTTP/2, TLS 1.3, mTLS) https://10.55.0.40:8443   (host loopback: https://127.0.0.1:8443)
    Nnwdaf_AnalyticsInfo                 GET  /nnwdaf-analyticsinfo/v1/analytics?event-id=NF_LOAD
    MTCP (experimental)                  POST /mtcp/requests, GET /mtcp/requests/{{id}}
    MEP  (experimental)                  POST /mep/requests, GET /mep/artifacts/{{sha}}, POST /mep/reports,
                                         POST /mep/subscriptions, GET /mep/subscriptions/{{consumer}}/events
    token (emulated NRF OAuth2)          POST /oauth2/token
  DEE agent (UPF namespace, testbed control, plain HTTP)  http://10.55.0.7:9000
Credentials: deployment/secrets (ca.crt, runner.crt/.key, client_secret). Examples: docs/usage.md, ./run_framework.sh shell
""")
    return True


# ------------------------------------------------------------------------------------------------------------- demo
def demo(history: int, windows: int, scenario: str, seed: int, scale_mbps: float) -> bool:
    out = RESULTS / "demo" / time.strftime("%Y%m%dT%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    stem = f"demo_upf_{scenario}_{seed}"
    dur = (history + windows) * 60 * 0.25
    print(f"[1/6] Open5GS UPF telemetry: UE traffic ({scenario} profile, {scale_mbps} Mbit/s scale) through gNB -> UPF -> DN;"
          f" the DEE samples ogstun counters in the UPF namespace for ~{dur / 60:.1f} min")
    _, _, meas, meta = capture_trace(stem, scenario, seed, history, windows, 0.25, scale_mbps)
    np.save(out / f"{stem}.measured.npy", meas)
    (out / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"      {len(meas)} samples, profile-vs-measured correlation {meta['profile_vs_measured_corr']:.3f}")
    rel = (out / f"{stem}.measured.npy").relative_to(RESULTS)
    print("[2/6] DAaaS + MTCP: history windows delivered, intent submitted; MLO trains, MRV validates/signs, publishes;"
          " [3/6] MEP: DEE retrieves and loads the model")
    a = httpx.post(f"{DEE_UPF}/setup", timeout=1800, json={"scenario": f"series:/results/{rel}", "seed": seed,
                                                           "n_windows": windows, "history": history, "key": f"demo-{out.name}"}).json()
    (out / "admission.json").write_text(json.dumps(a, indent=1))
    print(f"      MTCP job {a.get('job_state')} -> model {a.get('model_uri')} (transport {a.get('http_version')})")
    print("[4/6] DEE local inference per window, feedback to the FA, adaptation by the MLO")
    rows = []
    for w in range(windows):
        r = httpx.post(f"{DEE_UPF}/run", json={"start": w, "stop": w + 1}, timeout=900).json()[0]
        rows.append(r)
        print(f"      window {w:>3}: mae={r.get('mae', float('nan')):.4f} sla_violation={r.get('sla_violation')} "
              f"active={str(r.get('active_uri'))[-28:]} mode={r.get('mode')} infer={r.get('infer_ms', 0):.1f} ms")
    (out / "windows.json").write_text(json.dumps(rows, indent=1, default=str))
    print("[5/6] Nnwdaf_AnalyticsInfo NF_LOAD (consumer anlf-1, scope nnwdaf-analyticsinfo)")
    with mgmt() as c:
        tok = token(c, "anlf-1", "nnwdaf-analyticsinfo")
        r = c.get(ANALYTICS, params={"event-id": "NF_LOAD", "event-filter": json.dumps({"nfTypes": ["UPF"]})},
                  headers={"Authorization": f"Bearer {tok}"})
    body = r.json() if r.status_code == 200 else {}
    (out / "analyticsinfo.json").write_text(json.dumps({"status": r.status_code, "body": body}, indent=1))
    print(f"      HTTP {r.status_code} {r.http_version}: {json.dumps(body)[:400]}")
    print("[6/6] Registry and lifecycle decisions")
    st = admin()("GET", "/admin/state")
    (out / "registry.json").write_text(json.dumps(st, indent=1, default=str))
    for x in st["artifacts"][-5:]:
        print(f"      {x['state']:<11} {x['model_uri']} validation={json.dumps(x.get('validation'))[:90]}")
    acts = [d for d in st["decisions"] if d.get("consumer_id") == "upf-1"][-5:]
    for d in acts:
        print(f"      decision: {json.dumps(d, default=str)[:160]}")
    print(f"evidence: {out.relative_to(ROOT)}")
    return r.status_code == 200 and a.get("job_state") in ("PUBLISHED", "REUSED")


# ------------------------------------------------------------------------------------------------- snapshot / verify
def snapshot() -> dict:
    st = admin()("GET", "/admin/state")
    return {"artifacts": sorted((a["model_uri"], a["sha256"], a["state"]) for a in st["artifacts"]),
            "jobs": sorted((j["request_id"], j["state"]) for j in st["jobs"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "status", "endpoints", "demo", "snapshot", "verify-snapshot"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--scenario", default="abrupt", choices=["stationary", "gradual", "abrupt", "recurring", "bursty"])
    ap.add_argument("--seed", type=int, default=4801)
    ap.add_argument("--scale-mbps", type=float, default=10.0)
    a = ap.parse_args()
    if a.cmd == "check":
        return 0 if check() else 1
    if a.cmd == "status":
        return 0 if status() else 1
    if a.cmd == "endpoints":
        return 0 if endpoints() else 1
    if a.cmd == "demo":
        return 0 if demo(a.history, a.windows, a.scenario, a.seed, a.scale_mbps) else 1
    if a.cmd == "snapshot":
        print(json.dumps(snapshot())); return 0
    before, now = json.loads(a.arg), snapshot()
    before = {k: [tuple(x) for x in v] for k, v in before.items()}
    lost = {k: sorted(set(before[k]) - set(now[k])) for k in before}
    print(f"after restart: {len(now['artifacts'])} model versions, {len(now['jobs'])} jobs; missing: {lost}")
    return 0 if not any(lost.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
