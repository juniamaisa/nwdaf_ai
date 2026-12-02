"""V3 operational-network experiments on the native Open5GS + UERANSIM testbed (deployment/5gc/).

Evidence level: virtualized 5G core and RAN NFs (containers on one Firecracker VM, userspace SCTP and userspace UPF);
user-plane traffic is real IP traffic carried in GTP-U through gNB -> UPF -> DN. It is NOT physical radio, NOT a
production core, and NOT multi-host. Every function here drives the RUNNING stack (compose project $NWDAF_PROJECT, default nwdaf5gc) and
fails if a required component is absent; nothing is simulated in place of a missing NF.

E13 core deployment validation, E14 UPF telemetry acquisition, E15 AI lifecycle on measured UPF telemetry,
E16 DEE impact on the UPF, E21 NWDAF/NRF integration. Other V3 experiments live in experiments/v3.py.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

import httpx
import numpy as np
import pandas as pd

from nwdaf.common import PROJECT, RESULTS, ROOT

P5 = ROOT / "deployment" / "5gc"
RUN5 = P5 / "run"                         # mounted as /run5gc in the UE and DN containers
NRF = "http://10.55.0.10:7777"
MGMT_URL = os.environ.get("NWDAF_MGMT_URL", "https://localhost:8443")   # manager SBI as seen by the runner
DEE_UPF = "http://10.55.0.7:9000"         # DEE sidecar control API (UPF network namespace)
DN_IP = "10.56.0.10"
NFS = ("nrf", "ausf", "udm", "udr", "pcf", "nssf", "bsf", "amf", "smf", "upf")


def sh(cmd: str, timeout=600, check=False) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"{cmd!r} -> {r.returncode}: {r.stderr[-500:]}")
    return r


def dx(container: str, cmd: str, timeout=600, check=False):
    return sh(f"docker exec {PROJECT}-{container}-1 sh -c {json.dumps(cmd)}", timeout, check)


def ue_ip() -> str:
    out = dx("ue", "ip -4 -o addr show uesimtun0", check=True).stdout
    return re.search(r"inet (\S+)/", out).group(1)


def nrf_get(path, **params):
    with httpx.Client(base_url=NRF, http1=False, http2=True, timeout=5, trust_env=False) as c:
        r = c.get(path, params=params)
        return r.status_code, r.http_version, r.json() if r.content else None


def images() -> dict:
    out = sh("docker image inspect --format '{{index .RepoTags 0}} {{.Id}}' nwdaf-5gc:latest nwdaf-mgmt:latest nwdaf-dee:latest").stdout
    return dict(l.split() for l in out.strip().splitlines())


def _redact(text: str) -> str:
    """Logs carry subscriber keys only in mongolite preload; drop K/OPc-like hex strings defensively."""
    return re.sub(r"\b[0-9A-Fa-f]{32}\b", "<redacted-128bit>", text)


# ---------------------------------------------------------------------------------------------------- E13 / E21
def e13_core(run, P):
    """Milestone validation of the running 5GC: NF processes, NRF registrations, SBI over HTTP/2, PFCP association,
    NGAP over SCTP (packet capture), UE registration, PDU session, user-plane reachability and throughput."""
    ev, rows = run.dir / "evidence", []
    ev.mkdir(exist_ok=True)

    def ok(name, passed, detail):
        rows.append({"milestone": name, "passed": bool(passed), "detail": str(detail)[:300]})

    ps = sh(f"docker ps --filter label=com.docker.compose.project={PROJECT} --format '{{{{.Names}}}} {{{{.Status}}}}'").stdout
    run.save_text("evidence/containers.txt", ps)
    for nf in NFS:
        up = f"{PROJECT}-{nf}-1 Up" in ps
        proc = dx(nf, f"pgrep -a open5gs-{nf}d").stdout.strip() if up else ""
        ok(f"nf_process:{nf}", bool(proc), proc)
    for name in ("mongo", "gnb", "ue", "dn"):
        ok(f"container:{name}", f"{PROJECT}-{name}-1 Up" in ps, "")
    st, ver, js = nrf_get("/nnrf-nfm/v1/nf-instances")
    lk = js.get("_links", {}) if js else {}
    links = lk.get("item", lk.get("items", []))      # TS 29.510 NFProfile list: _links.item
    run.save_json("evidence/nrf_nf_instances.json", js)
    types = {}
    for l in links:
        s2, _, prof = nrf_get("/nnrf-nfm/v1/nf-instances/" + l["href"].rsplit("/", 1)[1])
        if prof:
            types.setdefault(prof["nfType"], []).append(prof["nfStatus"])
    run.save_json("evidence/nrf_registered_types.json", types)
    for t in ("AMF", "SMF", "AUSF", "UDM", "UDR", "PCF", "NSSF", "BSF"):
        ok(f"nrf_registered:{t}", "REGISTERED" in types.get(t, []), types.get(t))
    ok("sbi_http2", ver == "HTTP/2", ver)
    st, _, d = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "SMF", "requester-nf-type": "AMF"})
    ok("nrf_discovery:SMF", st == 200 and len(d.get("nfInstances", [])) > 0, f"status {st}")
    logs = {nf: _redact(sh(f"docker logs {PROJECT}-{nf}-1 2>&1").stdout + sh(f"docker logs {PROJECT}-{nf}-1 2>&1 >/dev/null").stderr)
            for nf in ("amf", "smf", "upf", "gnb", "ue")}
    for nf, t in logs.items():
        run.save_text(f"evidence/logs/{nf}.log", t[-200000:])
    ok("pfcp_association", "PFCP associated" in logs["smf"] or "PFCP associated" in logs["upf"], "SMF/UPF log")
    ok("ng_setup", "NG Setup procedure is successful" in logs["gnb"], "gNB log")
    ok("ue_registration", "Initial Registration is successful" in logs["ue"], "UE log")
    ok("pdu_session", "PDU Session establishment is successful" in logs["ue"], "UE log")
    ip = ue_ip()
    ok("ue_tun_address", ip.startswith("10.45."), ip)
    # NGAP on the wire: capture SCTP on the AMF while the UE re-registers is intrusive; capture the periodic traffic
    # (SCTP heartbeats + any NGAP) for a bounded interval instead and report chunk types seen.
    cap = dx("amf", "timeout 35 tcpdump -i eth0 -nn -c 40 'ip proto 132' 2>&1", timeout=60).stdout
    run.save_text("evidence/amf_sctp_tcpdump.txt", cap)
    ok("ngap_over_sctp_on_wire", "sctp" in cap.lower() or "SCTP" in cap, cap.splitlines()[-1] if cap else "")
    ping = dx("ue", f"ping -I uesimtun0 -c 50 -i 0.05 {DN_IP}", timeout=60).stdout
    run.save_text("evidence/ue_ping_dn.txt", ping)
    loss = float(re.search(r"([\d.]+)% packet loss", ping).group(1))
    rtt = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", ping)
    ok("user_plane_ping", loss == 0.0, f"loss {loss}% rtt avg {rtt.group(2) if rtt else '?'} ms")
    ip3 = dx("ue", f"iperf3 -c {DN_IP} -B {ip} -t 10 -J", timeout=60).stdout
    run.save_text("evidence/ue_iperf3_tcp.json", ip3)
    try:
        bps = json.loads(ip3)["end"]["sum_received"]["bits_per_second"]
    except (ValueError, KeyError):
        bps = float("nan")
    ok("user_plane_tcp_throughput", bps > 1e6, f"{bps / 1e6:.1f} Mbit/s")
    stats = dx("upf", "cat /sys/class/net/ogstun/statistics/rx_bytes /sys/class/net/ogstun/statistics/tx_bytes").stdout.split()
    ok("upf_ogstun_counters", len(stats) == 2 and int(stats[0]) > 0, f"rx {stats[0]} tx {stats[1]}")
    df = pd.DataFrame(rows)
    run.save_df("milestones.csv", df)
    run.save_json("evidence/images.json", images())
    return df, {"milestones": len(df), "passed": int(df.passed.sum()), "failed": df[~df.passed].milestone.tolist(),
                "ue_ping_rtt_avg_ms": float(rtt.group(2)) if rtt else None, "tcp_mbps": round(bps / 1e6, 1)}


def e21_nrf(run, P):
    """NWDAF-AIaaS as an NF: Nnrf_NFManagement registration and heartbeat, Nnrf_NFDiscovery by the DEE sidecar in the
    UPF namespace, survival of an NRF restart (re-registration), and the authorization boundary."""
    rows = []
    st, ver, d = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "NWDAF", "requester-nf-type": "UPF"})
    run.save_json("discovery_nwdaf.json", d)
    inst = d["nfInstances"] if d else []
    rows.append({"check": "discoverable", "passed": len(inst) == 1, "detail": f"{len(inst)} instance(s), {ver}"})
    svcs = sorted(s["serviceName"] for s in inst[0]["nfServices"]) if inst else []
    # final profile (2026-11-29): only implemented services are advertised (nwdaf/nrf.py)
    rows.append({"check": "services_advertised", "passed": svcs == ["nnwdaf-analyticsinfo"], "detail": ",".join(svcs)})
    st_old, _, d_old = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "NWDAF", "requester-nf-type": "UPF",
                                                                "service-names": "nnwdaf-mlmodelprovision"})
    rows.append({"check": "unimplemented_services_not_advertised", "passed": not (d_old or {}).get("nfInstances"),
                 "detail": f"discovery for nnwdaf-mlmodelprovision -> {len((d_old or {}).get('nfInstances', []))} instance(s)"})
    nrflog = sh(f"docker logs {PROJECT}-nrf-1 2>&1").stdout
    iid = inst[0]["nfInstanceId"] if inst else "?"
    hb_before = sum(1 for l in nrflog.splitlines() if iid in l and "No heartbeat" in l)
    m = httpx.get(f"{DEE_UPF}/manager", timeout=5).json()
    rows.append({"check": "dee_discovers_manager_via_nrf", "passed": m.get("via") == "nrf", "detail": json.dumps(m)})
    # heartbeat: the instance must stay registered for > 3 heartbeat periods
    time.sleep(35)
    st, _, d2 = nrf_get(f"/nnrf-nfm/v1/nf-instances/{iid}")
    rows.append({"check": "registered_after_35s", "passed": st == 200 and d2.get("nfStatus") == "REGISTERED", "detail": st})
    # NRF restart: Open5GS NRF keeps state in memory; the client must detect 404 on heartbeat and re-register
    t0 = time.time()
    sh(f"docker restart {PROJECT}-nrf-1", check=True)
    back = None
    for _ in range(60):
        time.sleep(1)
        try:
            s3, _, d3 = nrf_get(f"/nnrf-nfm/v1/nf-instances/{iid}")
            if s3 == 200:
                back = time.time() - t0; break
        except httpx.HTTPError:
            pass
    rows.append({"check": "re_registered_after_nrf_restart", "passed": back is not None,
                 "detail": f"{back:.1f} s" if back else "not within 60 s"})
    # other NFs also re-register after an NRF restart (Open5GS behaviour); record it, do not depend on it
    time.sleep(12)
    st, _, d4 = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "SMF", "requester-nf-type": "AMF"})
    rows.append({"check": "core_nfs_rediscoverable_after_restart", "passed": st == 200 and len(d4.get("nfInstances", [])) > 0,
                 "detail": st})
    # authorization boundary: Open5GS NRF has no Nnrf_AccessToken (oauth2) service
    with httpx.Client(base_url=NRF, http1=False, http2=True, timeout=5, trust_env=False) as c:
        r = c.post("/oauth2/token", data={"grant_type": "client_credentials", "nfInstanceId": iid, "nfType": "UPF",
                                          "targetNfType": "NWDAF", "scope": "nnwdaf-mlmodelprovision"})
    rows.append({"check": "nrf_oauth2_token_endpoint", "passed": r.status_code == 200,
                 "detail": f"HTTP {r.status_code}: NRF-issued tokens unavailable; MTCP/MEP keep the framework token endpoint + mTLS"})
    adm = httpx.post(f"{DEE_UPF}/setup", json={"scenario": "stationary", "seed": 1, "n_windows": 4, "history": 24}, timeout=900).json()
    rows.append({"check": "mtcp_mep_admission_from_upf_namespace", "passed": adm.get("job_state") in ("PUBLISHED", "REUSED"),
                 "detail": json.dumps({k: adm.get(k) for k in ("job_state", "model_uri", "http_version", "time_to_deploy_s")})})
    run.save_text("nrf.log", _redact(sh(f"docker logs {PROJECT}-nrf-1 2>&1").stdout)[-200000:])
    df = pd.DataFrame(rows)
    run.save_df("checks.csv", df)
    return df, {"checks": len(df), "passed": int(df.passed.sum()), "failed": df[~df.passed].check.tolist(),
                "nf_instance_id": iid, "missed_heartbeats_before": hb_before,
                "_notes": "nrf_oauth2_token_endpoint is expected to fail on Open5GS NRF (no oauth2 handler); reported, not hidden."}


# ---------------------------------------------------------------------------------------------------- E14
def rates_to_load(jsonl, scale_mbps):
    """Normalised load from the per-sample counter rates recorded by dee.telemetry (8*(rx+tx bytes/s)/capacity),
    without the agent-side clip (the clip only bounds the agent's returned series)."""
    rows = [json.loads(l) for l in open(jsonl) if l.strip()]
    return np.array([8 * (r["rx_bytes_per_s"] + r["tx_bytes_per_s"]) / (scale_mbps * 1e6) for r in rows])


def capture_trace(out_stem, scenario, seed, history, n_windows, period_s, scale_mbps, clip=4.0):
    """Drive the UE with a rate profile derived from the UC3 generator and record the UPF's ogstun counters from the
    DEE sidecar. Returns (measured normalised load aligned to the profile, metadata)."""
    from use_cases import load_prediction as lp
    _, load = lp.generate(scenario, n_windows, history, seed)
    n = len(load)
    prof = {"period_s": period_s, "mbps": [round(float(v) * scale_mbps, 4) for v in load]}
    RUN5.mkdir(exist_ok=True)
    (RESULTS / "_traces").mkdir(parents=True, exist_ok=True)   # DEE writes here through its /results mount
    (RUN5 / f"{out_stem}.profile.json").write_text(json.dumps(prof))
    lead = int(np.ceil(3 / period_s))
    body = {"iface": "ogstun", "period_s": period_s, "samples": n + 2 * lead, "capacity_bps": scale_mbps * 1e6, "clip": clip,
            "metrics_url": "http://127.0.0.1:9090/metrics", "out": f"/results/_traces/{out_stem}.npy"}
    import threading
    res = {}
    th = threading.Thread(target=lambda: res.update(r=httpx.post(f"{DEE_UPF}/telemetry", json=body, timeout=n * period_s + 600)))
    th.start()
    time.sleep(lead * period_s)
    snd = dx("ue", f"python3 /tg/trafficgen.py send --profile /run5gc/{out_stem}.profile.json --bind {ue_ip()} "
                   f"--dst {DN_IP}:5001 --log /run5gc/{out_stem}.send.jsonl", timeout=n * period_s + 600)
    th.join()
    tel = res["r"].json()
    raw = rates_to_load(RESULTS / "_traces" / f"{out_stem}.jsonl", scale_mbps)
    # align: first sample carrying >= 50% of the first profile value (traffic start), then take n samples
    thr = 0.5 * load[0]
    start = int(np.argmax(raw >= thr))
    meas = raw[start:start + n]
    meta = {"scenario": scenario, "seed": seed, "history": history, "n_windows": n_windows, "period_s": period_s,
            "scale_mbps": scale_mbps, "clip": clip, "samples": int(len(meas)), "aligned_start": start,
            "sender": json.loads(snd.stdout.strip().splitlines()[-1]) if snd.stdout.strip() else snd.stderr[-300:],
            "metrics_before": tel["metrics_before"], "metrics_after": tel["metrics_after"],
            "profile_vs_measured_corr": float(np.corrcoef(load[: len(meas)], meas)[0, 1]),
            "profile_vs_measured_mae": float(np.mean(np.abs(load[: len(meas)] - meas))),
            "agent_clipped_fraction": float(np.mean(np.array(tel["load"]) >= min(1.5, clip) - 1e-9)),
            "normalisation": "8*(rx+tx bytes/s)/(scale_mbps*1e6) from telemetry .jsonl rates (no clip)"}
    return load, raw, meas, meta


def e14_telemetry(run, P):
    C = P["operational"]["telemetry"]
    tdir = RESULTS / "_traces"
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in C["scenarios"]:
        stem = f"upf_{sc}_{C['seed']}"
        prof, raw, meas, meta = capture_trace(stem, sc, C["seed"], C["history"], C["windows"], C["period_s"], C["scale_mbps"])
        np.save(run.dir / f"{stem}.measured.npy", meas)
        np.save(run.dir / f"{stem}.profile.npy", prof)
        np.save(run.dir / f"{stem}.raw.npy", raw)
        for ext in (".jsonl", ".meta.json"):
            src = tdir / f"{stem}{ext}"
            if src.exists():
                (run.dir / f"{stem}.telemetry{ext}").write_text(src.read_text())
        for f in (f"{stem}.send.jsonl", f"{stem}.profile.json"):
            if (RUN5 / f).exists():
                (run.dir / f).write_text((RUN5 / f).read_text())
        run.save_json(f"{stem}.meta.json", meta)
        rows.append({k: v for k, v in meta.items() if not k.startswith("metrics")} | {"trace": stem})
        print(f"  {stem}: corr={meta['profile_vs_measured_corr']:.4f} mae={meta['profile_vs_measured_mae']:.4f} "
              f"n={meta['samples']}", flush=True)
    df = pd.DataFrame(rows)
    run.save_df("traces.csv", df)
    return df, {"traces": len(df), "min_corr": float(df.profile_vs_measured_corr.min()),
                "max_mae": float(df.profile_vs_measured_mae.max())}


def e14_rebuild(run_dir, P):
    """Rebuild measured series of an E14 run from its recorded .jsonl rates (used once for run 20261128T211204-paper,
    whose deployed agent clipped its returned series at 1.5; see docs/deviations.md D12)."""
    from pathlib import Path
    from use_cases import load_prediction as lp
    d, C = Path(run_dir), P["operational"]["telemetry"]
    rows = []
    for sc in C["scenarios"]:
        stem = f"upf_{sc}_{C['seed']}"
        _, prof = lp.generate(sc, C["windows"], C["history"], C["seed"])
        raw = rates_to_load(d / f"{stem}.telemetry.jsonl", C["scale_mbps"])
        start = int(np.argmax(raw >= 0.5 * prof[0])); meas = raw[start:start + len(prof)]
        old = np.load(d / f"{stem}.measured.npy")
        np.save(d / f"{stem}.raw.npy", raw); np.save(d / f"{stem}.measured.npy", meas)
        np.save(d / f"{stem}.measured_agent_clipped.npy", old)
        m = json.loads((d / f"{stem}.meta.json").read_text())
        m |= {"aligned_start": start, "samples": int(len(meas)), "profile_vs_measured_corr": float(np.corrcoef(prof[:len(meas)], meas)[0, 1]),
              "profile_vs_measured_mae": float(np.mean(np.abs(prof[:len(meas)] - meas))),
              "agent_clipped_fraction": float(np.mean(old >= 1.5 - 1e-9)), "rebuilt_from_jsonl": True,
              "normalisation": "8*(rx+tx bytes/s)/(scale_mbps*1e6) from telemetry .jsonl rates (no clip)"}
        m.pop("clipped_fraction", None)
        (d / f"{stem}.meta.json").write_text(json.dumps(m, indent=1))
        rows.append({k: v for k, v in m.items() if not k.startswith("metrics")} | {"trace": stem})
    df = pd.DataFrame(rows); df.to_csv(d / "traces.csv", index=False)
    return df


# ---------------------------------------------------------------------------------------------------- E15
def _latest_traces(P):
    from experiments.common import latest
    d = latest("E14", "operational_network", "paper") or latest("E14", "operational_network")
    if d is None:
        raise RuntimeError("E15 needs a completed E14 run (measured UPF traces)")
    return d


def seasonal_baselines(load, n, history, mae_max=0.15):
    """S1 persistence / S2 daily seasonal-naive SVR on the operational windows of a (measured) series."""
    from use_cases import load_prediction as lp
    W, pad = lp.WINDOW, lp.LAGS + lp.HORIZON - 1
    v1, v2 = [], []
    # S2 needs one day (lp.DAY samples) before every target; shorter traces (smoke/dev profiles) leave it undefined
    # instead of wrapping around to the end of the array
    s2_defined = history * W - pad + lp.LAGS - 1 + lp.HORIZON >= lp.DAY
    for w in range(n):
        i0 = (w + history) * W
        s0 = max(i0 - pad, 0)
        X, y = lp.supervised(load[s0: i0 + W])
        tgt = s0 + np.arange(len(y)) + lp.LAGS - 1 + lp.HORIZON
        v1.append(np.mean(np.abs(lp.persistence(X) - y)) > mae_max)
        if s2_defined:
            v2.append(np.mean(np.abs(load[tgt - lp.DAY] - y)) > mae_max)
    return float(np.mean(v1)), (float(np.mean(v2)) if s2_defined else float("nan"))


def _e15_job(a):
    import logging
    import warnings
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    from experiments.adaptation import adaptation_metrics
    from experiments.testbed import run_adaptation
    trace, scenario, policy, overrides, label, seed, n, hist = a
    df, s, tb, dec = run_adaptation("load_prediction", policy, f"series:{trace}", seed, n_windows=n, history=hist, overrides=overrides)
    tb.close()
    dec = dec[dec.action != "CONTINUE_EXECUTION"] if len(dec) else dec
    s = s | {"label": label, "trace_scenario": scenario} | adaptation_metrics(df, dec, "load_prediction", scenario, n)
    df = df.assign(label=label, trace_scenario=scenario, seed=seed)
    dec = dec.assign(label=label, trace_scenario=scenario, seed=seed) if len(dec) else dec
    return s, df, dec


def e15_lifecycle(run, P):
    """(a) Replay: full lifecycle (MTCP -> DAaaS -> training -> validation -> MRV publication -> MEP load -> local
    inference -> FA feedback -> MLO adaptation -> governed deployment) driven by the MEASURED UPF series of E14,
    for the adaptation policies and the statistical predictors; (b) Live: the same lifecycle executed by the DEE
    sidecar in the UPF network namespace against the management NF over the 5GC SBI network (HTTP/2, mTLS)."""
    from concurrent.futures import ProcessPoolExecutor

    from experiments.adaptation import frozen_v2
    C = P["operational"]["lifecycle"]
    T = P["operational"]["telemetry"]
    tdir = _latest_traces(P)
    fz = frozen_v2()
    pols = [("static", None, "B1_static"), ("periodic", None, "B3_periodic"), ("threshold", None, "B2_threshold"),
            ("proposed", None, "P_idlm-v1")] + ([(fz[0], fz[1], "P_idlm-v2")] if fz else [])
    args, base = [], []
    for sc in T["scenarios"]:
        tr = tdir / f"upf_{sc}_{T['seed']}.measured.npy"
        load = np.load(tr).astype(float)
        s1, s2 = seasonal_baselines(load[-(T["history"] + T["windows"]) * 60:], T["windows"], T["history"])
        base += [{"trace_scenario": sc, "label": "S1_persistence", "svr": s1}, {"trace_scenario": sc, "label": "S2_seasonal", "svr": s2}]
        args += [(str(tr), sc, pol, ov, lab, sd, T["windows"], T["history"]) for sd in C["seeds"] for pol, ov, lab in pols]
    S, frames, decs = [], [], []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for s, df, dec in ex.map(_e15_job, args):
            S.append(s); frames.append(df); decs.append(dec)
            print(f"  {s['trace_scenario']:10s} {s['label']:13s} seed={s['seed']} svr={s['svr']:.3f} trainings={s['trainings']}", flush=True)
    S = pd.DataFrame(S)
    run.save_df("replay_runs.csv", S)
    run.save_df("replay_windows", pd.concat(frames, ignore_index=True))
    if any(len(d) for d in decs):
        run.save_df("replay_decisions", pd.concat([d for d in decs if len(d)], ignore_index=True))
    run.save_df("statistical_baselines.csv", pd.DataFrame(base))
    # (b) live in-network run(s)
    live = []
    from experiments.cluster import Stack
    adm = Stack.admin_client_for(MGMT_URL)
    for sc in C["live_scenarios"]:
        # empty registry: the live admission must train on the measured history, not reuse a model from an earlier run
        adm("POST", "/admin/reset", json={"policy": "proposed", "seed": C["seeds"][0]})
        rel = (tdir / f"upf_{sc}_{T['seed']}.measured.npy").relative_to(RESULTS)
        t0 = time.time()
        adm = httpx.post(f"{DEE_UPF}/setup", json={"scenario": f"series:/results/{rel}", "seed": C["seeds"][0],
                                                     "n_windows": T["windows"], "history": T["history"], "key": f"live-{sc}"},
                         timeout=1800).json()
        rows = []
        for w0 in range(0, T["windows"], 12):
            rows += httpx.post(f"{DEE_UPF}/run", json={"start": w0, "stop": min(w0 + 12, T["windows"])}, timeout=3600).json()
        st = httpx.get(f"{DEE_UPF}/stats", timeout=30).json()
        df = pd.DataFrame(rows).assign(trace_scenario=sc)
        run.save_df(f"live_{sc}_windows", df)
        run.save_json(f"live_{sc}_admission.json", adm | {"stats": st})
        live.append({"trace_scenario": sc, "job_state": adm.get("job_state"), "http_version": adm.get("http_version"),
                     "dee_hostname": adm.get("hostname"), "time_to_deploy_s": adm.get("time_to_deploy_s"),
                     "windows": len(df), "svr": float(df.sla_violation.mean()), "mean_mae": float(df.mae.mean()),
                     "served_fraction": float(df.served.mean()), "model_swaps": st["dee"].get("swaps"),
                     "reports_sent": st["dee"].get("reports_sent"), "wall_s": time.time() - t0})
        print(f"  live {sc}: {live[-1]}", flush=True)
    L = pd.DataFrame(live)
    run.save_df("live_runs.csv", L)
    run.save_json("evidence_images.json", images())
    g = S.groupby(["trace_scenario", "label"])[["svr", "trainings", "model_updates", "train_cpu_s"]].mean().round(3)
    return S, {"replay_runs": len(S), "live_runs": len(L), "trace_dir": str(tdir.relative_to(ROOT)),
               "table": g.to_dict(orient="index").__repr__()[:2000],
               "live": L.round(3).to_dict(orient="records").__repr__()[:800],
               "_notes": "Replay = L1 framework on L3-measured data; live = L3 (DEE in the UPF namespace, manager as NF)."}


# ---------------------------------------------------------------------------------------------------- E16
def _upf_probe(rep, ip, out):
    """User-plane KPIs through the UPF: ICMP RTT (UE->DN), UDP loss/jitter at a fixed offered load, TCP goodput."""
    ping = dx("ue", f"ping -I uesimtun0 -c 300 -i 0.02 -q {DN_IP}", timeout=120).stdout
    m = re.search(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms", ping)
    loss = float(re.search(r"([\d.]+)% packet loss", ping).group(1))
    raw = dx("ue", f"ping -I uesimtun0 -c 300 -i 0.02 {DN_IP} | grep -o 'time=[0-9.]*' | cut -d= -f2", timeout=120).stdout.split()
    rtt = np.array([float(x) for x in raw]) if raw else np.array([np.nan])
    u = dx("ue", f"iperf3 -c {DN_IP} -B {ip} -u -b 40M -t 8 -J", timeout=60).stdout
    t = dx("ue", f"iperf3 -c {DN_IP} -B {ip} -t 8 -J", timeout=60).stdout
    try:
        uj = json.loads(u)["end"]["sum"]; tj = json.loads(t)["end"]["sum_received"]
    except (ValueError, KeyError):
        uj, tj = {}, {}
    return {"rtt_p50_ms": float(np.nanpercentile(rtt, 50)), "rtt_p99_ms": float(np.nanpercentile(rtt, 99)),
            "rtt_mean_ms": float(m.group(2)) if m else np.nan, "icmp_loss_pct": loss,
            "udp40_loss_pct": uj.get("lost_percent", np.nan), "udp40_jitter_ms": uj.get("jitter_ms", np.nan),
            "tcp_mbps": tj.get("bits_per_second", np.nan) / 1e6, "rtt_raw": rtt.round(4).tolist()}


def _cpu(container):
    s = sh(f"docker stats --no-stream --format '{{{{.CPUPerc}}}}' {PROJECT}-{container}-1").stdout.strip().rstrip("%")
    try:
        return float(s)
    except ValueError:
        return np.nan


COMPOSE = f"docker compose -p {PROJECT} -f {P5}/compose.5gc.yaml -f {P5}/compose.aiaas.yaml --profile ran --profile dee"


def admin():
    from experiments.cluster import Stack
    return Stack.admin_client_for(MGMT_URL)


def aiaas_up(setup=True, policy="proposed", seed=4301):
    """Start the management NF and the DEE sidecar, wait for NRF discovery and readiness, reset the registry and
    (optionally) admit consumer upf-1 on a stationary synthetic workload."""
    sh(f"{COMPOSE} up -d --no-deps nwdaf-aiaas dee-upf", check=True)
    for _ in range(120):
        try:
            if httpx.get(f"{DEE_UPF}/health", timeout=2).status_code == 200 and httpx.get(f"{DEE_UPF}/manager", timeout=60).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    adm = admin()
    for _ in range(180):
        try:
            adm("GET", "/admin/nrf"); break
        except Exception:      # noqa: BLE001 - manager still starting
            time.sleep(1)
    adm("POST", "/admin/reset", json={"policy": policy, "seed": seed})
    if setup:
        r = httpx.post(f"{DEE_UPF}/setup", json={"scenario": "stationary", "seed": 1, "n_windows": 400, "history": 48,
                                                  "key": "e16"}, timeout=1800).json()
        assert r.get("job_state") in ("PUBLISHED", "REUSED"), r


def aiaas_down():
    sh(f"{COMPOSE} stop nwdaf-aiaas dee-upf", check=True)


def active_load(stop):
    w = 0
    while not stop.is_set() and w < 400:
        httpx.post(f"{DEE_UPF}/run", json={"start": w, "stop": w + 1}, timeout=600); w += 1


def heavy_load(stop):
    while not stop.is_set():
        httpx.post(f"{DEE_UPF}/bench", json={"n": 3000}, timeout=600)


def heavy_train(out: dict | None = None):
    """A second consumer (runner identity over mTLS) runs a full MTCP admission with the heavier family, so the
    management NF trains while the DEE runs inference at its CPU quota. Registry reset with reuse disabled, so the
    admission trains instead of reusing a published model (the DEE keeps executing its locally loaded model)."""
    import ssl as _ssl

    from dee.session import ConsumerSession
    from nwdaf.common import load_config
    sec = ROOT / "deployment" / "secrets"
    ctx = _ssl.create_default_context(cafile=str(sec / "ca.crt"))
    ctx.load_cert_chain(str(sec / "runner.crt"), str(sec / "runner.key"))
    cid = f"upf-heavy-{int(time.time())}"
    admin()("POST", "/admin/reset", json={"policy": "proposed", "seed": 4301, "overrides": {"reuse_enabled": False}})
    t0 = time.time()
    with httpx.Client(base_url=MGMT_URL, http2=True, verify=ctx, timeout=1800, trust_env=False) as c:
        tok = c.post("/oauth2/token", json={"client_id": cid, "client_secret": (sec / "client_secret").read_text().strip(),
                                            "scope": "nnwdaf-aiaas-mtcp nnwdaf-aiaas-mep"}).json()["access_token"]
        s = ConsumerSession(c, tok, load_config(), "load_prediction", cid, "abrupt", 7, 4, 168, 500,
                            {"training": {"family": "mlp_wide"}})
        s.admit(key=cid)
    if out is not None:
        out["admission_wall_s"] = time.time() - t0
        t = [x for x in admin()("GET", "/admin/state")["timings"] if x.get("consumer_id") == cid]
        out["train_cpu_s"] = sum(x.get("train_cpu_s") or 0 for x in t)


def e16_dee_impact(run, P):
    """User-plane KPIs of the UPF under: B0 no NWDAF-AIaaS (manager and DEE stopped), idle (both running, admitted),
    active (DEE executing windows: inference + MEP reports + FA feedback), heavy (continuous in-DEE inference at its
    CPU quota + a concurrent training job at the manager). Order randomised per repetition."""
    import threading
    C = P["operational"]["dee_impact"]
    rng = np.random.default_rng(C["seed"])
    rows, ip = [], ue_ip()

    def ensure(up: bool):
        aiaas_up() if up else aiaas_down()

    stop = threading.Event()

    for rep in range(C["repetitions"]):
        order = list(rng.permutation(C["conditions"]))
        for cond in order:
            ensure(cond != "B0_no_aiaas")
            stop.clear()
            th = []
            if cond == "active":
                th = [threading.Thread(target=active_load, args=(stop,))]
            elif cond == "heavy":
                th = [threading.Thread(target=heavy_load, args=(stop,)), threading.Thread(target=heavy_train)]
            for t in th:
                t.start()
            time.sleep(3 if th else 1)
            cpu0 = {c: _cpu(c) for c in ("upf", "gnb", "ue")}
            k = _upf_probe(rep, ip, run.dir)
            cpu1 = {c: _cpu(c) for c in ("upf", "gnb", "ue")} | ({"dee": _cpu("dee-upf"), "mgmt": _cpu("nwdaf-aiaas")}
                                                               if cond != "B0_no_aiaas" else {})
            stop.set()
            for t in th:
                t.join(timeout=1800)
            rows.append({"rep": rep, "condition": cond} | k | {f"cpu_{c}_pct": v for c, v in cpu1.items()}
                        | {f"cpu_{c}_pct_start": v for c, v in cpu0.items()})
            print(f"  rep{rep} {cond:12s} rtt_p50={k['rtt_p50_ms']:.3f} p99={k['rtt_p99_ms']:.3f} udp_loss={k['udp40_loss_pct']} "
                  f"tcp={k['tcp_mbps']:.0f}", flush=True)
    ensure(True)
    D = pd.DataFrame(rows)
    run.save_df("raw.csv", D.drop(columns=["rtt_raw"]))
    run.save_json("rtt_raw.json", D[["rep", "condition", "rtt_raw"]].to_dict("records"))
    run.save_json("evidence_images.json", images())
    g = D.groupby("condition")[["rtt_p50_ms", "rtt_p99_ms", "udp40_loss_pct", "udp40_jitter_ms", "tcp_mbps"]].agg(["mean", "std"]).round(3)
    return D.drop(columns=["rtt_raw"]), {"rows": len(D), "table": g.to_dict().__repr__()[:2500]}


# ---------------------------------------------------------------------------------------------------- E24
def e24_analyticsinfo(run, P):
    """Nnwdaf_AnalyticsInfo (TS 29.520 subset, NF_LOAD) on the 5G testbed. An AnLF-like consumer on the SBI network
    discovers the NWDAF through the NRF by service name, obtains an nnwdaf-analyticsinfo token, and requests NF_LOAD
    analytics while the DEE in the UPF namespace runs the live lifecycle on a measured UPF trace. Checks: discovery,
    HTTP/2 + mTLS, response semantics (200/204/400/401/403) and 3GPP schema conformance of every body; the exposed
    forecasts are compared with the UPF load measured afterwards in the same window."""
    import ssl as _ssl

    from nwdaf import analyticsinfo as ai
    from nwdaf.nrf import discover
    from nwdaf.oas_check import validate
    C, T = P["audit"]["e24"], P["operational"]["telemetry"]
    tdir = _latest_traces(P)
    sec = ROOT / "deployment" / "secrets"
    rows, checks = [], []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)[:300]})

    st, ver, d = nrf_get("/nnrf-disc/v1/nf-instances", **{"target-nf-type": "NWDAF", "requester-nf-type": "NEF",
                                                          "service-names": "nnwdaf-analyticsinfo"})
    run.save_json("discovery_analyticsinfo.json", d)
    prof = d["nfInstances"][0] if d and d.get("nfInstances") else {}
    chk("nrf_discovery_by_service_name", st == 200 and prof, f"HTTP {st} {ver}")
    chk("profile_services_equal_implemented", sorted(x["serviceName"] for x in prof.get("nfServices", [])) == ["nnwdaf-analyticsinfo"],
        [x["serviceName"] for x in prof.get("nfServices", [])])
    chk("nwdafInfo_retained_by_nrf", "nwdafInfo" in prof, "Open5GS v2.8.0 NRF has no NwdafInfo handling" if "nwdafInfo" not in prof else "")
    api_root = discover(NRF, "NEF")
    ctx = _ssl.create_default_context(cafile=str(sec / "ca.crt"))
    ctx.load_cert_chain(str(sec / "runner.crt"), str(sec / "runner.key"))
    cs = (sec / "client_secret").read_text().strip()
    with httpx.Client(base_url=api_root, http2=True, verify=ctx, timeout=30, trust_env=False) as c:
        tok = c.post("/oauth2/token", json={"client_id": "anlf-1", "client_secret": cs, "scope": ai.SCOPE}).json()["access_token"]
        tok_mep = c.post("/oauth2/token", json={"client_id": "anlf-1", "client_secret": cs, "scope": "nnwdaf-aiaas-mep"}).json()["access_token"]
        H = {"Authorization": f"Bearer {tok}"}
        url = "/nnwdaf-analyticsinfo/v1/analytics"
        ef = json.dumps({"nfTypes": ["UPF"]})

        def q(params, headers=H):
            t0 = time.perf_counter(); r = c.get(url, params=params, headers=headers); return r, (time.perf_counter() - t0) * 1e3

        admin()("POST", "/admin/reset", json={"policy": "proposed", "seed": C["seed"]})
        r, _ = q({"event-id": "NF_LOAD", "event-filter": ef})
        chk("no_content_before_any_forecast", r.status_code == 204, r.status_code)
        sc = C["scenario"]
        rel = (tdir / f"upf_{sc}_{T['seed']}.measured.npy").relative_to(RESULTS)
        a = httpx.post(f"{DEE_UPF}/setup", timeout=1800, json={"scenario": f"series:/results/{rel}", "seed": C["seed"], "n_windows": T["windows"],
                                                                "history": T["history"], "key": f"e24-{C['seed']}"}).json()
        chk("dee_admitted", a.get("job_state") in ("PUBLISHED", "REUSED"), a.get("job_state"))
        load = np.load(tdir / f"upf_{sc}_{T['seed']}.measured.npy").astype(float)
        load = load[-(T["history"] + T["windows"]) * 60:]
        bodies_ok, lat = True, []
        prev_uri = a.get("model_uri")
        for w in range(T["windows"]):
            rr = httpx.post(f"{DEE_UPF}/run", json={"start": w, "stop": w + 1}, timeout=600).json()[0]
            r, ms = q({"event-id": "NF_LOAD", "event-filter": ef})
            lat.append(ms)
            body = r.json() if r.status_code == 200 else None
            errs = validate(body, "TS29520_Nnwdaf_AnalyticsInfo.yaml", "AnalyticsData") if body else []
            bodies_ok &= not errs
            promoted = rr.get("active_uri") != prev_uri; prev_uri = rr.get("active_uri")
            info = body["nfLoadLevelInfos"][0] if body else {}
            truth = load[(T["history"] + w) * 60:(T["history"] + w + 1) * 60]
            rows.append({"window": w, "status": r.status_code, "http_version": r.http_version, "latency_ms": ms,
                         "active_uri": rr.get("active_uri"), "promotion_in_window": promoted,
                         "nfLoadLevelAverage": info.get("nfLoadLevelAverage"), "nfLoadLevelpeak": info.get("nfLoadLevelpeak"),
                         "confidence": info.get("confidence"), "measured_mean_pct": 100 * truth.mean(),
                         "measured_peak_pct": 100 * truth.max(), "schema_errors": "; ".join(errs)[:200]})
        D = pd.DataFrame(rows)
        chk("responses_http2", (D.http_version == "HTTP/2").all(), D.http_version.value_counts().to_dict())
        # 204 is expected only in the window in which a promotion is decided: the FA resets per-model observations at
        # activation, so no forecast of the new model exists until its first runtime report; the new model first
        # serves the next window (promotion_in_window marks the first window served by a new model)
        nc = D[D.status == 204]
        prom = set(D[D.promotion_in_window].window)
        chk("200_except_204_at_promotion", set(D.status) <= {200, 204} and all(w + 1 in prom for w in nc.window),
            f"200: {(D.status == 200).sum()}, 204: {len(nc)} (windows {nc.window.tolist()}), promotions: {int(D.promotion_in_window.sum())}")
        chk("all_200_bodies_schema_valid_TS29520", bodies_ok, D.schema_errors.replace("", np.nan).dropna().head(2).tolist())
        r1, _ = q({"event-id": "NF_LOAD", "event-filter": json.dumps({"nfTypes": ["AMF"]})})
        chk("filter_no_match_204", r1.status_code == 204, r1.status_code)
        for params, cause in (({}, "MANDATORY_QUERY_PARAM_MISSING"), ({"event-id": "UE_MOBILITY"}, "INVALID_QUERY_PARAM"),
                              ({"event-id": "NF_LOAD", "ana-req": json.dumps({"startTs": ai.iso(time.time() - 600), "endTs": ai.iso(time.time() + 600)})},
                               "BOTH_STAT_PRED_NOT_ALLOWED"),
                              ({"event-id": "NF_LOAD", "ana-req": json.dumps({"startTs": ai.iso(time.time() - 600), "endTs": ai.iso(time.time() - 60)})},
                               "UNAVAILABLE_DATA")):
            r2, _ = q(params)
            pe = validate(r2.json(), "TS29571_CommonData.yaml", "ProblemDetails") if r2.status_code == 400 else ["not 400"]
            chk(f"400_{cause}", r2.status_code == 400 and r2.json().get("cause") == cause and not pe, f"{r2.status_code} {r2.text[:120]}")
        r3, _ = q({"event-id": "NF_LOAD"}, headers={})
        chk("no_token_401", r3.status_code == 401, r3.status_code)
        r4, _ = q({"event-id": "NF_LOAD"}, headers={"Authorization": f"Bearer {tok_mep}"})
        chk("wrong_scope_403", r4.status_code == 403, r4.status_code)
    try:
        plain = httpx.get(f"http://10.55.0.40:8443{url}", params={"event-id": "NF_LOAD"}, timeout=5)
        chk("cleartext_refused", False, plain.status_code)
    except httpx.HTTPError as e:
        chk("cleartext_refused", True, type(e).__name__)
    D = pd.DataFrame(rows)
    run.save_df("windows.csv", D)
    K = pd.DataFrame(checks); run.save_df("checks.csv", K)
    # forecast quality of the exposed analytics: window w's forecast vs the load measured in window w
    v = D.dropna(subset=["nfLoadLevelAverage"])
    err = (v.nfLoadLevelAverage - v.measured_mean_pct).abs()
    s = {"checks": len(K), "passed": int(K.passed.sum()), "failed": K[~K.passed].check.tolist(),
         "windows": len(D), "latency_ms_p50": float(np.percentile(D.latency_ms, 50)), "latency_ms_p95": float(np.percentile(D.latency_ms, 95)),
         "exposed_vs_measured_mae_pct": float(err.mean()), "exposed_vs_measured_corr": float(np.corrcoef(v.nfLoadLevelAverage, v.measured_mean_pct)[0, 1]),
         "mean_confidence": float(v.confidence.mean())}
    run.save_json("evidence_images.json", images())
    return K, s
