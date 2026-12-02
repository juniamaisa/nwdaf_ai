"""V3 final-audit experiments (2026-11-29). L3 = DEE sidecar in the UPF namespace + management NF on the 5GC SBI
network (deployment/5gc running); L1 = in-process framework. Parameters: config/experiments.yaml, profile paper, key
`audit`. Seeds reuse the V3 partitions of the experiments being audited (E15: 4201-4203, E18: 4401-4403, E19: 4501-4503)
so that results are comparable with the audited runs; no parameter is tuned on outcomes.

E15L  live lifecycle on the measured UPF traces for every policy, with violation decomposition by lifecycle phase
E16B  training interference under unrestricted, CPU-quota and CPU-set-isolated execution
E18D  feedback batching measured against the deployed management NF (cgroup CPU, requests, bytes, age, reaction)
E19X  revocation grid extended over revocation time (L1); formal counterpart in protocols/formal/LeaseRevocation.tla
"""
from __future__ import annotations

from nwdaf.common import PROJECT, RESULTS
import json
import os
import re
import threading
import time

import httpx
import numpy as np
import pandas as pd

from experiments.operational import (DEE_UPF, ROOT, _latest_traces, _upf_probe, active_load, admin, aiaas_down, aiaas_up,
                                     heavy_load, heavy_train, images, sh, ue_ip)

MGMT, DEE = f"{PROJECT}-nwdaf-aiaas-1", f"{PROJECT}-dee-upf-1"
ADAPT = ("RETRAIN_MODEL", "CHANGE_MODEL_VARIANT", "ROLLBACK_MODEL", "DEPLOY_MODEL")


def cpu_ns(container: str) -> int:
    """Cumulative CPU time (ns) of a container's cgroup. Host view on cgroup v1 (as on the paper host); otherwise the
    same counter read inside the container's cgroup namespace (cgroup v2 cpu.stat usage_usec, or v1 cpuacct.usage)."""
    cid = sh(f"docker inspect -f '{{{{.Id}}}}' {container}", check=True).stdout.strip()
    host_v1 = f"/sys/fs/cgroup/cpuacct/docker/{cid}/cpuacct.usage"
    if os.path.exists(host_v1):
        return int(open(host_v1).read())
    out = sh(f"docker exec {container} sh -c 'cat /sys/fs/cgroup/cpu.stat 2>/dev/null || cat /sys/fs/cgroup/cpuacct/cpuacct.usage'",
             check=True).stdout
    m = re.search(r"usage_usec (\d+)", out)
    return int(m.group(1)) * 1000 if m else int(out.split()[0])


def net_bytes(container: str, iface="eth0") -> int:
    out = sh(f"docker exec {container} cat /sys/class/net/{iface}/statistics/rx_bytes /sys/class/net/{iface}/statistics/tx_bytes").stdout.split()
    return sum(int(x) for x in out)


def live_run(trace_rel, seed, n, hist, policy="proposed", overrides=None, dee_overrides=None, key=""):
    """One live lifecycle run of consumer upf-1 (DEE in the UPF namespace) on a measured series, from an empty registry.
    Returns windows, decisions, timings, DEE stats and the management NF's CPU/bytes over the operational windows."""
    adm = admin()
    adm("POST", "/admin/reset", json={"policy": policy, "seed": seed, **({"overrides": overrides} if overrides else {})})
    t0 = time.time()
    a = httpx.post(f"{DEE_UPF}/setup", timeout=1800, json={"scenario": f"series:/results/{trace_rel}", "seed": seed, "n_windows": n,
                                                            "history": hist, "key": key or f"{policy}-{seed}",
                                                            "dee_overrides": dee_overrides or {}}).json()
    assert a.get("job_state") in ("PUBLISHED", "REUSED"), a
    adm_s = time.time() - t0
    c0, b0, w0 = cpu_ns(MGMT), net_bytes(MGMT), time.time()
    rows = []
    for s0 in range(0, n, 12):
        rows += httpx.post(f"{DEE_UPF}/run", json={"start": s0, "stop": min(s0 + 12, n)}, timeout=3600).json()
    c1, b1, w1 = cpu_ns(MGMT), net_bytes(MGMT), time.time()
    st = adm("GET", "/admin/state")
    stats = httpx.get(f"{DEE_UPF}/stats", timeout=30).json()
    dec = pd.DataFrame([d for d in st["decisions"] if d["action"] != "CONTINUE_EXECUTION"])
    tim = pd.DataFrame(st["timings"])
    meta = {"admission": {k: a.get(k) for k in ("job_state", "model_uri", "time_to_deploy_s", "http_version")}, "admission_wall_s": adm_s,
            "mgmt_cpu_s": (c1 - c0) / 1e9, "mgmt_net_bytes": b1 - b0, "ops_wall_s": w1 - w0, "dee": stats["dee"],
            "flush_log": stats.get("flush_log", []), "policy": st["policy"]}
    return pd.DataFrame(rows), dec, tim, meta


def phases(df, dec, cps):
    """Classify every violated window by lifecycle phase: until the first adaptation decision after the most recent
    change point (detection), decision -> candidate installed (training, validation, publication), candidate -> promoted
    (rollout), and after promotion (residual). Windows with no pending adaptation are 'no adaptation'."""
    viol = df[df.sla_violation.astype(bool)].window.tolist()          # unserved windows are violations (session.py)
    ad = sorted(dec[dec.action.isin(("RETRAIN_MODEL", "CHANGE_MODEL_VARIANT"))].window_id.tolist()) if len(dec) else []
    act = df.set_index("window").active_uri; cand = df.set_index("window").candidate_uri
    eps = []
    for wd in ad:
        after = df[df.window > wd]
        wc = next((int(w) for w, c in zip(after.window, after.candidate_uri) if isinstance(c, str)), None)
        a0 = act.get(wd)
        wp = next((int(w) for w, u in zip(after.window, after.active_uri) if isinstance(u, str) and u != a0), None)
        eps.append((wd, wc, wp))
    out = {"detection": 0, "training_validation": 0, "rollout": 0, "after_promotion": 0, "no_adaptation": 0}
    for w in viol:
        lab = "no_adaptation"
        prev_cp = max([c for c in cps if c <= w], default=None)
        nxt = [e for e in eps if e[0] >= (prev_cp if prev_cp is not None else -1)]
        if nxt and w < nxt[0][0]:
            lab = "detection"
        for wd, wc, wp in eps:
            if w >= wd:
                if wc is not None and w < wc or (wc is None and (wp is None or w < wp)):
                    lab = "training_validation"
                elif wp is not None and w < wp:
                    lab = "rollout"
                elif wp is not None:
                    lab = "after_promotion"
        out[lab] += 1
    return out


# ---------------------------------------------------------------------------------------------------- E15L
def e15_live(run, P):
    from experiments.adaptation import change_points, frozen_v2
    C, T = P["audit"]["e15_live"], P["operational"]["telemetry"]
    tdir = _latest_traces(P)
    fz = frozen_v2()
    pols = [("static", None, "B1_static"), ("periodic", None, "B3_periodic"), ("threshold", None, "B2_threshold"),
            ("proposed", None, "P_idlm-v1")] + ([(fz[0], fz[1], "P_idlm-v2")] if fz else [])
    rows, W, D = [], [], []
    for sc in C["scenarios"]:
        rel = (tdir / f"upf_{sc}_{T['seed']}.measured.npy").relative_to(RESULTS)
        cps = change_points("load_prediction", sc, T["windows"])
        for sd in C["seeds"]:
            for pol, ov, lab in pols:
                df, dec, tim, meta = live_run(rel, sd, T["windows"], T["history"], pol, ov, key=f"e15l-{sc}-{lab}-{sd}")
                ph = phases(df, dec, cps)
                tr = tim[tim.get("trigger", pd.Series(dtype=str)) != "consumer"] if len(tim) else tim
                r = {"trace": sc, "label": lab, "seed": sd, "svr": float(df.sla_violation.astype(bool).mean()),
                     "mean_mae": float(df.mae.mean()), "served_fraction": float(df.served.mean()),
                     "trainings_after_admission": int(len(tr)), "train_cpu_s": float(tr.train_cpu_s.sum()) if len(tr) else 0.0,
                     "T_training_s": float(tr.T_training.sum()) if len(tr) and "T_training" in tr else 0.0,
                     "model_swaps": meta["dee"].get("swaps"), "adaptation_decisions": int(dec.action.isin(ADAPT).sum()) if len(dec) else 0,
                     "mgmt_cpu_s": meta["mgmt_cpu_s"], "mgmt_net_bytes": meta["mgmt_net_bytes"],
                     "time_to_deploy_s": meta["admission"]["time_to_deploy_s"]} | {f"viol_{k}": v for k, v in ph.items()}
                rows.append(r); W.append(df.assign(trace=sc, label=lab, seed=sd))
                if len(dec):
                    D.append(dec.assign(trace=sc, label=lab, seed=sd))
                print(f"  E15L {sc:9s} {lab:13s} seed={sd} svr={r['svr']:.3f} trainings={r['trainings_after_admission']} "
                      f"phases={ph}", flush=True)
    S = pd.DataFrame(rows)
    run.save_df("runs.csv", S); run.save_df("windows", pd.concat(W, ignore_index=True))
    if D:
        run.save_df("decisions", pd.concat(D, ignore_index=True).astype(str))
    run.save_json("evidence_images.json", images())
    g = S.groupby(["trace", "label"])[["svr", "trainings_after_admission", "train_cpu_s", "mgmt_cpu_s"]].mean().round(3)
    return S, {"runs": len(S), "table": g.to_dict(orient="index").__repr__()[:2500]}


# ---------------------------------------------------------------------------------------------------- E16B
CORE = ["upf", "gnb", "ue", "dn"]


def _set_resources(cond):
    """Apply the execution condition with docker update (reverted by 'reset')."""
    allc = "0-1"
    for c in CORE + ["nwdaf-aiaas", "dee-upf"]:
        sh(f"docker update --cpuset-cpus {allc} {PROJECT}-{c}-1")
    sh(f"docker update --cpus 1.0 {MGMT}"); sh(f"docker update --cpus 0.5 {DEE}")
    if cond == "heavy_unrestricted":
        sh(f"docker update --cpus 2.0 {MGMT}")
    elif cond == "heavy_quota":
        sh(f"docker update --cpus 0.5 {MGMT}"); sh(f"docker update --cpus 0.25 {DEE}")
    elif cond == "heavy_isolated":
        for c in CORE:
            sh(f"docker update --cpuset-cpus 0 {PROJECT}-{c}-1")
        for c in ("nwdaf-aiaas", "dee-upf"):
            sh(f"docker update --cpuset-cpus 1 {PROJECT}-{c}-1")


def e16_isolation(run, P):
    C = P["audit"]["e16_isolation"]
    rng = np.random.default_rng(C["seed"])
    ip, rows = ue_ip(), []
    names = {c: f"{PROJECT}-{c}-1" for c in CORE}
    for rep in range(C["repetitions"]):
        for cond in list(rng.permutation(C["conditions"])):
            if cond == "B0_no_aiaas":
                aiaas_down(); _set_resources("reset_core")
            else:
                aiaas_up(setup=True); _set_resources(cond)
            stop, info, th = threading.Event(), {}, []
            if cond != "B0_no_aiaas":
                th = [threading.Thread(target=heavy_load, args=(stop,)), threading.Thread(target=heavy_train, args=(info,))]
            for t in th:
                t.start()
            time.sleep(3 if th else 1)
            live = {k: v for k, v in names.items()} | ({"mgmt": MGMT, "dee": DEE} if th else {})
            c0, t0 = {k: cpu_ns(v) for k, v in live.items()}, time.time()
            k = _upf_probe(rep, ip, run.dir)
            c1, t1 = {k_: cpu_ns(v) for k_, v in live.items()}, time.time()
            stop.set()
            for t in th:
                t.join(timeout=1800)
            cpu = {f"cpu_{n}_pct": 100 * (c1[n] - c0[n]) / 1e9 / (t1 - t0) for n in live}
            rows.append({"rep": rep, "condition": cond} | k | cpu | {"probe_s": t1 - t0, "training_wall_s": info.get("admission_wall_s"),
                                                                    "training_cpu_s": info.get("train_cpu_s")})
            print(f"  E16B rep{rep} {cond:18s} p50={k['rtt_p50_ms']:.3f} p99={k['rtt_p99_ms']:.3f} udp_loss={k['udp40_loss_pct']} "
                  f"tcp={k['tcp_mbps']:.0f} train_s={info.get('admission_wall_s')}", flush=True)
    _set_resources("reset_core"); aiaas_up(setup=True)
    D = pd.DataFrame(rows)
    run.save_df("raw.csv", D.drop(columns=["rtt_raw"]))
    run.save_json("rtt_raw.json", D[["rep", "condition", "rtt_raw"]].to_dict("records"))
    run.save_json("evidence_images.json", images())
    g = D.groupby("condition")[["rtt_p50_ms", "rtt_p99_ms", "udp40_loss_pct", "tcp_mbps", "training_wall_s"]].mean().round(3)
    return D.drop(columns=["rtt_raw"]), {"rows": len(D), "table": g.to_dict(orient="index").__repr__()[:2500]}


# ---------------------------------------------------------------------------------------------------- E18D
def e18_direct(run, P):
    """Batch 1, fixed batch 16, batch 16 + urgent flush + age bound 8, against the deployed management NF. CPU is
    measured twice: with policy 'static' (no adaptation: pure feedback/ingestion cost) and with idlm-v1 (quality,
    reaction, and total management CPU including any retraining)."""
    from experiments.adaptation import change_points
    C, T = P["audit"]["e18_direct"], P["operational"]["telemetry"]
    tdir = _latest_traces(P)
    rows = []
    for sc in C["scenarios"]:
        rel = (tdir / f"upf_{sc}_{T['seed']}.measured.npy").relative_to(RESULTS)
        cps = change_points("load_prediction", sc, T["windows"])
        for sd in C["seeds"]:
            for b, u, age in [tuple(x) for x in C["configs"]]:
                for pol in ("static", "proposed"):
                    dee = {"report_batch": b, "urgent_flush": bool(u), "max_report_age_windows": age}
                    df, dec, tim, meta = live_run(rel, sd, T["windows"], T["history"], pol, dee_overrides=dee,
                                                  key=f"e18d-{sc}-{b}-{u}-{pol}-{sd}")
                    fl = sorted(meta["flush_log"])
                    arr = [next((f for f in fl if f >= w), T["windows"]) for w in range(T["windows"])]
                    age_w = float(np.mean([a_ - w for w, a_ in enumerate(arr)]))
                    made = sorted(next((f for f in fl if f >= w), T["windows"]) for w in
                                  (dec[dec.action.isin(("RETRAIN_MODEL", "CHANGE_MODEL_VARIANT"))].window_id if len(dec) else []))
                    react = [next((m - cp for m in made if m >= cp), np.nan) for cp in cps]
                    tr = tim[tim.trigger != "consumer"] if len(tim) and "trigger" in tim else tim
                    st = meta["dee"]
                    r = {"trace": sc, "seed": sd, "batch": b, "urgent_flush": bool(u), "max_age": age, "policy": pol,
                         "svr": float(df.sla_violation.astype(bool).mean()), "mgmt_cpu_s": meta["mgmt_cpu_s"],
                         "train_cpu_s": float(tr.train_cpu_s.sum()) if len(tr) else 0.0,
                         "requests": st.get("posts"), "reports": st.get("reports_sent"), "payload_bytes": st.get("report_payload_bytes"),
                         "mgmt_net_bytes": meta["mgmt_net_bytes"], "feedback_age_windows": age_w,
                         "reaction_windows": float(np.nanmean(react)) if cps and not all(np.isnan(react)) else np.nan,
                         "urgent_flushes": st.get("urgent_flushes"), "windows": T["windows"]}
                    r["mgmt_cpu_ms_per_window"] = 1e3 * r["mgmt_cpu_s"] / T["windows"]
                    r["mgmt_cpu_ms_per_window_excl_training"] = 1e3 * (r["mgmt_cpu_s"] - r["train_cpu_s"]) / T["windows"]
                    rows.append(r)
                    print(f"  E18D {sc} seed={sd} B={b:2d} urgent={u} {pol:8s} svr={r['svr']:.3f} cpu/w={r['mgmt_cpu_ms_per_window']:.2f}ms "
                          f"req={r['requests']} age={age_w:.2f} react={r['reaction_windows']}", flush=True)
    S = pd.DataFrame(rows)
    run.save_df("runs.csv", S)
    run.save_json("evidence_images.json", images())
    g = S.groupby(["policy", "batch", "urgent_flush"])[["svr", "mgmt_cpu_ms_per_window", "requests", "payload_bytes",
                                                         "feedback_age_windows", "reaction_windows"]].mean().round(3)
    return S, {"runs": len(S), "table": g.to_dict(orient="index").__repr__()[:3000]}


# ---------------------------------------------------------------------------------------------------- E19X (L1)
def e19_extended(run, P):
    from concurrent.futures import ProcessPoolExecutor

    from experiments.v3 import _e19_job
    C = dict(P["v3"]["revocation"]); A = P["audit"]["e19_extended"]
    pols = [("fail_open", None)] + [(f"lease_{k}", k) for k in A["leases"] if k] + [("fail_closed", 0)]
    args = []
    for ra in A["revoke_after"]:
        Ci = C | {"revoke_after": ra}
        args += [(n, k, D, True, sd, Ci) for n, k in pols for D in A["partitions"] for sd in A["seeds"]]
    out = []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for (a, r) in zip(args, ex.map(_e19_job, args)):
            out.append(r | {"revoke_after": a[5]["revoke_after"], "partition_at": a[5]["partition_at"]})
    S = pd.DataFrame(out)
    # analytical prediction (window model; sync once per window; lease k serves while failed syncs <= k)
    def pred(row):
        k = np.inf if row.lease_syncs is None or (isinstance(row.lease_syncs, float) and np.isnan(row.lease_syncs)) else row.lease_syncs
        p, D, r = row.partition_at, row.partition_windows, row.partition_at + row.revoke_after
        end_serving = min(p + k, p + D)
        return max(0, int(end_serving - r)) if r < p + D else 0
    S["predicted_unsafe"] = S.apply(pred, axis=1)
    S["matches_prediction"] = S.unsafe_windows == S.predicted_unsafe
    run.save_df("grid.csv", S)
    return S, {"runs": len(S), "all_match_prediction": bool(S.matches_prediction.all()),
               "mismatches": S[~S.matches_prediction][["policy", "partition_windows", "revoke_after", "unsafe_windows", "predicted_unsafe"]].head(10).to_dict("records").__repr__()}
