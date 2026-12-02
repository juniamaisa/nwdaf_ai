"""V3 experiments that target the V2 scientific limitations.

E17 resource-constrained variant selection (L3: DEE in the UPF namespace, CPU quota changed at run time)
E18 feedback batching, freshness and urgent flush vs adaptation quality and management cost (L1)
E19 revocation consistency vs availability under DEE<->management partitions (L1 grid + L3 live check)
E20 NWDAF-MLOps functional equivalent (remote inference + periodic retraining) vs NWDAF-AIaaS (derived from E15/E03)
E23 canary_v2 with a power-derived n_max on a new held-out seed partition (L1, a-priori parameters)
All parameters are fixed in config/experiments.yaml before execution; no parameter is tuned on the reported seeds.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from nwdaf.common import PROJECT, RESULTS, ROOT, load_yaml


def seeds(name):
    return list(load_yaml("experiments.yaml")["seed_partitions"][name])


# ============================================================================================== E17 (L3)
def e17_resources(run, P):
    """Consumer upf-1 (DEE in the UPF namespace) requests the heavier family mlp_wide with a lighter variant (mlp)
    in its catalogue (training.variants). After `switch_at` windows the DEE CPU quota is reduced (docker update), as
    when a co-located NF claims the CPU. Runtime constraint: p95 in-DEE latency <= 2 ms (UC3 intent). Policies:
    static (no adaptation) vs proposed (idlm-v1: runtime-only violation -> CHANGE_MODEL_VARIANT to a lighter variant)."""
    import httpx

    from experiments.cluster import Stack
    from experiments.operational import DEE_UPF, MGMT_URL, _latest_traces, images, sh
    C = P["v3"]["resources"]
    T = P["operational"]["telemetry"]
    tr = (_latest_traces(P) / f"upf_stationary_{T['seed']}.measured.npy").relative_to(RESULTS)
    adm_c = Stack.admin_client_for(MGMT_URL)
    rows, summ = [], []
    for sd in C["seeds"]:
        for pol in C["policies"]:
            for quota in C["quotas"]:
                sh(f"docker update --cpus {C['base_cpus']} {PROJECT}-dee-upf-1", check=True)
                adm_c("POST", "/admin/reset", json={"policy": pol, "seed": sd})
                a = httpx.post(f"{DEE_UPF}/setup", timeout=1800, json={
                    "scenario": f"series:/results/{tr}", "seed": sd, "n_windows": C["windows"], "history": T["history"],
                    "key": f"e17-{pol}-{quota}-{sd}", "measure_every": 1,
                    "intent_overrides": {"training": {"family": "mlp_wide", "variants": ["mlp"]},
                                         "constraints": {"max_memory_mb": C.get("max_memory_mb", 32)}}}).json()
                assert a.get("job_state") in ("PUBLISHED", "REUSED"), a
                st0 = adm_c("GET", "/admin/state")
                cat = {x["model_uri"]: x for x in st0["artifacts"]}
                out = []
                for w in range(C["windows"]):
                    if w == C["switch_at"]:
                        sh(f"docker update --cpus {quota} {PROJECT}-dee-upf-1", check=True)
                    r_ = httpx.post(f"{DEE_UPF}/run", json={"start": w, "stop": w + 1}, timeout=600).json()
                    out += [x | {"t_wall": time.time()} for x in r_]
                df = pd.DataFrame(out).assign(policy=pol, quota=quota, seed=sd)
                st1 = adm_c("GET", "/admin/state")
                dec = [d for d in st1["decisions"] if d["action"] != "CONTINUE_EXECUTION"]
                tag = f"{pol}_{quota}_{sd}"
                run.save_json(f"evidence/decisions_{tag}.json", st1["decisions"])
                run.save_json(f"evidence/catalogue_{tag}.json", {"artifacts": st1["artifacts"], "deployments": st1["deployments"],
                                                                  "timings": st1["timings"], "admission": a})
                after = df[df.window >= C["switch_at"]]
                chg = [d for d in dec if d["action"] == "CHANGE_MODEL_VARIANT"]
                first_chg = min((d["window_id"] for d in chg), default=None)
                resolved = None
                if first_chg is not None:
                    rv = after[after.window > first_chg].runtime_violation.fillna(False).astype(bool).to_numpy()
                    resolved = next((i for i in range(len(rv) - 2) if not rv[i:i + 3].any()), None)
                summ.append({"policy": pol, "quota": quota, "seed": sd, "admission": a.get("model_uri"),
                             "catalogue": ",".join(f"{u.rsplit('/', 2)[-2]}/{u.rsplit('/', 1)[1]}:{x['state']}" for u, x in cat.items()),
                             "p95_before_ms": float(df[df.window < C["switch_at"]].p95_latency_ms.median()),
                             "p95_after_ms": float(after.p95_latency_ms.median()),
                             "runtime_violation_rate_after": float(after.runtime_violation.fillna(False).astype(bool).mean()),
                             "quality_violation_rate_after": float(after.sla_violation.astype(bool).mean()),
                             "variant_changes": len(chg), "first_change_window": first_chg,
                             "windows_to_resolve_after_change": resolved,
                             "final_active": df.active_uri.dropna().iloc[-1] if df.active_uri.notna().any() else None,
                             "actions": json.dumps(pd.Series([d["action"] for d in dec]).value_counts().to_dict())})
                rows.append(df)
                print(f"  E17 {pol:8s} quota={quota} seed={sd}: p95 {summ[-1]['p95_before_ms']:.3f}->{summ[-1]['p95_after_ms']:.3f} "
                      f"rv_after={summ[-1]['runtime_violation_rate_after']:.2f} changes={len(chg)}", flush=True)
    sh(f"docker update --cpus {C['base_cpus']} {PROJECT}-dee-upf-1")
    S = pd.DataFrame(summ)
    run.save_df("runs.csv", S); run.save_df("windows", pd.concat(rows, ignore_index=True))
    run.save_json("evidence_images.json", images())
    g = S.groupby(["policy", "quota"])[["p95_after_ms", "runtime_violation_rate_after", "variant_changes"]].mean().round(3)
    return S, {"runs": len(S), "table": g.to_dict(orient="index").__repr__()[:2000]}


# ============================================================================================== E18 (L1)
E04_COST_MS = {"per_post": 2.45, "per_report": 0.18}   # V2 E04 measured management CPU cost (L2, HTTP/2+mTLS)


def _e18_job(a):
    import logging
    import warnings
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    from experiments.adaptation import adaptation_metrics
    from experiments.testbed import run_adaptation
    sc, sd, batch, urgent, age, n = a
    dee = {"report_batch": batch, "urgent_flush": urgent, "max_report_age_windows": age}
    df, s, tb, dec = run_adaptation("load_prediction", "proposed", sc, sd, n_windows=n, history=168, cfg_overrides={"dee": dee})
    st = dict(tb.last_dee.stats)
    flushes = list(tb.last_dee.flush_log)
    tb.close()
    dec = dec[dec.action != "CONTINUE_EXECUTION"] if len(dec) else dec
    # decisions are keyed by the window of the report that triggered them; the manager could only act when that
    # report arrived, i.e. at the first flush at or after it (L1 is synchronous: decision made during the POST)
    from experiments.adaptation import ADAPT_ACTIONS, change_points
    made = sorted(next((f for f in flushes if f >= w), n) for w in (dec[dec.action.isin(ADAPT_ACTIONS)].window_id if len(dec) else []))
    cps = change_points("load_prediction", sc, n)
    react = [next((m - cp for m in made if m >= cp), np.nan) for cp in cps]
    s = s | adaptation_metrics(df, dec, "load_prediction", sc, n) | {
        "batch": batch, "urgent_flush": urgent, "max_age": age, "posts": st["posts"], "urgent_flushes": st["urgent_flushes"],
        "posts_per_window": st["posts"] / n,
        "reaction_delay_windows": float(np.nanmean(react)) if cps and not all(np.isnan(react)) else np.nan, "reports_per_post": st["reports_sent"] / max(st["posts"], 1),
        "mgmt_cpu_ms_per_window_model": (E04_COST_MS["per_post"] * st["posts"] + E04_COST_MS["per_report"] * st["reports_sent"]) / n}
    return s


def e18_batching(run, P):
    from concurrent.futures import ProcessPoolExecutor
    C = P["v3"]["batching"]
    cfgs = [(b, u, C["max_age"] if u else None) for b in C["batches"] for u in (False, True)]
    args = [(sc, sd, b, u, age, C["windows"]) for sc in C["scenarios"] for sd in seeds("e18")[: C["n_seeds"]] for b, u, age in cfgs]
    out = []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for s in ex.map(_e18_job, args):
            out.append(s)
            print(f"  E18 {s['scenario']:9s} seed={s['seed']} B={s['batch']:2d} urgent={s['urgent_flush']!s:5s} svr={s['svr']:.3f} "
                  f"react={s.get('reaction_delay_windows')} posts/w={s['posts_per_window']:.2f}", flush=True)
    S = pd.DataFrame(out)
    run.save_df("runs.csv", S)
    g = S.groupby(["scenario", "batch", "urgent_flush"])[["svr", "reaction_delay_windows", "posts_per_window",
                                                         "mgmt_cpu_ms_per_window_model"]].mean().round(3)
    return S, {"runs": len(S), "table": g.to_dict(orient="index").__repr__()[:2500],
               "_notes": "management CPU per window is a model: V2 E04 measured per-POST and per-report costs x counted POSTs/reports."}


# ============================================================================================== E19
def _e19_trial(policy_name, lease, D, revoke, sd, C):
    from dee.session import ConsumerSession
    from experiments.testbed import Testbed
    tb = Testbed("static", seed=sd, cfg_overrides={"dee": {"lease_syncs": lease}})
    cid = f"upf-{sd}"
    s = ConsumerSession(tb.client, tb.token(cid), tb.cfg, "load_prediction", cid, "stationary", sd, C["windows"], 168,
                        500, None, {"loss": 0.0})
    s.client = s.dee.client                         # DAaaS ingestion goes through the same (partitionable) path
    s.admit()
    uri0 = s.dee.active.uri
    p, r = C["partition_at"], C["partition_at"] + C["revoke_after"]
    revoked_at, rows = None, []
    for w in range(C["windows"]):
        s.dee.client.partitioned = p <= w < p + D
        if revoke and w == r:
            tb.fw.mlo.decommission(uri0, force=True); revoked_at = w
        row = s.step(w)
        rows.append({"window": w, "served": row["served"], "active_uri": row.get("active_uri"),
                     "partitioned": s.dee.client.partitioned})
    tb.close()
    df = pd.DataFrame(rows)
    unsafe = int(((df.window >= r) & df.served & (df.active_uri == uri0)).sum()) if revoke else 0
    part = df[df.partitioned]
    unavailable_no_rev = int((~part.served).sum()) if not revoke else None
    return {"policy": policy_name, "lease_syncs": lease, "partition_windows": D, "revocation": revoke, "seed": sd,
            "unsafe_windows": unsafe, "unavailable_in_partition": int((~part.served).sum()),
            "unavailable_without_revocation": unavailable_no_rev, "served_fraction": float(df.served.mean())}


def _e19_job(a):
    import logging
    import warnings
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    return _e19_trial(*a)


def e19_revocation(run, P):
    """L1 grid with the real DEE/MLO code; then an L3 live check (iptables partition between the UPF namespace and
    the management NF, revocation issued during the partition)."""
    from concurrent.futures import ProcessPoolExecutor
    C = P["v3"]["revocation"]
    pols = [("fail_open", None)] + [(f"lease_{k}", k) for k in C["leases"] if k] + [("fail_closed", 0)]
    args = [(n, k, D, rv, sd, C) for n, k in pols for D in C["partitions"] for rv in (True, False) for sd in seeds("e19")[: C["n_seeds"]]]
    out = []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for s in ex.map(_e19_job, args):
            out.append(s)
    S = pd.DataFrame(out)
    run.save_df("grid.csv", S)
    g = S.groupby(["policy", "partition_windows", "revocation"])[["unsafe_windows", "unavailable_in_partition"]].mean()
    print(g.to_string(), flush=True)
    live = e19_live(run, P) if C.get("live", True) else None
    return S, {"grid_runs": len(S), "table": g.round(2).to_dict(orient="index").__repr__()[:2500],
               "live": live.to_dict(orient="records").__repr__()[:1200] if live is not None else None}


def e19_live(run, P):
    import httpx

    from experiments.cluster import Stack
    from experiments.operational import DEE_UPF, dx, sh
    C = P["v3"]["revocation"]
    adm = Stack.admin_client_for(MGMT_URL)
    rows = []
    for name, lease in (("fail_open", None), (f"lease_{C['live_lease']}", C["live_lease"])):
        adm("POST", "/admin/reset", json={"policy": "static", "seed": 1})
        a = httpx.post(f"{DEE_UPF}/setup", timeout=1800, json={"scenario": "stationary", "seed": 1, "n_windows": C["windows"],
                                                                "history": 48, "key": f"e19-{name}", "dee_overrides": {"lease_syncs": lease}}).json()
        uri0 = a["model_uri"]
        p, r, D = C["partition_at"], C["partition_at"] + C["revoke_after"], C["live_partition"]
        res = []
        for w in range(C["windows"]):
            if w == p:
                dx("upf", "iptables -I OUTPUT -d 10.55.0.40 -j DROP && iptables -I INPUT -s 10.55.0.40 -j DROP", check=True)
            if w == p + D:
                dx("upf", "iptables -D OUTPUT -d 10.55.0.40 -j DROP; iptables -D INPUT -s 10.55.0.40 -j DROP")
            if w == r:
                mid, ver = uri0.split("mrv/", 1)[1].rsplit("/v", 1)
                adm("POST", f"/mtcp/models/{mid}/decommission", json={"version": int(ver), "force": True})
            t0 = time.time()
            try:
                row = httpx.post(f"{DEE_UPF}/run", json={"start": w, "stop": w + 1}, timeout=120).json()[0]
            except httpx.HTTPError as e:
                row = {"served": None, "error": repr(e)[:100]}
            res.append({"window": w, "served": row.get("served"), "active_uri": row.get("active_uri"), "step_s": time.time() - t0})
        dx("upf", "iptables -D OUTPUT -d 10.55.0.40 -j DROP; iptables -D INPUT -s 10.55.0.40 -j DROP")
        df = pd.DataFrame(res)
        run.save_df(f"live_{name}.csv", df)
        rows.append({"policy": name, "unsafe_windows": int(((df.window >= r) & (df.served == True) & (df.active_uri == uri0)).sum()),  # noqa: E712
                     "unavailable_in_partition": int((df[(df.window >= p) & (df.window < p + D)].served != True).sum()),  # noqa: E712
                     "max_step_s": float(df.step_s.max())})
        print(f"  E19 live {rows[-1]}", flush=True)
    L = pd.DataFrame(rows)
    run.save_df("live.csv", L)
    return L


# ============================================================================================== E20
def _reference_run(exp, mode):
    from nwdaf.common import REFERENCE
    runs = sorted(d for d in (REFERENCE / mode / exp).glob("*-paper") if (d / "manifest.json").exists()
                  and json.loads((d / "manifest.json").read_text()).get("status", "").startswith("IMPLEMENTED_AND"))
    return runs[-1] if runs else None


def e20_mlops(run, P):
    """Functional equivalent of an NWDAF-MLOps deployment (centralised inference service + periodic retraining,
    no consumer-side execution) vs NWDAF-AIaaS (local inference + feedback-driven adaptation), on identical measured
    workloads. Quality and training cost: E15 replay (B3 periodic vs P idlm-v1). Inference latency: E03 L2 local vs
    remote placement. Transfer: model bytes (AIaaS) vs per-inference request bytes (MLOps). No new execution."""
    from experiments.common import latest
    e15 = latest("E15", "operational_network", "paper") or latest("E15", "operational_network")
    # E03 (L2 placement latency, V2) is not re-executed in V3: use this campaign's run if any, else the reference run
    e03 = latest("E03", "containerized", "paper") or _reference_run("E03", "containerized")
    if e15 is None or e03 is None:
        return pd.DataFrame(), {"_status": "FAILED", "_notes": "needs completed E15 (operational) and E03 (containerized) runs"}
    R = pd.read_csv(e15 / "replay_runs.csv")
    lat = pd.read_csv(e03 / "latency.csv")
    rows = []
    for lab, arch in (("B3_periodic", "MLOps-equivalent (remote inference, periodic retraining)"),
                      ("P_idlm-v1", "NWDAF-AIaaS (local inference, intent-driven adaptation)")):
        g = R[R.label == lab]
        rows.append({"architecture": arch, "label": lab, "svr": g.svr.mean(), "svr_sd": g.svr.std(),
                     "trainings": g.trainings.mean(), "train_cpu_s": g.train_cpu_s.mean(),
                     "artifact_bytes_published": g.artifact_bytes_published.mean()})
    run.save_df("comparison.csv", pd.DataFrame(rows))
    run.save_text("latency_source.txt", f"E03 run {e03.relative_to(ROOT)}\n" + lat.to_csv(index=False))
    return pd.DataFrame(rows), {"e15_run": str(e15.relative_to(ROOT)), "e03_run": str(e03.relative_to(ROOT)),
                                "table": pd.DataFrame(rows).round(4).to_dict(orient="records").__repr__()[:1500],
                                "_notes": "Functional equivalent, not the EURECOM NWDAF-MLOps code (repository unreachable: HTTP 403)."}


# ============================================================================================== E23 (L1)
def _e23_trial(a):
    import logging
    import warnings
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    import onnxruntime as ort

    from dee.session import ConsumerSession
    from experiments.testbed import Testbed
    from training.fixtures import inject
    from use_cases import load_prediction as lp
    sd, gain, G = a
    tb = Testbed("static", overrides={"rollout": "canary_v2", "ni_max_windows": G["n_max"]}, seed=sd)
    cid = f"upf-{sd}"
    n = G["pre_windows"] + G["horizon"]
    s = ConsumerSession(tb.client, tb.token(cid), tb.cfg, "load_prediction", cid, "stationary", sd, n, 168, 500)
    s.admit()
    for w in range(G["pre_windows"]):
        s.step(w)
    fx = inject(tb.fw, cid, "load_prediction", gain, "canary_v2")
    dec, w_dec = None, None
    for w in range(G["pre_windows"], n):
        s.step(w)
        ds = [d for d in tb.fw.store.decisions(cid) if d["action"] in ("DEPLOY_MODEL", "ROLLBACK_MODEL") and d["outcome"] == fx["model_uri"]]
        if ds:
            dec, w_dec = ds[0]["action"], w; break
    X = np.concatenate([s.wins[w][0] for w in range(G["pre_windows"], n)]); y = np.concatenate([s.wins[w][1] for w in range(G["pre_windows"], n)])
    base = tb.fw.store.artifact(fx["base"])
    b_inc = tb.fw.mrv.path(base["sha256"]).read_bytes()
    from training.fixtures import with_gain
    mae = {}
    for k, b in (("inc", b_inc), ("cand", with_gain(b_inc, gain))):
        se = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
        mae[k] = float(np.mean(np.abs(se.run(None, {se.get_inputs()[0].name: X.astype(np.float32)})[0].reshape(-1) - y)))
    tb.close()
    delta = tb.cfg["controller"]["ni_margin"]
    return {"seed": sd, "gain": gain, "decision": dec or "UNDECIDED", "windows_to_decision": (w_dec - G["pre_windows"] + 1) if w_dec else None,
            "oracle_mae_ratio": mae["cand"] / mae["inc"], "truth_acceptable": mae["cand"] / mae["inc"] <= 1 + delta}


def e23_canary(run, P):
    from concurrent.futures import ProcessPoolExecutor
    G = P["v3"]["canary"]
    args = [(sd, g, G) for sd in seeds("canary_v3")[: G["n_seeds"]] for g in G["gains"]]
    out = []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for r in ex.map(_e23_trial, args):
            out.append(r)
            print(f"  E23 seed={r['seed']} gain={r['gain']:.2f} -> {r['decision']} after {r['windows_to_decision']} "
                  f"(oracle {r['oracle_mae_ratio']:.3f})", flush=True)
    D = pd.DataFrame(out)
    run.save_df("decisions.csv", D)
    acc = D.decision == "DEPLOY_MODEL"
    good, bad = D.truth_acceptable, ~D.truth_acceptable
    from scipy.stats import beta

    def cp(k, n):            # Clopper-Pearson 95% interval
        return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
    fr, fa = int((~acc & good).sum()), int((acc & bad).sum())
    res = {"n_max": G["n_max"], "n_good": int(good.sum()), "n_bad": int(bad.sum()),
           "FRR": fr / max(good.sum(), 1), "FRR_ci95": cp(fr, int(good.sum())), "FAR": fa / max(bad.sum(), 1),
           "FAR_ci95": cp(fa, int(bad.sum())), "undecided": int((D.decision == "UNDECIDED").sum()),
           "median_windows_to_decision": float(D.windows_to_decision.median())}
    run.save_json("frr_far.json", res)
    return D, {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in res.items()}
