"""E02 heterogeneous lifecycle (+E10 cross-domain, emulated), E08 governed deployment, EQ FP32 vs INT8."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from experiments.testbed import Testbed, uc3_windows
from nwdaf.api import SCOPES, Framework, create_app
from nwdaf.common import make_intent, mono_ms
from training import trainer
from use_cases import check_constraints
from use_cases import cognitive_integrity as ci
from use_cases import load_prediction as lp

TERMINAL = ("PUBLISHED", "REUSED", "REJECTED", "FAILED")


def _wait(fw, rids, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout and any(fw.store.job(r)["state"] not in TERMINAL for r in rids):
        time.sleep(0.05)


def _job_times(job):
    h = {s: t for s, t in job["history"]}
    t0 = h["REQUESTED"]
    end = h.get("PUBLISHED") or h.get("REUSED") or h.get("REJECTED") or h.get("FAILED")
    ph = {}
    order = ["REQUESTED", "DATA_COLLECTION", "TRAINING", "VALIDATION", "PUBLISHED"]
    for a, b in zip(order, order[1:]):
        if a in h and b in h:
            ph[f"T_{a.lower()}_s"] = h[b] - h[a]
    return {"time_to_model_s": end - t0, **ph}


# ============================================================================== E02 (+E10)
def heterogeneous(run, P):
    from fastapi.testclient import TestClient
    from dee.runtime import DEE
    tb = Testbed(seed=11)
    fw = Framework(tb.cfg, tb.tmp / "e02", sync=False, seed=11)        # asynchronous MLO, 2 lifecycle workers
    client = TestClient(create_app(fw), raise_server_exceptions=False)
    tok = lambda c: fw.token(c, [SCOPES["mtcp"], SCOPES["mep"]])
    wins = uc3_windows("abrupt", 48, 168, 11)
    for w in range(-166, 0):
        fw.daaas.ingest("upf-core-1", "load_prediction", w, *wins[w])
    intents = {
        "ocu-upf": make_intent("cim", "ocu-upf", training={"nfs": ["upf"]}).model_dump(),
        "ocu-upf-fp32": make_intent("cim", "ocu-upf-fp32", training={"nfs": ["upf"]},
                                    execution_profile={"precision": "fp32"}, constraints={"max_memory_mb": 16}).model_dump(),
        "upf-core-1": make_intent("load", "upf-core-1", training={"window_count": 168}).model_dump(),
    }
    rows = []
    t_submit = {}
    for cid, it in intents.items():                                   # Phase A: concurrent creation
        t_submit[cid] = time.time()
        r = client.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {tok(cid)}", "Idempotency-Key": "a"})
        rows.append({"phase": "A_concurrent_creation", "consumer": cid, "service": it["service"],
                     "precision": it["execution_profile"]["precision"], "request_id": r.json()["request_id"]})
    _wait(fw, [r["request_id"] for r in rows])
    dees = {}
    for row in rows:
        job = fw.store.job(row["request_id"]); row |= {"job_state": job["state"], **_job_times(job)}
        t = mono_ms()
        d = DEE(row["consumer"], row["service"], client, tok(row["consumer"]), fw.cfg, seed=1); d.start()
        row |= {"T_deploy_s": (mono_ms() - t) / 1e3, "model_uri": d.active.uri, "load_ms": d.active.load_ms}
        row["time_to_deploy_s"] = row["time_to_model_s"] + row["T_deploy_s"]
        dees[row["consumer"]] = d
    # Phase B: arriving consumers (other NFs) -> intent-based selection / model reuse
    for nf in P["heterogeneous"]["extra_nfs"]:
        cid = f"ocu-{nf}"
        it = make_intent("cim", cid, training={"nfs": [nf]}).model_dump()
        r = client.post("/mtcp/requests", json=it, headers={"Authorization": f"Bearer {tok(cid)}", "Idempotency-Key": "b"})
        _wait(fw, [r.json()["request_id"]])
        job = fw.store.job(r.json()["request_id"])
        row = {"phase": "B_arrival_reuse", "consumer": cid, "service": "cognitive_integrity", "precision": "int8",
               "request_id": job["request_id"], "job_state": job["state"], **_job_times(job)}
        t = mono_ms()
        d = DEE(cid, "cognitive_integrity", client, tok(cid), fw.cfg, seed=2); d.start()
        row |= {"T_deploy_s": (mono_ms() - t) / 1e3, "model_uri": d.active.uri, "load_ms": d.active.load_ms}
        row["time_to_deploy_s"] = row["time_to_model_s"] + row["T_deploy_s"]
        rng = np.random.default_rng(3)
        sat = []
        for w in range(P["heterogeneous"]["windows"]):                # own-NF traffic: does the reused model satisfy?
            X, y = ci.operational_window({nf: 1.0}, 500, rng)
            out = d.process_window(w, X)
            m = ci.evaluate(y, out["served"], out["active"].manifest["threshold"])
            sat.append(all(v is True for v in check_constraints(m, it["constraints"], ("quality",)).values()))
            row.setdefault("recall", []).append(m["recall"])
        row["recall"] = float(np.mean(row["recall"])); row["sla_satisfied_windows"] = float(np.mean(sat))
        rows.append(row)
    lif = pd.DataFrame(rows)
    run.save_df("lifecycle.csv", lif)
    # E10 (emulated cross-domain): RAN/edge CIM consumer and Core load consumer under one MLO, concurrently
    fw.mlo.sync = True
    xs = []
    rng = np.random.default_rng(5)
    prev = {}
    for w in range(48):
        for cid, svc in (("ocu-upf", "cognitive_integrity"), ("upf-core-1", "load_prediction")):
            d = dees[cid]; d.sync()
            X, y = (ci.operational_window({"upf": 1.0}, 500, rng) if svc == "cognitive_integrity" else wins[w])
            out = d.process_window(w, X, measure_latency=False)
            intent = intents[cid]
            uc = ci if svc == "cognitive_integrity" else lp
            m = uc.evaluate(y, out["served"], out["active"].manifest["threshold"])
            ok = check_constraints(m, intent["constraints"], ("quality",))
            xs.append({"window": w, "consumer": cid, "domain": "RAN/edge (emulated O-CU)" if svc == "cognitive_integrity"
                       else "Core (emulated UPF)", "sla_violation": any(v is not True for v in ok.values()),
                       "active_uri": out["active"].uri})
            if cid in prev:
                fw.daaas.ingest(cid, svc, w - 1, *prev[cid]); d.ground_truth(w - 1, prev[cid][1])
            d.flush(); prev[cid] = (X, y)
    xd = pd.DataFrame(xs)
    dec = pd.DataFrame(fw.store.decisions())
    run.save_df("cross_domain_windows", xd)
    run.save_df("decisions", dec)
    acts = dec[dec.action != "CONTINUE_EXECUTION"].groupby(["consumer_id", "action"]).size().to_dict() if len(dec) else {}
    client.close(); tb.close()
    A = lif[lif.phase == "A_concurrent_creation"]; B = lif[lif.phase == "B_arrival_reuse"]
    summ = {"consumers": len(lif), "services": lif.service.nunique(), "lifecycle_completion_rate": float(lif.job_state.isin(["PUBLISHED", "REUSED"]).mean()),
            "intent_satisfaction_phaseB": float(B.sla_satisfied_windows.mean()) if len(B) else None,
            "time_to_model_s_trained_mean": float(A.time_to_model_s.mean()), "time_to_deploy_s_trained_mean": float(A.time_to_deploy_s.mean()),
            "time_to_deploy_s_reused_mean": float(B.time_to_deploy_s.mean()) if len(B) else None,
            "reuse_rate_phaseB": float((B.job_state == "REUSED").mean()) if len(B) else None,
            "E10_svr_ran": float(xd[xd.consumer == "ocu-upf"].sla_violation.mean()),
            "E10_svr_core": float(xd[xd.consumer == "upf-core-1"].sla_violation.mean()),
            "E10_actions": str(acts), "_status": "IMPLEMENTED_AND_EXECUTED",
            "_notes": "E10 executed with emulated domains (no srsRAN/FlexRIC/O-RAN interfaces): IMPLEMENTED_AND_PARTIALLY_EXECUTED for E10."}
    return lif, summ


# ============================================================================== E08
E08_POLICIES = {"direct_ungated": {"rollout": "direct", "gates": False, "rollback": False},
                "direct_gated": {"rollout": "direct"},
                "proposed_shadow": {"rollout": "shadow"},
                "proposed_canary": {"rollout": "canary"}}


def _starved(fw, intent, seed):
    X, y = ci.dataset(["upf"], "train", limit=300, seed=seed)
    Xv, yv = ci.dataset(["upf"], "validation", limit=3000, seed=seed)
    return ((X, y, Xv, yv), {"dataset_id": f"starved-{seed}", "sha256": "starved", "samples": 300})


def _fp32(c):
    return c | {"onnx": c["onnx_fp32"], "precision": "fp32"}


CANDIDATES = {
    "acceptable": lambda fw, it, s: {},
    "degraded_quality": lambda fw, it, s: {"data": _starved(fw, it, s), "epoch_scale": 1 / 6},
    "excessive_latency": lambda fw, it, s: {"family": "heavy_cnn", "epoch_scale": 1 / 6},
    "incompatible_profile": lambda fw, it, s: {"mutate": _fp32},
    "corrupted_artifact": lambda fw, it, s: {},
}
BAD = {"degraded_quality", "excessive_latency", "incompatible_profile", "corrupted_artifact"}


def governance(run, P):
    from concurrent.futures import ProcessPoolExecutor
    G = P["governance"]
    rows, wins = [], []
    args = [(pol, cand, seed, G) for seed in G["seeds"] for pol in G["policies"] for cand in CANDIDATES]
    with ProcessPoolExecutor(P["workers"]) as ex:
        for res, wl in ex.map(_gov_job, args):
            rows.append(res); wins += wl
            print(f"  E08 {res['policy']:16s} {res['candidate']:20s} seed={res['seed']} -> "
                  f"invalid_activation={res['invalid_activation']} viol_after={res['violation_windows_after']}", flush=True)
    df = pd.DataFrame(rows)
    run.save_df("trials.csv", df); run.save_df("windows", pd.DataFrame(wins))
    g = df.groupby("policy")
    summ = {"trials": len(df)}
    for pol, d in g:
        bad = d[d.candidate.isin(BAD)]
        summ[f"{pol}_invalid_activation_rate"] = float(bad.invalid_activation.mean())
        summ[f"{pol}_acceptable_promoted_rate"] = float(d[d.candidate == "acceptable"].activated.mean())
        summ[f"{pol}_viol_windows_after_mean"] = float(d.violation_windows_after.mean())
    return df, summ


def _gov_job(a):
    import logging, warnings
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    wl = []
    return _gov_trial(*a, wl), wl


def _gov_trial(pol, cand, seed, G, wins_log):
    tb = Testbed("proposed", overrides=E08_POLICIES[pol] | {"adapt": pol != "direct_ungated"}, seed=seed)
    cid = "ocu-upf"
    intent = make_intent("cim", cid, training={"nfs": ["upf"]}).model_dump()
    tb.admit(intent)
    d = tb.dee(cid, "cognitive_integrity", seed=seed); d.start()
    inc = d.active.uri
    rng = np.random.default_rng(seed)
    prev, t_inject, act_w, rb_w, peak_models, peak_mem = None, None, None, None, 1, d.active.memory_mb
    viol_after, served = 0, []
    cand_uri = None
    for w in range(G["pre_windows"] + G["post_windows"]):
        if w == G["pre_windows"]:                    # inject a candidate as an adaptation-triggered MTCP request
            opts = CANDIDATES[cand](tb.fw, intent, seed)
            t_inject = mono_ms()
            rid, _ = tb.fw.mlo.submit(intent, idem_key=f"inject-{cand}", trigger="feedback", opts=opts)
            job = tb.fw.store.job(rid)
            cand_uri = job["result"].get("model_uri")
            if cand == "corrupted_artifact" and cand_uri and tb.fw.store.artifact(cand_uri)["state"] == "PUBLISHED":
                p = tb.fw.mrv.path(tb.fw.store.artifact(cand_uri)["sha256"])
                b = bytearray(p.read_bytes()); b[len(b) // 3] ^= 0x5A; p.write_bytes(bytes(b))
            job_state = job["state"]
        d.sync()
        n_models = sum(x is not None for x in (d.active, d.candidate, d.standby))
        mem = sum(x.memory_mb for x in (d.active, d.candidate, d.standby) if x is not None)
        peak_models, peak_mem = max(peak_models, n_models), max(peak_mem, mem)
        X, y = ci.operational_window({"upf": 1.0}, 500, rng)
        out = d.process_window(w, X)
        if out is None:
            v, m = True, {}
        else:
            m = ci.evaluate(y, out["served"], out["active"].manifest["threshold"])
            lat = out["active"].manifest["runtime"]["p95_latency_ms"]
            ok = check_constraints(m | {"p95_latency_ms": lat, "memory_mb": out["active"].memory_mb}, intent["constraints"])
            v = any(x is not True for x in ok.values())
            if cand_uri and out["active"].uri == cand_uri and act_w is None:
                act_w = w; act_ms = mono_ms() - t_inject
            if act_w is not None and rb_w is None and out["active"].uri != cand_uri:
                rb_w = w
        if w >= G["pre_windows"]:
            viol_after += v; served.append(m.get("recall", np.nan))
        wins_log.append({"policy": pol, "candidate": cand, "seed": seed, "window": w, "violation": v,
                         "recall": m.get("recall"), "mode": out["mode"] if out else None,
                         "active_is_candidate": bool(out and cand_uri and out["active"].uri == cand_uri)})
        if prev is not None:
            tb.fw.daaas.ingest(cid, "cognitive_integrity", w - 1, *prev); d.ground_truth(w - 1, prev[1])
        d.flush(); prev = (X, y)
    art = tb.fw.store.artifact(cand_uri) if cand_uri else None
    res = {"policy": pol, "candidate": cand, "seed": seed, "job_state": job_state,
           "artifact_state": art["state"] if art else None,
           "failed_gates": ",".join(g["gate"] for g in art["gates"] if g["result"] == "fail") if art else "",
           "activated": act_w is not None, "invalid_activation": bool(act_w is not None and cand in BAD),
           "activation_windows": (act_w - G["pre_windows"]) if act_w is not None else None,
           "activation_ms": act_ms if act_w is not None else None,
           "rolled_back": rb_w is not None, "rollback_windows": (rb_w - act_w) if rb_w is not None else None,
           "violation_windows_after": int(viol_after), "mean_recall_after": float(np.nanmean(served)),
           "service_interruptions": int(sum(1 for x in wins_log if x["policy"] == pol and x["candidate"] == cand and
                                            x["seed"] == seed and x["mode"] is None and x["recall"] is None)),
           "peak_loaded_models": peak_models, "peak_model_memory_mb": peak_mem,
           "dee_load_failures": d.stats["load_failures"], "incumbent": inc}
    tb.close()
    return res


# ============================================================================== EQ (Phase 22.4)
def quantization(run, P):
    rows = []
    Q = P["quantization"]
    for nf in Q["nfs"]:
        Xtr, ytr = ci.dataset([nf], "train", limit=20000, seed=0)
        Xva, yva = ci.dataset([nf], "validation", limit=5000, seed=0)
        Xte, yte = ci.dataset([nf], "test", limit=10000, seed=0)
        for seed in Q["seeds"]:
            it = make_intent("cim", "q", training={"nfs": [nf]}).model_dump()
            c = trainer.train(it, (Xtr, ytr, Xva, yva), seed=seed)
            rows += _q_pair(nf, seed, "this-work TinySepCNN", c["onnx_fp32"], c["onnx"], Xva, yva, Xte, yte)
    # original NOMS 2026 FP32 artifacts (available ones), re-quantized with the same QOperator procedure
    from nwdaf.common import ROOT
    for p in sorted((ROOT / "data" / "noms2026_onnx").glob("noms_*.onnx")):
        nf = p.stem.split("_")[1]
        fp32 = p.read_bytes()
        Xtr, _ = ci.dataset([nf], "train", limit=512, seed=0)
        Xva, yva = ci.dataset([nf], "validation", limit=5000, seed=0)
        Xte, yte = ci.dataset([nf], "test", limit=10000, seed=0)
        rows += _q_pair(nf, 0, "NOMS-2026 TinySeparableCNN40 artifact", fp32, trainer.quantize_int8(fp32, Xtr), Xva, yva, Xte, yte)
    df = pd.DataFrame(rows)
    run.save_df("quantization.csv", df)
    w = df.pivot_table(index=["model", "nf", "seed"], columns="precision",
                       values=["pr_auc", "roc_auc", "accuracy", "precision_", "recall", "f1", "size_bytes",
                               "p95_latency_ms", "throughput_sps", "load_ms"]).reset_index()
    summ = {}
    for model, d in w.groupby("model"):
        tag = "this" if model.startswith("this") else "noms"
        for k in ["pr_auc", "roc_auc", "accuracy", "precision_", "recall", "f1"]:
            summ[f"{tag}_delta_{k.rstrip('_')}_pp"] = float(((d[(k, "int8")] - d[(k, "fp32")]) * 100).mean())
        summ[f"{tag}_size_ratio"] = float((d[("size_bytes", "fp32")] / d[("size_bytes", "int8")]).mean())
        summ[f"{tag}_p95_speedup"] = float((d[("p95_latency_ms", "fp32")] / d[("p95_latency_ms", "int8")]).mean())
        summ[f"{tag}_throughput_ratio"] = float((d[("throughput_sps", "int8")] / d[("throughput_sps", "fp32")]).mean())
        summ[f"{tag}_pairs"] = len(d)
    summ["_notes"] = "x86-64 only (E11 ARM/RISC-V blocked: no hardware). NOMS 2026 values were measured on Arm Cortex-A7."
    return df, summ


def _q_pair(nf, seed, model, fp32, int8, Xva, yva, Xte, yte):
    from dee.runtime import Loaded
    from nwdaf.mrv import runtime_profile
    out = []
    for prec, b in (("fp32", fp32), ("int8", int8)):
        sva = trainer.onnx_scores(b, Xva, ci.postprocess)
        thr = ci.select_threshold(yva, sva)
        ste = trainer.onnx_scores(b, Xte, ci.postprocess)
        m = ci.evaluate(yte, ste, thr)
        acc = (m["tp"] + m["tn"]) / m["samples"]
        t = time.perf_counter(); L = Loaded({"model_uri": "x", "service": "cognitive_integrity"}, b, 0); load = (time.perf_counter() - t) * 1e3
        rp = runtime_profile(b, ci.INPUT_SHAPE, n=300)
        t = time.perf_counter(); L.scores(Xte[:4096]); thr_s = 4096 / (time.perf_counter() - t)
        out.append({"model": model, "nf": nf, "seed": seed, "precision": prec, "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                    "accuracy": acc, "precision_": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"],
                    "size_bytes": len(b), "load_ms": load, "p50_latency_ms": rp["p50_latency_ms"],
                    "p95_latency_ms": rp["p95_latency_ms"], "throughput_sps": thr_s, "memory_mb": L.memory_mb})
    return out
