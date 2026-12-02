"""E03 local vs remote inference, E04 management overhead, E09 scalability/storage (+ Phase 17 analytical checks)."""
from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import psutil

from experiments import servers
from experiments.testbed import uc3_windows
from nwdaf.api import SCOPES, Framework
from nwdaf.common import load_config, make_intent
from training import trainer
from use_cases import cognitive_integrity as ci


def _uc1_models(tmp: Path):
    it = make_intent("cim", "e03", training={"nfs": ["upf"], "epochs": 2}).model_dump()
    data = (*ci.dataset(["upf"], "train", limit=5000), *ci.dataset(["upf"], "validation", limit=2000))
    c = trainer.train(it, data, seed=1)
    (tmp / "fp32.onnx").write_bytes(c["onnx_fp32"]); (tmp / "int8.onnx").write_bytes(c["onnx"])
    return tmp / "fp32.onnx", tmp / "int8.onnx"


def _pcts(a):
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(np.mean(a))}


# ============================================================================== E03
def local_vs_remote(run, P):
    from dee.runtime import Loaded
    E = P["e03"]
    tmp = Path(tempfile.mkdtemp())
    fp32, int8 = _uc1_models(tmp)
    words, _ = ci.split("upf", "test")
    words = words[:E["requests"] + E["warmup"]]
    rows, raw = [], []
    for prec, path in (("fp32", fp32), ("int8", int8)):
        L = Loaded({"model_uri": prec, "service": "cognitive_integrity"}, path.read_bytes(), 0)
        lat = []
        c0 = time.process_time()
        t_all = time.perf_counter()
        for i, wv in enumerate(words):
            t = time.perf_counter()
            x = ci.encode(wv[None, :], "upf")                    # preprocessing (bit-plane encoding)
            _ = ci.postprocess(L.sess.run(None, {L.input: x})[0])    # inference + postprocessing
            if i >= E["warmup"]:
                lat.append((time.perf_counter() - t) * 1e3)
        wall = time.perf_counter() - t_all
        cpu = time.process_time() - c0
        rows.append({"placement": "local", "precision": prec, "added_delay_ms": 0, **_pcts(lat),
                     "throughput_rps": len(words) / wall, "client_cpu_ms_per_inf": cpu * 1e3 / len(words),
                     "server_cpu_ms_per_inf": 0.0, "bytes_per_inf": 0})
        raw += [{"placement": "local", "precision": prec, "added_delay_ms": 0, "latency_ms": v} for v in lat]
    for d in E["delays_ms"]:
        port = servers.free_port()
        srv = servers.start_inference_server(fp32, port, d)
        try:
            sp = psutil.Process(srv.pid)
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as cl:
                lat = []
                c0 = time.process_time()
                s0 = sp.cpu_times(); s0 = s0.user + s0.system
                t_all = time.perf_counter(); nbytes = 0
                for i, wv in enumerate(words):
                    t = time.perf_counter()
                    x = ci.encode(wv[None, :], "upf")
                    body = x.tobytes()
                    r = cl.post("/infer", content=body, headers={"content-type": "application/octet-stream"})
                    _ = ci.postprocess(np.frombuffer(r.content, np.float32))
                    if i >= E["warmup"]:
                        lat.append((time.perf_counter() - t) * 1e3)
                    nbytes += len(body) + len(r.content)
                wall = time.perf_counter() - t_all
                c1 = time.process_time(); s1 = sp.cpu_times()
            rows.append({"placement": "remote", "precision": "fp32", "added_delay_ms": d, **_pcts(lat),
                         "throughput_rps": len(words) / wall,
                         "client_cpu_ms_per_inf": (c1 - c0) * 1e3 / len(words),
                         "server_cpu_ms_per_inf": ((s1.user + s1.system) - s0) * 1e3 / len(words),
                         "bytes_per_inf": nbytes / len(words)})
            raw += [{"placement": "remote", "precision": "fp32", "added_delay_ms": d, "latency_ms": v} for v in lat]
        finally:
            servers.stop(srv)
    df = pd.DataFrame(rows)
    run.save_df("summary_table.csv", df); run.save_df("latency_raw", pd.DataFrame(raw))
    shutil.rmtree(tmp, ignore_errors=True)
    loc = df[(df.placement == "local") & (df.precision == "fp32")].iloc[0]
    rem0 = df[(df.placement == "remote") & (df.added_delay_ms == 0)].iloc[0]
    return df, {"local_fp32_p95_ms": loc.p95_ms, "local_int8_p95_ms": float(df[(df.placement == "local") & (df.precision == "int8")].p95_ms.iloc[0]),
                "remote_0ms_p95_ms": rem0.p95_ms, "p95_ratio_remote0_over_local": rem0.p95_ms / loc.p95_ms,
                "_notes": "Remote baseline over loopback TCP/HTTP; added delay emulated server-side (no kernel netem)."}


# ============================================================================== shared manager setup
def _prepared_manager(n_consumers: int, tmp: Path):
    """Create persistent state with one published UC3 model and n admitted consumers (reuse), then serve it."""
    fw = Framework(load_config(), tmp, policy="proposed", sync=True, seed=1)
    wins = uc3_windows("stationary", 2, 168, 1)
    for w in range(-166, 0):
        fw.daaas.ingest("upf-0", "load_prediction", w, *wins[w])
    fw.mlo.submit(make_intent("load", "upf-0", training={"window_count": 168}).model_dump(), "init")
    uri = fw.store.deployments(consumer_id="upf-0", states=["ACTIVE"])[0]["model_uri"]
    for i in range(1, n_consumers):
        fw.mlo.submit(make_intent("load", f"upf-{i}").model_dump(), f"init-{i}")
    tokens = {f"upf-{i}": fw.token(f"upf-{i}", [SCOPES["mep"]]) for i in range(n_consumers)}
    fw.store.db.close()
    port = servers.free_port()
    p = servers.start_manager(tmp, port)
    return p, f"http://127.0.0.1:{port}", tokens, uri


def _metrics(base):
    txt = httpx.get(base + "/metrics").text
    out = {}
    for line in txt.splitlines():
        if line.startswith('nwdaf_http_') and 'POST /mep/reports' in line:
            k = line.split("{")[0].replace("nwdaf_http_", ""); out[k] = float(line.split()[-1])
    return out


def _measure(p, base, tokens, uri, hz, dur, batch=1):
    m0 = _metrics(base)
    with servers.CpuMeter(p.pid) as cm:
        lat, ok, err = servers.run_loadgen(base, tokens, uri, hz, dur, batch)
    m1 = _metrics(base)
    n = m1.get("count", 0) - m0.get("count", 0)
    return {"consumers": len(tokens), "report_hz": hz, "batch": batch, "offered_rps": len(tokens) * hz,
            "achieved_rps": ok / cm.wall_s, "errors": err, "manager_cpu_cores": cm.cpu_s / cm.wall_s,
            "cpu_ms_per_request": cm.cpu_s * 1e3 / max(n, 1), "manager_rss_mb": cm.rss_mb,
            "bytes_in_per_request": (m1.get("bytes_in", 0) - m0.get("bytes_in", 0)) / max(n, 1),
            "bytes_out_per_request": (m1.get("bytes_out", 0) - m0.get("bytes_out", 0)) / max(n, 1),
            **({"lat_" + k: v for k, v in _pcts(lat).items()} if lat else {})}


# ============================================================================== E04
def overhead(run, P):
    S = P["scalability"]
    tmp = Path(tempfile.mkdtemp())
    p, base, tokens, uri = _prepared_manager(16, tmp)
    rows = []
    try:
        with servers.CpuMeter(p.pid) as idle:
            time.sleep(S["duration_s"])
        rows.append({"condition": "idle", "manager_cpu_cores": idle.cpu_s / idle.wall_s, "manager_rss_mb": idle.rss_mb})
        for batch in (1, 10):
            rows.append({"condition": f"16 DEEs, 1 Hz reports, batch={batch}", **_measure(p, base, tokens, uri, 1, S["duration_s"], batch)})
    finally:
        servers.stop(p); shutil.rmtree(tmp, ignore_errors=True)
    # DEE-side cost split: inference vs feedback preparation (in-process, UC1 window of 500 executions)
    from dee.runtime import DEE, Loaded
    tmp2 = Path(tempfile.mkdtemp())
    fp32, int8 = _uc1_models(tmp2)
    L = Loaded({"model_uri": "nwdaf://mrv/x/v1", "service": "cognitive_integrity", "histogram_range": [0, 1],
                "threshold": 0.5}, int8.read_bytes(), 0)
    d = DEE("c", "cognitive_integrity", None, "t", load_config(), seed=0); d.active = L
    X, y = ci.operational_window({"upf": 1.0}, 500, np.random.default_rng(0))
    import json
    t0 = time.process_time()
    for w in range(50):
        L.scores(X)
    inf_cpu = (time.process_time() - t0) / 50
    t0 = time.process_time()
    for w in range(50):
        d.process_window(w, X, measure_latency=False); d.ground_truth(w, y)
    rep_cpu = (time.process_time() - t0) / 50 - inf_cpu
    payload = len(json.dumps({"reports": list(d.outbox)[-2:]}).encode())
    rows.append({"condition": "DEE per 500-execution window", "dee_inference_cpu_ms": inf_cpu * 1e3,
                 "dee_feedback_cpu_ms": rep_cpu * 1e3, "feedback_bytes_per_window": payload})
    shutil.rmtree(tmp2, ignore_errors=True)
    df = pd.DataFrame(rows)
    run.save_df("overhead.csv", df)
    return df, {"idle_cores": rows[0]["manager_cpu_cores"], "cpu_ms_per_report_batch1": rows[1]["cpu_ms_per_request"],
                "cpu_ms_per_request_batch10": rows[2]["cpu_ms_per_request"],
                "bytes_in_per_report": rows[1]["bytes_in_per_request"], "dee_inference_cpu_ms_window": rows[3]["dee_inference_cpu_ms"],
                "dee_feedback_cpu_ms_window": rows[3]["dee_feedback_cpu_ms"],
                "_notes": "Impact on operational NFs vs an AIaaS-disabled network reference: BLOCKED_BY_INFRASTRUCTURE (no Free5GC here)."}


# ============================================================================== E09
def scalability(run, P):
    S = P["scalability"]
    tmp = Path(tempfile.mkdtemp())
    nmax = max(S["consumers"])
    p, base, tokens, uri = _prepared_manager(nmax, tmp)
    rows = []
    try:
        with servers.CpuMeter(p.pid) as idle:
            time.sleep(S["duration_s"])
        base_cores = idle.cpu_s / idle.wall_s
        for rep in range(S["repetitions"]):
            for hz in S["report_hz"]:
                for n in S["consumers"]:
                    sub = dict(list(tokens.items())[:n])
                    r = _measure(p, base, sub, uri, hz, S["duration_s"])
                    rows.append(r | {"rep": rep, "idle_cores": base_cores})
                    print(f"  E09 n={n:3d} hz={hz:3d} rep={rep} offered={r['offered_rps']:6.0f} achieved={r['achieved_rps']:7.1f} "
                          f"cpu={r['manager_cpu_cores']:.2f} p95={r.get('lat_p95_ms', float('nan')):.1f}ms", flush=True)
    finally:
        servers.stop(p); shutil.rmtree(tmp, ignore_errors=True)
    df = pd.DataFrame(rows)
    run.save_df("throughput.csv", df)
    # linear model CPU = C_base + c_report * achieved_rps fitted on the unsaturated region (achieved >= 95% offered)
    lin = df[df.achieved_rps >= 0.95 * df.offered_rps]
    c_rep, c_base = np.polyfit(lin.achieved_rps, lin.manager_cpu_cores, 1) if len(lin) >= 2 else (np.nan, np.nan)
    sat = df[df.achieved_rps < 0.95 * df.offered_rps]
    st = storage(S)
    run.save_df("storage.csv", st)
    c_rpc_cnsm = 12e-6
    summ = {"fit_c_report_ms": c_rep * 1e3, "fit_C_base_cores": c_base, "cnsm_c_rpc_ms": c_rpc_cnsm * 1e3,
            "c_report_over_c_rpc": c_rep / c_rpc_cnsm,
            "cnsm_prediction_cores_N128_f1000": 128 * 1000 * c_rpc_cnsm,
            "per_inference_rpc_with_measured_c_cores_N128_f1000": 128 * 1000 * c_rep,
            "proposed_batched_reports_cores_N128_f1Hz": c_base + 128 * 1 * c_rep,
            "saturation_offered_rps_min": float(sat.offered_rps.min()) if len(sat) else None,
            "max_achieved_rps": float(df.achieved_rps.max()),
            "storage_shared_vs_independent_ratio_maxN": float(st[(st.consumers == st.consumers.max()) & (st.versions == st.versions.max())]
                                                          .eval("physical_independent / physical_shared").iloc[0])}
    return df, summ


def storage(S):
    """Measured MRV storage for shared vs independent provisioning (distinct artifacts per consumer/version)."""
    from nwdaf.mrv import MRV
    from nwdaf.store import Store
    it = make_intent("cim", "s", training={"nfs": ["upf"], "epochs": 1}).model_dump()
    c = trainer.train(it, (*ci.dataset(["upf"], "train", limit=2000), *ci.dataset(["upf"], "validation", limit=1000)), seed=1)
    base = c["onnx"]
    rows = []
    for v in S["versions"]:
        for n in S["storage_consumers"]:
            res = {}
            for mode in ("shared", "independent"):
                tmp = Path(tempfile.mkdtemp())
                mrv = MRV(Store(tmp / "db.sqlite"), tmp)
                logical = 0
                for i in range(n if mode == "independent" else 1):
                    for k in range(v):
                        b = bytearray(base); b[-1 - (i * v + k) % 64] ^= (i * v + k) % 251 + 1  # distinct bytes
                        b = bytes(b) + (i * v + k).to_bytes(4, "little") if mode == "independent" else bytes(base) + k.to_bytes(4, "little")
                        mrv._put(b); logical += len(b)
                st = mrv.storage_bytes()
                res[mode] = st["physical_bytes"] + (tmp / "db.sqlite").stat().st_size
                shutil.rmtree(tmp, ignore_errors=True)
            rows.append({"consumers": n, "versions": v, "artifact_bytes": len(base),
                         "physical_shared": res["shared"], "physical_independent": res["independent"],
                         "formula_NVS": n * v * len(base), "dee_local_copies_bytes_steady": n * len(base),
                         "dee_local_copies_bytes_rollout": n * 3 * len(base)})
    return pd.DataFrame(rows)
