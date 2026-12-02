"""E07 - fault tolerance: lossy/duplicating/reordering feedback channel, management-process crash and restart,
DEE restart, training interruption, artifact corruption with quarantine and standby fallback."""
from __future__ import annotations

import json
import logging
import shutil
import signal
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

from experiments import servers
from experiments.performance import _prepared_manager
from experiments.testbed import Testbed, run_adaptation, uc3_windows
from nwdaf.common import load_config, make_intent, mono_ms


def _channel_job(a):
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    loss, seed, n = a
    faults = {"loss": loss, "dup": 0.05, "reorder": 0.05} if loss > 0 else None
    df, s, tb, dec = run_adaptation("load_prediction", "proposed", "abrupt", seed, n_windows=n, history=168, faults=faults)
    d = tb.last_dee
    fb = tb.fw.store.q("SELECT window_id, model_uri FROM feedback WHERE kind='ground_truth/active'")
    served = dict(zip(df.window, df.active_uri))
    inconsistent = sum(1 for w, u in fb if w in served and served[w] != u)
    dup_actions = int(dec[dec.action != "CONTINUE_EXECUTION"].duplicated(["window_id", "action"]).sum()) if len(dec) else 0
    stats = getattr(d.client, "stats", {})
    res = {"loss": loss, "seed": seed, "svr": s["svr"], "trainings": s["trainings"], "model_updates": s["model_updates"],
           "reports_sent": d.stats["reports_sent"], "reports_dropped_buffer": d.stats["reports_dropped"],
           "delivery_failures": d.stats["delivery_failures"], "undelivered_at_end": len(d.outbox),
           "injected_lost": stats.get("lost", 0), "injected_dup": stats.get("duplicated", 0),
           "injected_reordered": stats.get("reordered", 0), "fa_duplicates_detected": tb.fw.fa.counters["duplicates"],
           "version_inconsistencies": inconsistent, "duplicate_adaptation_effects": dup_actions}
    tb.close()
    return res


def run(run_ctx, P):
    F = P["faults"]
    rows = []
    with ProcessPoolExecutor(P["workers"]) as ex:
        for r in ex.map(_channel_job, [(l, s, F["windows"]) for l in F["loss"] for s in F["seeds"]]):
            rows.append(r); print(f"  E07a loss={r['loss']:.2f} seed={r['seed']} svr={r['svr']:.3f} lost={r['injected_lost']} "
                                  f"undelivered={r['undelivered_at_end']} inconsist={r['version_inconsistencies']}", flush=True)
    chan = pd.DataFrame(rows)
    run_ctx.save_df("channel_faults.csv", chan)
    crash = manager_crash(F["outage_s"])
    run_ctx.save_json("manager_crash.json", crash)
    train = training_interruption()
    corr = corruption_fallback()
    run_ctx.save_json("training_interruption.json", train)
    run_ctx.save_json("corruption_fallback.json", corr)
    base = chan[chan.loss == 0].svr.mean()
    summ = {"svr_no_fault": base, "svr_max_loss": chan[chan.loss == chan.loss.max()].svr.mean(),
            "version_inconsistencies_total": int(chan.version_inconsistencies.sum()),
            "duplicate_effects_total": int(chan.duplicate_adaptation_effects.sum()),
            "undelivered_reports_total": int(chan.undelivered_at_end.sum()),
            "crash_inference_continuity": crash["inference_continuity"], "crash_recovery_s": crash["recovery_s"],
            "crash_state_preserved": crash["state_preserved"], "crash_reports_lost": crash["reports_lost"],
            "dee_restart_s": crash["dee_restart_s"], "training_retry_outcome": train["transient_failure_job"],
            "training_hard_failure_service_continuity": train["hard_failure_served"],
            "quarantine_fallback_ms": corr["quarantine_to_fallback_ms"],
            "_notes": "MRV and FA are co-located with MLO in one management process; their unavailability is covered by the manager-crash scenario."}
    return chan, summ


def manager_crash(outage_s: float, period_s: float = 0.1, total_s: float = None):
    """Kill -9 the management process while a DEE operates; restart it on the same persistent state."""
    from dee.runtime import DEE
    total_s = total_s or outage_s + 6
    tmp = Path(tempfile.mkdtemp())
    p, base, tokens, uri = _prepared_manager(2, tmp)
    port = int(base.rsplit(":", 1)[1])
    cfg = load_config()
    client = httpx.Client(base_url=base, timeout=1.0)
    dee = DEE("upf-0", "load_prediction", client, tokens["upf-0"], cfg, seed=0)
    dee.start()
    wins = uc3_windows("stationary", 400, 168, 1)
    snapshot = lambda: _state(tmp)
    before = None
    log, t0, w = [], time.perf_counter(), 0
    killed = restarted = False
    t_restart = recovered_at = None
    while time.perf_counter() - t0 < total_s:
        el = time.perf_counter() - t0
        if not killed and el > 2.0:
            client.close(); client = httpx.Client(base_url=base, timeout=1.0); dee.client = client
            before = snapshot()
            p.send_signal(signal.SIGKILL); p.wait(); killed = True; t_kill = el
        if killed and not restarted and el > 2.0 + outage_s:
            p = servers.start_manager(tmp, port); restarted = True; t_restart = time.perf_counter() - t0
        X, y = wins[w % 400]
        out = dee.process_window(w, X, measure_latency=False)
        dee.sync()
        delivered = dee.flush()
        if restarted and recovered_at is None and delivered:
            recovered_at = time.perf_counter() - t0
        log.append({"t": el, "window": w, "served": out is not None, "manager_up": not killed or restarted,
                    "flush_ok": delivered, "outbox": len(dee.outbox)})
        w += 1
        time.sleep(period_s)
    after = snapshot()
    # DEE restart: a fresh DEE instance re-requests its model
    t = mono_ms()
    dee2 = DEE("upf-0", "load_prediction", httpx.Client(base_url=base, timeout=5), tokens["upf-0"], cfg, seed=1)
    dee2.start()
    dee_restart_s = (mono_ms() - t) / 1e3
    same_model = dee2.active.uri == dee.active.uri
    servers.stop(p); shutil.rmtree(tmp, ignore_errors=True)
    L = pd.DataFrame(log)
    outage = L[~L.manager_up]
    return {"outage_s": outage_s, "windows_total": len(L), "windows_during_outage": len(outage),
            "inference_continuity": float(outage.served.mean()) if len(outage) else None,
            "max_buffered_reports": int(L.outbox.max()), "reports_lost": dee.stats["reports_dropped"],
            "undelivered_at_end": len(dee.outbox), "recovery_s": (recovered_at - t_restart) if recovered_at else None,
            "restart_s_after_kill": t_restart - t_kill if t_restart else None,
            "state_preserved": before == {k: v for k, v in after.items() if k in before} if before else None,
            "dee_restart_s": dee_restart_s, "dee_restart_same_model": same_model, "timeline": L.to_dict(orient="list")}


def _state(tmp):
    import sqlite3
    db = sqlite3.connect(tmp / "nwdaf.db")
    out = {"jobs": sorted(db.execute("SELECT request_id, state FROM jobs").fetchall()),
           "artifacts": sorted(db.execute("SELECT model_uri, state, sha256 FROM artifacts").fetchall()),
           "deployments": sorted(db.execute("SELECT consumer_id, model_uri, state FROM deployments").fetchall())}
    db.close()
    return json.loads(json.dumps(out))


def training_interruption():
    """Transient TrainCluster failure is absorbed by bounded retries; persistent failure leaves the job FAILED
    while the incumbent keeps serving."""
    import training.trainer as T
    tb = Testbed(seed=21)
    wins = uc3_windows("stationary", 4, 168, 21)
    for w in range(-166, 0):
        tb.fw.daaas.ingest("upf-t", "load_prediction", w, *wins[w])
    it = make_intent("load", "upf-t", training={"window_count": 168}).model_dump()
    tb.admit(it)
    d = tb.dee("upf-t", "load_prediction"); d.start()
    orig, calls = T.train, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected TrainCluster worker crash")
        return orig(*a, **k)
    T.train = flaky
    import nwdaf.mlo as M
    M.trainer.train = flaky
    rid, _ = tb.fw.mlo.submit(it, "transient", trigger="feedback", opts={"deploy": False})
    transient = tb.fw.store.job(rid)["state"]
    M.trainer.train = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected persistent failure"))
    rid2, _ = tb.fw.mlo.submit(it, "persistent", trigger="feedback")
    hard = tb.fw.store.job(rid2)
    M.trainer.train = orig; T.train = orig
    out = d.process_window(0, wins[0][0])
    res = {"transient_failure_job": transient, "attempts_transient": calls["n"], "persistent_failure_job": hard["state"],
           "persistent_failure_error": hard["result"].get("error", "")[:120], "hard_failure_served": out is not None}
    tb.close()
    return res


def corruption_fallback():
    """A newly activated artifact found corrupted at load time is quarantined; the DEE keeps its standby."""
    tb = Testbed(overrides={"rollout": "direct"}, seed=22)
    wins = uc3_windows("stationary", 4, 168, 22)
    for w in range(-166, 0):
        tb.fw.daaas.ingest("upf-q", "load_prediction", w, *wins[w])
    it = make_intent("load", "upf-q", training={"window_count": 168}).model_dump()
    tb.admit(it)
    d = tb.dee("upf-q", "load_prediction"); d.start()
    inc = d.active.uri
    rid, _ = tb.fw.mlo.submit(it, "v2", trigger="feedback", opts={"deploy": False})
    uri2 = tb.fw.store.job(rid)["result"]["model_uri"]
    p = tb.fw.mrv.path(tb.fw.store.artifact(uri2)["sha256"])
    b = bytearray(p.read_bytes()); b[100] ^= 0xFF; p.write_bytes(bytes(b))
    tb.fw.mlo.deploy("upf-q", "load_prediction", uri2, mode="direct")
    t = mono_ms()
    d.sync()                       # tries to load v2 -> integrity failure -> load_failure report -> quarantine
    d.flush()
    d.sync()                       # receives revoke + re-activation of the incumbent (in-memory)
    dt = mono_ms() - t
    res = {"quarantined": tb.fw.store.artifact(uri2)["state"], "active_after": d.active.uri if d.active else None,
           "incumbent": inc, "served_by_incumbent": bool(d.active and d.active.uri == inc), "quarantine_to_fallback_ms": dt,
           "store_active": [x["model_uri"] for x in tb.fw.store.deployments(consumer_id="upf-q", states=["ACTIVE"])]}
    tb.close()
    return res
