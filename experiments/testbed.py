"""Level-1 functional testbed: trace-driven emulation of DEE consumers against the real MTCP/MEP service.

All protocol traffic goes through the FastAPI application (in-process ASGI transport by default, or a real
uvicorn server over TCP). Operational time advances in windows; training, validation, inference and
reporting run for real and are timed with monotonic clocks. SLA accounting is computed here, independently
of the FA, from the outputs that were actually served.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import torch
from fastapi.testclient import TestClient

from dee.runtime import DEE, FaultyClient
from nwdaf.api import SCOPES, Framework, create_app
from nwdaf.common import load_config
from use_cases import load_prediction as lp

torch.set_num_threads(1)


class Testbed:
    def __init__(self, policy="proposed", overrides=None, cfg_overrides=None, seed=0, runtime_dir=None):
        self.tmp = Path(runtime_dir or tempfile.mkdtemp(prefix="nwdaf-"))
        self.cfg = load_config(cfg_overrides)
        self.fw = Framework(self.cfg, self.tmp, policy=policy, overrides=overrides, sync=True, seed=seed)
        self.app = create_app(self.fw)
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.seed = seed

    def token(self, sub, scopes=("mtcp", "mep")):
        return self.fw.token(sub, [SCOPES[s] for s in scopes])

    def admit(self, intent: dict, key="initial"):
        r = self.client.post("/mtcp/requests", json=intent, headers={"Authorization": f"Bearer {self.token(intent['consumer_id'])}",
                                                                      "Idempotency-Key": key})
        return r

    def dee(self, cid, svc, faults=None, seed=0):
        c = FaultyClient(self.client, **faults, seed=seed) if faults else self.client
        return DEE(cid, svc, c, self.token(cid), self.cfg, seed=seed)

    def close(self):
        self.client.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


# ============================================================================== UC3 scenario runner
def uc3_windows(scenario, n_windows, history, seed):
    return lp.windows(scenario, n_windows, history, seed)


def run_adaptation(service: str, policy: str, scenario: str, seed: int, n_windows: int = 168, history: int = 168,
                   overrides=None, cfg_overrides=None, window_size: int = 500, intent_overrides=None, faults=None):
    """L1: one consumer through a scenario against the in-process service; returns (rows, summary, testbed, decisions)."""
    from dee.session import ConsumerSession
    tb = Testbed(policy, overrides, cfg_overrides, seed)
    cid = f"{'upf' if service == 'load_prediction' else 'ocu'}-{seed}"
    s = ConsumerSession(tb.client, tb.token(cid), tb.cfg, service, cid, scenario, seed, n_windows, history,
                        window_size, intent_overrides, faults)
    adm = s.admit()
    assert adm["job_state"] in ("PUBLISHED", "REUSED"), adm
    rows = [s.step(w) | {"policy": policy} for w in range(n_windows)]
    df = pd.DataFrame(rows)
    dec = pd.DataFrame(tb.fw.store.decisions(cid))
    timings = pd.DataFrame(tb.fw.mlo.timings)
    tb.last_dee = s.dee
    summary = summarize(df, dec, timings, tb.fw.store.artifacts(), s.dee) | {
        "policy": policy, "scenario": scenario, "seed": seed, "service": service, "t_initial_lifecycle_s": adm["time_to_model_s"]}
    return df, summary, tb, dec


def summarize(df, dec, timings, artifacts, dee) -> dict:
    v = df["sla_violation"].astype(bool).to_numpy()
    episodes, longest, run = 0, 0, 0
    for x in v:
        if x:
            run += 1; longest = max(longest, run)
            if run == 1:
                episodes += 1
        else:
            run = 0
    actions = dec["action"].value_counts().to_dict() if len(dec) else {}
    published = [a for a in artifacts if a["state"] in ("PUBLISHED", "RETIRED", "QUARANTINED")]
    q = "mae" if "mae" in df else "recall"
    return {"windows": len(df), "svr": float(v.mean()), "violation_windows": int(v.sum()), "episodes": episodes,
            "max_continuous": longest, "retrain_actions": int(actions.get("RETRAIN_MODEL", 0)) + int(actions.get("FINE_TUNE_MODEL", 0))
            + int(actions.get("PREDICTIVE_RETRAIN", 0)), "predictive_actions": int(actions.get("PREDICTIVE_RETRAIN", 0)),
            "fine_tune_actions": int(actions.get("FINE_TUNE_MODEL", 0)),
            "reuse_actions": int(actions.get("REUSE_MODEL", 0)), "rollbacks": int(actions.get("ROLLBACK_MODEL", 0)),
            "promotions": int(actions.get("DEPLOY_MODEL", 0)), "trainings": int(len(timings)),
            "rejected_candidates": int((timings["outcome"] == "REJECTED").sum()) if len(timings) else 0,
            "model_updates": int(dee.stats["swaps"]) - 1,
            "train_cpu_s": float(timings["train_cpu_s"].sum()) if len(timings) else 0.0,
            "train_wall_s": float(timings["T_training"].sum() / 1e3) if len(timings) else 0.0,
            "artifact_bytes_published": int(sum(a["size"] for a in published)),
            "served_fraction": float(df["served"].mean()),
            f"mean_{q}": float(df[q].mean()), f"final_{q}": float(df[q].tail(24).mean()),
            "reports_sent": dee.stats["reports_sent"], "load_failures": dee.stats["load_failures"]}
