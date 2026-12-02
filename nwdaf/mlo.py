"""Model Lifecycle Orchestrator (MLO): intent admission, MTCP lifecycle execution, resource-constrained model
selection, governed deployment (shadow/canary/direct, promotion, rollback) and the intent-driven controller."""
from __future__ import annotations

import copy
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import use_cases
from daaas.collector import DAaaS
from nwdaf.common import deep_merge, mono_ms, new_id
from nwdaf.fa import FA
from nwdaf.mrv import MRV
from nwdaf.store import Store, TransitionError
from training import trainer

# Controller policies. 'proposed' = idlm-v1 from framework.yaml; others are baselines (Sec. 18 of the plan).
POLICIES = {
    "proposed": {},
    "static": {"adapt": False},
    "periodic": {"adapt": False, "periodic_windows": 24, "rollout": "direct", "gates": False, "training_data": "sliding"},
    "threshold": {"violation_windows": 1, "cooldown_windows": 0, "rollout": "direct", "gates": False,
                  "reuse_enabled": False, "rollback": False, "training_data": "sliding"},
    "adaptive_direct": {"rollout": "direct"},
    # idlm-v2: predictive (EWMA-margin) trigger + urgency-aware rollout. Parameters frozen after pilot calibration
    # (config/frozen/idlm-v2.yaml); v1 remains the reference policy "proposed".
    "proposed_v2": {"policy_version": "idlm-v2", "predictive_trigger": True, "urgent_rollout": "direct"},
}
PRIMARY = {"binary_classification": ("recall", +1), "regression": ("mae", -1), "anomaly_detection": ("recall", +1)}


class MLO:
    def __init__(self, cfg: dict, store: Store, mrv: MRV, fa: FA, daaas: DAaaS, policy: str = "proposed",
                 overrides: dict | None = None, sync: bool = True, seed: int = 0):
        self.c = deep_merge(deep_merge(cfg["controller"], POLICIES[policy]), overrides or {})
        self.policy = policy
        self.cfg, self.store, self.mrv, self.fa, self.daaas = cfg, store, mrv, fa, daaas
        self.sync = sync
        self.pool = None if sync else ThreadPoolExecutor(cfg["framework"]["max_concurrent_lifecycles"])
        self.ctl: dict[str, dict] = {}
        self.states: dict[str, dict] = {}            # model_uri -> torch state (fine-tuning cache)
        self.seed = seed
        self.lock = threading.RLock()
        self.timings: list[dict] = []

    # ================================================================== MTCP
    def submit(self, intent: dict, idem_key: str, trigger: str = "consumer", opts: dict | None = None) -> tuple[str, bool]:
        self.store.intent_put(intent) if trigger == "consumer" else None
        rid, new = self.store.job_create(new_id("req"), idem_key, intent["intent_id"], trigger)
        if new:
            if self.sync:
                self._run(rid, intent, trigger, opts or {})
            else:
                self.pool.submit(self._run, rid, intent, trigger, opts or {})
        return rid, new

    def _ctl(self, cid):
        return self.ctl.setdefault(cid, {"last_adapt": -10 ** 9, "adaptations": 0, "rollout": None,
                                         "promoted_at": None, "pending": False, "episode_start": None,
                                         "epoch_scale": 1, "window": 0})

    def _run(self, rid, intent, trigger, opts):
        cid, svc = intent["consumer_id"], intent["service"]
        t = {"request_id": rid, "consumer_id": cid, "trigger": trigger, "t0": time.time()}
        ms = mono_ms()
        try:
            # ---- admission (MTCP-Request)
            reason = self._unsatisfiable(intent)
            if reason:
                self.store.job_move(rid, "REJECTED", {"reason": reason}); self.store.intent_outcome(intent["intent_id"], "UNSATISFIABLE")
                return
            if trigger == "consumer" and self.c["reuse_enabled"] and not opts.get("force_train"):
                uri = self.select(cid, svc, intent["execution_profile"], intent["constraints"])
                t["T_admission"] = mono_ms() - ms
                if uri:
                    self.store.job_move(rid, "REUSED", {"model_uri": uri, "reason": "compatible validated model"})
                    self.deploy(cid, svc, uri, mode="direct" if not self._active(cid, svc) else None)
                    self.store.intent_outcome(intent["intent_id"], "SATISFIED_BY_REUSE")
                    return
            t["T_admission"] = mono_ms() - ms
            # ---- MTCP-DataCollect
            ms = mono_ms(); self.store.job_move(rid, "DATA_COLLECTION")
            data, ds = self.daaas.collect(intent, seed=self.seed) if not opts.get("data") else opts["data"]
            t["T_collection"] = mono_ms() - ms
            # ---- MTCP-Train (bounded retries)
            ms = mono_ms(); self.store.job_move(rid, "TRAINING")
            it = copy.deepcopy(intent)
            it.setdefault("training", {})["epochs"] = int(it["training"].get("epochs", 2) * opts.get("epoch_scale", 1))
            cand, err = None, None
            for attempt in range(self.c["max_retries"] + 1):
                try:
                    self.seed += 1
                    cand = trainer.train(it, data, seed=self.seed, family=opts.get("family"),
                                         init_state=opts.get("init_state"))
                    break
                except Exception as e:      # noqa: BLE001 - recorded and retried
                    err = repr(e)
            if cand is None:
                self.store.job_move(rid, "FAILED", {"phase": "TRAINING", "error": err}); return
            if opts.get("mutate"):
                cand = opts["mutate"](cand)
            t["T_training"] = mono_ms() - ms; t["train_cpu_s"] = cand["train_cpu_s"]
            # ---- MTCP-Validate
            ms = mono_ms(); self.store.job_move(rid, "VALIDATION")
            inc = None
            cur = self._active(cid, svc)
            if trigger == "feedback" and cur and self.c["quality_gate"] == "improvement":
                inc = {"model_uri": cur, "X": data[2], "y": data[3], "min_gain": self.c["improvement_min_gain"]}
            v = self.mrv.validate(rid, it, cand, ds, gates_enabled=self.c["gates"] and not opts.get("skip_gates"),
                                  incumbent=inc, policy_version=self.c["policy_version"])
            t["T_validation"] = mono_ms() - ms
            if not v["passed"]:
                self.store.job_move(rid, "REJECTED", {"model_uri": v["model_uri"], "failed_gates": v["failed"]})
                self.timings.append(t | {"outcome": "REJECTED"})
                return
            # ---- MTCP-Publish
            ms = mono_ms(); self.mrv.publish(v["model_uri"])
            self.states[v["model_uri"]] = cand["state_dict"]
            self.store.job_move(rid, "PUBLISHED", {"model_uri": v["model_uri"]})
            t["T_publication"] = mono_ms() - ms
            self.timings.append(t | {"outcome": "PUBLISHED", "model_uri": v["model_uri"]})
            if opts.get("deploy", True):
                self.deploy(cid, svc, v["model_uri"], mode=opts.get("mode"))
            if trigger == "consumer":
                self._variants(rid, it, data, ds)
                self.store.intent_outcome(intent["intent_id"], "SATISFIED")
        except Exception as e:              # noqa: BLE001
            try:
                self.store.job_move(rid, "FAILED", {"error": repr(e), "trace": traceback.format_exc()[-800:]})
            except TransitionError:
                pass
        finally:
            with self.lock:
                self._ctl(cid)["pending"] = False

    def _variants(self, rid, intent, data, ds):
        """V3: train, validate and publish (not deploy) the alternative families listed in training.variants, on the
        same data, so that a runtime-only violation has an admissible lighter variant (CHANGE_MODEL_VARIANT)."""
        for fam in intent.get("training", {}).get("variants", []):
            try:
                self.seed += 1
                c = trainer.train(intent, data, seed=self.seed, family=fam)
                v = self.mrv.validate(f"{rid}-{fam}", intent, c, ds, gates_enabled=self.c["gates"], incumbent=None,
                                      policy_version=self.c["policy_version"])
                if v["passed"]:
                    self.mrv.publish(v["model_uri"]); self.states[v["model_uri"]] = c["state_dict"]
                self.timings.append({"request_id": rid, "consumer_id": intent["consumer_id"], "trigger": "variant",
                                     "outcome": "PUBLISHED" if v["passed"] else "REJECTED", "family": fam,
                                     "train_cpu_s": c["train_cpu_s"], "T_training": 0.0, "model_uri": v["model_uri"]})
            except Exception:      # noqa: BLE001 - a failed variant never affects the main request
                pass

    @staticmethod
    def _unsatisfiable(intent):
        c = intent["constraints"]
        for k, v in c.items():
            if k.startswith("min_") and not 0 <= v <= 1:
                return f"{k}={v} outside [0,1]"
            if k.startswith("max_") and v <= 0:
                return f"{k}={v} must be positive"
        try:
            use_cases.get(intent["service"])
        except KeyError:
            return f"service {intent['service']} not offered"
        return None

    def decommission(self, model_uri: str, force: bool = False) -> dict:
        a = self.store.artifact(model_uri)
        if not a or a["state"] != "PUBLISHED":
            return {"ok": False, "error": "not published"}
        users = self.store.deployments(model_uri=model_uri, states=["ACTIVE"])
        alternatives = [x for x in self.store.artifacts(a["service"], ["PUBLISHED"]) if x["model_uri"] != model_uri]
        if users and not alternatives and not force:
            return {"ok": False, "error": "last published model in use (guard prevents service loss)"}
        self.mrv.retire(model_uri)
        self._withdraw(model_uri, "decommissioned")
        return {"ok": True, "affected_consumers": [u["consumer_id"] for u in users]}

    # ================================================================== selection (Sec. 12.1)
    def select(self, cid, svc, profile, constraints, exclude=(), max_p95=float("inf")):
        """Feasible set F_i over PUBLISHED artifacts (validated quality, p95 latency, memory, compatibility);
        choose min p95 latency; tie-break newest version then URI."""
        feas = []
        for a in self.store.artifacts(svc, ["PUBLISHED"]):
            if a["model_uri"] in exclude or self.store.deploy_state(cid, a["model_uri"]) == "FAILED":
                continue
            m = a["manifest"]
            if m["precision"] != profile["precision"] or m["execution_profile"]["architecture"] != profile["architecture"]:
                continue
            ok = use_cases.check_constraints(m["validation"], constraints, ("quality",))
            ok |= use_cases.check_constraints(m["runtime"], constraints, ("runtime",))
            if all(v is True for v in ok.values()) and m["runtime"]["p95_latency_ms"] < max_p95:
                feas.append((m["runtime"]["p95_latency_ms"], -a["version"], a["model_uri"]))
        return sorted(feas)[0][2] if feas else None

    # ================================================================== deployment / MEP events
    def _active(self, cid, svc):
        d = self.store.deployments(consumer_id=cid, service=svc, states=["ACTIVE"])
        return d[0]["model_uri"] if d else None

    def _standby(self, cid, svc):
        d = self.store.deployments(consumer_id=cid, service=svc, states=["STANDBY"])
        return d[-1]["model_uri"] if d else None

    def deploy(self, cid, svc, uri, mode=None):
        mode = mode or self.c["rollout"]
        cur = self._active(cid, svc)
        st = self._ctl(cid)
        if cur is None or mode == "direct":
            self._activate(cid, svc, uri, previous=cur)
            return
        dee_mode = "shadow" if mode == "shadow" else "canary"      # canary_v2 differs only in the decision rule
        self.store.deploy_move(cid, svc, uri, "SHADOW" if mode == "shadow" else "CANARY")
        st["rollout"] = {"uri": uri, "mode": mode, "start": st["window"]}
        self.store.event(cid, "deploy", {"mode": dee_mode, "fraction": self.c["canary_fraction"], **self.mrv.signed_manifest(uri)})

    def _activate(self, cid, svc, uri, previous=None):
        for s in self.store.deployments(consumer_id=cid, service=svc, states=["STANDBY"]):
            if s["model_uri"] != uri:
                self.store.deploy_move(cid, svc, s["model_uri"], "RETIRED")   # retain one standby version
        if previous and previous != uri:
            self.store.deploy_move(cid, svc, previous, "STANDBY")
        if self.store.deploy_state(cid, uri) != "ACTIVE":
            self.store.deploy_move(cid, svc, uri, "ACTIVE")
        st = self._ctl(cid)
        st.update(promoted_at=st["window"], rollout=None, next_allowed=st["window"] + self.c["cooldown_windows"])
        self.fa.reset_consumer_model(cid)
        self.store.event(cid, "activate", self.mrv.signed_manifest(uri))

    def _withdraw(self, uri, reason):
        """Retire every deployment of a withdrawn artifact; fall back to standby or a reselected model."""
        for d in self.store.deployments(model_uri=uri):
            if d["state"] in ("RETIRED",):
                continue
            cid, svc = d["consumer_id"], d["service"]
            was_active = d["state"] == "ACTIVE"
            self.store.deploy_move(cid, svc, uri, "RETIRED")
            self.store.event(cid, "revoke", {"model_uri": uri, "reason": reason})
            st = self._ctl(cid)
            if st["rollout"] and st["rollout"]["uri"] == uri:
                st["rollout"] = None
            if was_active:
                intent = self.store.intent_get(consumer_id=cid, service=svc)
                alt = self._standby(cid, svc)
                if alt and self.store.artifact(alt)["state"] == "PUBLISHED":
                    self._activate(cid, svc, alt)
                elif intent and (alt := self.select(cid, svc, intent["execution_profile"], intent["constraints"])):
                    self._activate(cid, svc, alt)

    def handle_load_failure(self, cid, svc, uri, reason):
        if reason in ("integrity", "signature"):
            self.mrv.quarantine(uri, reason)
            self._withdraw(uri, f"quarantined:{reason}")
            self.store.decision(cid, self._ctl(cid)["window"], "QUARANTINE_MODEL", reason, {"model_uri": uri}, self.c["policy_version"])
        else:
            state = self.store.deploy_state(cid, uri)
            if state in ("SHADOW", "CANARY", "ACTIVE"):
                self.store.deploy_move(cid, svc, uri, "FAILED")
                self.store.event(cid, "revoke", {"model_uri": uri, "reason": reason})
                if state == "ACTIVE" and (sb := self._standby(cid, svc)):
                    self._activate(cid, svc, sb)
            self._ctl(cid)["rollout"] = None
            self.store.decision(cid, self._ctl(cid)["window"], "ROLLBACK_MODEL", f"load failure: {reason}",
                                {"model_uri": uri}, self.c["policy_version"])

    # ================================================================== controller (Sec. 12)
    def on_report(self, report: dict):
        """Entry point after FA accepted a report. Drives rollout progress and lifecycle decisions."""
        cid = report["consumer_id"]
        intent = self.store.intent_get(consumer_id=cid, service=report.get("service"))
        if not intent:
            return
        with self.lock:
            st = self._ctl(cid)
            st["window"] = max(st["window"], int(report["window_id"]))
            if report["kind"] == "load_failure":
                self.handle_load_failure(cid, intent["service"], report["model_uri"], report.get("reason", "runtime"))
                return
            if report["kind"] != "ground_truth":
                return
            try:
                if report.get("role", "active") != "active":
                    self._progress_rollout(cid, intent)
                    return
                self._control(cid, intent, int(report["window_id"]))
            except TransitionError as e:          # record and continue: the report itself was valid
                self._decide(cid, int(report["window_id"]), "CONTINUE_EXECUTION", f"transition refused: {e}", {},
                             "controller_error")

    def _decide(self, cid, w, action, reason, obs, outcome=""):
        self.store.decision(cid, w, action, reason, obs, self.c["policy_version"] + f"/{self.policy}", outcome)

    def _control(self, cid, intent, w):
        st = self._ctl(cid)
        svc, cons = intent["service"], intent["constraints"]
        sla = self.fa.sla(cid, cons)
        violated = [k for k, v in sla.items() if v is False]
        obs = {"sla": sla, "quality": {k: v for k, v in self.fa.status.get(cid, {}).get("quality", {}).items()
                                       if isinstance(v, (int, float))}}
        # periodic baseline: retrain every P windows regardless of feedback
        if self.c["periodic_windows"] and w > 0 and w % self.c["periodic_windows"] == 0 and not st["pending"]:
            self._retrain(cid, intent, w, "periodic schedule", obs, data_from=None)
            return
        if not self.c["adapt"]:
            return
        k = self.c["violation_windows"]
        hist = st.setdefault("hist", [])
        hist.append(bool(violated)); del hist[:-max(k + 1, self.c["recovery_windows"])]
        pred = self._predict(st, obs["quality"], cons) if self.c.get("predictive_trigger") else None
        if not violated:
            if st["episode_start"] is not None and len(hist) >= self.c["recovery_windows"] and \
                    not any(hist[-self.c["recovery_windows"]:]):
                st["episode_start"] = None; st["epoch_scale"] = 1        # sustained recovery closes the episode
            if pred and pred["alarm"] and not st["pending"] and not st["rollout"] \
                    and w >= st.get("next_allowed", -10 ** 9) and st["adaptations"] < self.c["adaptation_budget"] \
                    and (st["promoted_at"] is None or w - st["promoted_at"] >= self.c["ewma_warmup_windows"]):
                obs["prediction"] = pred
                self._retrain(cid, intent, w, "predicted violation (EWMA margin trend)", obs, data_from=None, urgent=False)
            return
        if st["episode_start"] is None:
            st["episode_start"] = w
        # post-promotion guard -> authorized rollback to STANDBY
        if (self.c["rollback"] and st["promoted_at"] is not None and w - st["promoted_at"] <= self.c["rollback_guard_windows"]
                and sum(hist[-2:]) >= 2 and (sb := self._standby(cid, svc)) and self._quality_ok(sb, cid, svc, cons)):
            self.store.deploy_move(cid, svc, self._active(cid, svc), "FAILED")
            self._activate(cid, svc, sb)
            self._decide(cid, w, "ROLLBACK_MODEL", "post-promotion degradation", obs, sb)
            st["last_adapt"] = w
            return
        if sum(hist[-(k + 1):]) < k:                                    # hysteresis: k violations in last k+1 windows
            return self._decide(cid, w, "CONTINUE_EXECUTION", "hysteresis", obs)
        if st["pending"] or st["rollout"]:
            return self._decide(cid, w, "CONTINUE_EXECUTION", "adaptation in progress", obs)
        if w < st.get("next_allowed", -10 ** 9):
            return self._decide(cid, w, "CONTINUE_EXECUTION", "cooldown", obs)
        if st["adaptations"] >= self.c["adaptation_budget"]:
            return self._decide(cid, w, "CONTINUE_EXECUTION", "adaptation budget exhausted", obs, "budget_exhausted")
        quality_viol = [v for v in violated if v not in ("max_p95_latency_ms", "max_memory_mb")]
        if not quality_viol:                                     # runtime-only violation -> variant change
            cur = self._active(cid, svc)
            cur_p95 = self.store.artifact(cur)["manifest"]["runtime"]["p95_latency_ms"] if cur else float("inf")
            # V3 fix: a runtime violation is only resolved by a variant that is lighter than the active one
            # (V2 selected the fastest *other* admissible artifact, which could be slower than the active model)
            alt = self.select(cid, svc, intent["execution_profile"], cons, exclude={cur}, max_p95=cur_p95)
            if alt:
                # V3 (after the E17 pilot): the variant was validated against the intent's quality constraints and the
                # incumbent violates the intent, so the incumbent is not a valid quality reference for a shadow
                # comparison; activate directly with the rollback guard armed (same rationale as urgent rollout).
                self.deploy(cid, svc, alt, mode="direct")
                self._adapted(st, w, self.c["cooldown_windows"])
                return self._decide(cid, w, "CHANGE_MODEL_VARIANT", f"runtime violation {violated}", obs, alt)
            return self._decide(cid, w, "CONTINUE_EXECUTION", "no admissible variant", obs, "unsatisfied")
        if self.c["reuse_enabled"]:
            alt = self._reusable(cid, svc, intent)
            if alt:
                self.deploy(cid, svc, alt, mode=self.c.get("urgent_rollout"))
                self._adapted(st, w, self.c["cooldown_windows"])
                return self._decide(cid, w, "REUSE_MODEL", f"quality violation {quality_viol}", obs, alt)
        if self.c["training_data"] == "episode" and w - st["episode_start"] + 1 < self.c["min_episode_windows"]:
            return self._decide(cid, w, "CONTINUE_EXECUTION", "collecting post-change data", obs)
        self._retrain(cid, intent, w, f"quality violation {quality_viol}", obs,
                      data_from=st["episode_start"] if self.c["training_data"] == "episode" else None, urgent=True)

    def _sequential_ni(self, cid, intent, ro, cq):
        """canary_v2: sequential paired non-inferiority test. Within each window the DEE assigns samples at random to
        candidate (fraction f) or incumbent; d_w = relative improvement of the candidate's primary metric over the
        incumbent's in window w (paired by window). After n >= n_min pairs: accept if the one-sided (1-alpha) lower
        bound of mean(d) >= -delta (non-inferior); reject if the upper bound < -delta (inferior); reject at n_max
        (non-inferiority not shown). Parameters are fixed a priori (config), not tuned on final seeds."""
        from scipy import stats
        st, svc = self._ctl(cid), intent["service"]
        metric, sign = PRIMARY[intent["task"]]
        aq = {q["window_id"]: q for q in self.fa.active_quality(cid, [q["window_id"] for q in cq])}
        pairs = [(c[metric], aq[c["window_id"]][metric]) for c in cq
                 if c["window_id"] in aq and c.get(metric) is not None and aq[c["window_id"]].get(metric) is not None]
        n = len(pairs)
        if n < self.c["ni_min_windows"]:
            return
        d = np.array([sign * (c - i) / max(abs(i), 1e-9) for c, i in pairs])
        se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.inf
        t = stats.t.ppf(1 - self.c["ni_alpha"], n - 1)
        lcb, ucb, delta = d.mean() - t * se, d.mean() + t * se, self.c["ni_margin"]
        obs = {"design": "sequential_paired_noninferiority", "n": n, "mean_rel_diff": float(d.mean()),
               "lcb": float(lcb), "ucb": float(ucb), "margin": delta, "alpha": self.c["ni_alpha"]}
        if lcb >= -delta:
            self._activate(cid, svc, ro["uri"], previous=self._active(cid, svc))
            return self._decide(cid, st["window"], "DEPLOY_MODEL", "canary_v2 non-inferiority shown", obs, ro["uri"])
        if ucb < -delta or n >= self.c["ni_max_windows"]:
            self.store.deploy_move(cid, svc, ro["uri"], "FAILED")
            self.store.event(cid, "revoke", {"model_uri": ro["uri"], "reason": "canary_v2 rejected"})
            st["rollout"] = None
            return self._decide(cid, st["window"], "ROLLBACK_MODEL",
                                "canary_v2 inferior" if ucb < -delta else "canary_v2 non-inferiority not shown at n_max", obs, ro["uri"])

    def _adapted(self, st, w, cooldown):
        st["adaptations"] += 1; st["last_adapt"] = w; st["next_allowed"] = w + cooldown

    def _predict(self, st, q: dict, cons: dict) -> dict | None:
        """EWMA of the normalised quality margin to the intent thresholds and its recent slope (observed feedback only;
        the controller never receives the drift type). Alarm when the smoothed margin is small and the linear
        projection crosses zero within the forecast horizon."""
        margins = []
        for k, bound in cons.items():
            if k.startswith("max_") and k[4:] in q and k[4:] not in ("p95_latency_ms", "memory_mb"):
                margins.append((bound - q[k[4:]]) / max(abs(bound), 1e-9))
            elif k.startswith("min_") and k[4:] in q:
                margins.append((q[k[4:]] - bound) / max(abs(bound), 1e-9))
        if not margins:
            return None
        m = min(margins)
        a = self.c["ewma_alpha"]
        e = st.get("ewma")
        e = m if e is None or st.get("ewma_model") != st.get("promoted_at") else a * m + (1 - a) * e
        st["ewma"], st["ewma_model"] = e, st.get("promoted_at")
        eh = st.setdefault("ewma_hist", []); eh.append(e); del eh[:-(self.c["slope_windows"] + 1)]
        slope = (eh[-1] - eh[0]) / (len(eh) - 1) if len(eh) > 1 else 0.0
        alarm = (len(eh) > self.c["slope_windows"] and e < self.c["margin_fraction"] and slope < 0
                 and e + slope * self.c["forecast_horizon_windows"] < 0)
        return {"margin": m, "ewma": e, "slope": slope, "alarm": bool(alarm)}

    def _retrain(self, cid, intent, w, reason, obs, data_from, urgent=False):
        st = self._ctl(cid)
        st["pending"] = True
        self._adapted(st, w, self.c["cooldown_windows"])
        it = copy.deepcopy(intent)
        if data_from is not None:
            k = max(len([r for r in self.daaas.recent(cid, intent["service"], 10 ** 6) if r[0] >= data_from - 1]),
                    self.c["min_episode_windows"])
            it.setdefault("training", {})["window_count"] = k
        else:
            it.setdefault("training", {})["window_count"] = self.cfg["daaas"]["recent_windows_for_training"]
        it["training"]["validation_windows"] = self.c["validation_windows"]
        opts, action = {"epoch_scale": st["epoch_scale"]}, "RETRAIN_MODEL"
        if urgent and self.c.get("urgent_rollout"):
            opts["mode"] = self.c["urgent_rollout"]          # incumbent violating: skip observation, rollback guard armed
        elif not urgent and self.c.get("predictive_trigger"):
            action = "PREDICTIVE_RETRAIN"
        cur = self._active(cid, intent["service"])
        scarce = data_from is not None and it["training"]["window_count"] < self.c["full_retrain_windows"]
        if self.c["fine_tune"] and scarce and cur in self.states:
            opts["init_state"], action = self.states[cur], "FINE_TUNE_MODEL"     # scarce post-change data
        rid, _ = self.submit(it, idem_key=f"{cid}:adapt:{w}", trigger="feedback", opts=opts)
        job = self.store.job(rid)
        self._decide(cid, w, action, reason, obs, f"{rid}:{job['state'] if job else 'submitted'}")
        if job and job["state"] in ("REJECTED", "FAILED"):       # bounded escalation + short retry backoff
            st["epoch_scale"] = min(st["epoch_scale"] * 2, self.c["max_epoch_escalation"])
            st["next_allowed"] = w + self.c["retry_backoff_windows"]

    def _quality_ok(self, uri, cid, svc, cons):
        recent = self.daaas.recent(cid, svc, self.c["reuse_eval_windows"])
        if not recent:
            return False
        X = np.concatenate([r[1] for r in recent]); y = np.concatenate([r[2] for r in recent])
        m = self.mrv.evaluate(uri, X, y)
        return all(v is True for v in use_cases.check_constraints(m, cons, ("quality",)).values())

    def _reusable(self, cid, svc, intent):
        """REUSE_MODEL: a retained validated version that satisfies the intent on the most recent labeled data."""
        cur = self._active(cid, svc)
        recent = self.daaas.recent(cid, svc, self.c["reuse_eval_windows"])
        if not recent:
            return None
        X = np.concatenate([r[1] for r in recent]); y = np.concatenate([r[2] for r in recent])
        metric, sign = PRIMARY[intent["task"]]
        best = None
        self.last_reuse_eval = []
        for a in self.store.artifacts(svc, ["PUBLISHED"]):
            if a["model_uri"] == cur or a["manifest"]["precision"] != intent["execution_profile"]["precision"] \
                    or self.store.deploy_state(cid, a["model_uri"]) == "FAILED":       # rejected for this consumer
                continue
            m = self.mrv.evaluate(a["model_uri"], X, y)
            self.last_reuse_eval.append((a["model_uri"], m.get(metric)))
            if all(v is True for v in use_cases.check_constraints(m, intent["constraints"], ("quality",)).values()):
                score = sign * m[metric]
                if best is None or score > best[0]:
                    best = (score, a["model_uri"])
        return best[1] if best else None

    def _progress_rollout(self, cid, intent):
        st = self._ctl(cid)
        ro = st["rollout"]
        if not ro:
            return
        cq = self.fa.candidate_quality(cid, ro["uri"])
        if ro["mode"] == "canary_v2":
            return self._sequential_ni(cid, intent, ro, cq)
        if len(cq) < self.c["observation_windows"]:
            return
        metric, sign = PRIMARY[intent["task"]]
        wins = [q["window_id"] for q in cq]
        aq = self.fa.active_quality(cid, wins)
        cand = float(np.mean([q[metric] for q in cq]))
        inc = float(np.mean([q[metric] for q in aq])) if aq else None
        compliant = sum(all(v is True for v in use_cases.check_constraints(q, intent["constraints"], ("quality",)).values())
                        for q in cq)
        better = inc is None or sign * cand >= sign * inc - self.c["promotion_epsilon"]
        obs = {"candidate": cand, "incumbent": inc, "compliant_windows": compliant, "observed": len(cq)}
        svc = intent["service"]
        inc_compliant = sum(all(v is True for v in use_cases.check_constraints(q, intent["constraints"], ("quality",)).values())
                            for q in aq)
        # promote improvements; when the incumbent itself is compliant, also require candidate compliance
        if better and (compliant >= (len(cq) + 1) // 2 or inc_compliant < (len(aq) + 1) // 2):
            self._activate(cid, svc, ro["uri"], previous=self._active(cid, svc))
            self._decide(cid, st["window"], "DEPLOY_MODEL", f"{ro['mode']} promotion", obs, ro["uri"])
        else:
            self.store.deploy_move(cid, svc, ro["uri"], "FAILED")
            self.store.event(cid, "revoke", {"model_uri": ro["uri"], "reason": "promotion criteria not met"})
            st["rollout"] = None
            self._decide(cid, st["window"], "ROLLBACK_MODEL", f"{ro['mode']} rejected candidate", obs, ro["uri"])
