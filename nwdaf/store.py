"""Persistent lifecycle state (SQLite, WAL) and the three explicit state machines.

Job state       : lifecycle request (MTCP) progress.
Artifact state  : immutable model artifact governance (MRV).
Deployment state: consumer-specific execution state (MEP/DEE).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

JOB_TRANSITIONS = {
    "REQUESTED": {"DATA_COLLECTION", "REUSED", "REJECTED", "FAILED"},
    "DATA_COLLECTION": {"TRAINING", "FAILED"},
    "TRAINING": {"VALIDATION", "FAILED"},
    "VALIDATION": {"PUBLISHED", "REJECTED", "FAILED"},
    "PUBLISHED": set(), "REUSED": set(), "REJECTED": set(), "FAILED": set(),
}
ARTIFACT_TRANSITIONS = {
    "VALIDATED": {"PUBLISHED", "QUARANTINED"},
    "PUBLISHED": {"RETIRED", "QUARANTINED"},
    "FAILED": set(), "RETIRED": set(), "QUARANTINED": set(),
}
DEPLOYMENT_TRANSITIONS = {
    None: {"SHADOW", "CANARY", "ACTIVE"},
    "SHADOW": {"CANARY", "ACTIVE", "FAILED", "RETIRED"},
    "CANARY": {"ACTIVE", "FAILED", "RETIRED"},
    "ACTIVE": {"STANDBY", "FAILED", "RETIRED"},
    "STANDBY": {"ACTIVE", "RETIRED"},
    "FAILED": {"RETIRED"},
    # a superseded (RETIRED) deployment of a still-PUBLISHED artifact may be deployed again (model reuse);
    # the artifact-state guard below still blocks retired/quarantined artifacts
    "RETIRED": {"SHADOW", "CANARY", "ACTIVE"},
}
LOADABLE_ARTIFACT_STATES = {"PUBLISHED"}   # no-stale-load: RETIRED/QUARANTINED/FAILED never (re)activated

SCHEMA = """
CREATE TABLE IF NOT EXISTS intents(intent_id TEXT PRIMARY KEY, consumer_id TEXT, service TEXT, body TEXT, outcome TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS jobs(request_id TEXT PRIMARY KEY, idem_key TEXT UNIQUE, intent_id TEXT, trigger TEXT,
    state TEXT, history TEXT, result TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS artifacts(model_uri TEXT PRIMARY KEY, model_id TEXT, version INTEGER, service TEXT,
    sha256 TEXT, size INTEGER, state TEXT, manifest TEXT, signature TEXT, gates TEXT, request_id TEXT UNIQUE, ts REAL,
    UNIQUE(model_id, version));
CREATE TABLE IF NOT EXISTS deployments(consumer_id TEXT, service TEXT, model_uri TEXT, state TEXT, ts REAL,
    PRIMARY KEY(consumer_id, model_uri));
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, consumer_id TEXT, kind TEXT, body TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, consumer_id TEXT, window_id INTEGER,
    action TEXT, reason TEXT, observations TEXT, policy TEXT, outcome TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS feedback(consumer_id TEXT, model_uri TEXT, window_id INTEGER, kind TEXT, body TEXT, ts REAL,
    PRIMARY KEY(consumer_id, model_uri, window_id, kind));
"""


class TransitionError(Exception):
    pass


class Store:
    """Thread-safe SQLite store. One connection, serialized by a lock (KISS; adequate for the evaluated load)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    def q(self, sql: str, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def tx(self):
        """Context manager for an atomic transaction."""
        store = self

        class _Tx:
            def __enter__(self):
                store.lock.acquire()
                store.db.execute("BEGIN IMMEDIATE")
                return store

            def __exit__(self, et, ev, tb):
                try:
                    store.db.execute("ROLLBACK" if et else "COMMIT")
                finally:
                    store.lock.release()
                return False
        return _Tx()

    # ------------------------------------------------------------------ jobs
    def job_create(self, request_id, idem_key, intent_id, trigger):
        with self.tx():
            r = self.db.execute("SELECT request_id FROM jobs WHERE idem_key=?", (idem_key,)).fetchall()
            if r:
                return r[0][0], False
            self.db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?)",
                            (request_id, idem_key, intent_id, trigger, "REQUESTED",
                             json.dumps([["REQUESTED", time.time()]]), "{}", time.time()))
            return request_id, True

    def job_move(self, request_id, new_state, result: dict | None = None):
        with self.tx():
            state, hist, res = self.db.execute(
                "SELECT state, history, result FROM jobs WHERE request_id=?", (request_id,)).fetchone()
            if new_state not in JOB_TRANSITIONS[state]:
                raise TransitionError(f"job {request_id}: {state}->{new_state} not allowed")
            hist = json.loads(hist) + [[new_state, time.time()]]
            res = {**json.loads(res), **(result or {})}
            self.db.execute("UPDATE jobs SET state=?, history=?, result=?, ts=? WHERE request_id=?",
                            (new_state, json.dumps(hist), json.dumps(res), time.time(), request_id))

    def job(self, request_id):
        r = self.q("SELECT request_id, intent_id, trigger, state, history, result FROM jobs WHERE request_id=?",
                   (request_id,))
        if not r:
            return None
        rid, iid, trig, st, hist, res = r[0]
        return {"request_id": rid, "intent_id": iid, "trigger": trig, "state": st,
                "history": json.loads(hist), "result": json.loads(res)}

    # ------------------------------------------------------------------ artifacts
    def artifact_insert(self, row: dict) -> bool:
        """Transactionally idempotent publication record: UNIQUE(request_id) yields a single persistent effect."""
        with self.tx():
            if self.db.execute("SELECT 1 FROM artifacts WHERE request_id=?", (row["request_id"],)).fetchall():
                return False
            self.db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                row["model_uri"], row["model_id"], row["version"], row["service"], row["sha256"], row["size"],
                row["state"], json.dumps(row["manifest"]), row.get("signature", ""), json.dumps(row["gates"]),
                row["request_id"], time.time()))
            return True

    def artifact_move(self, model_uri, new_state):
        with self.tx():
            (state,) = self.db.execute("SELECT state FROM artifacts WHERE model_uri=?", (model_uri,)).fetchone()
            if new_state not in ARTIFACT_TRANSITIONS[state]:
                raise TransitionError(f"artifact {model_uri}: {state}->{new_state} not allowed")
            self.db.execute("UPDATE artifacts SET state=?, ts=? WHERE model_uri=?", (new_state, time.time(), model_uri))

    def artifact_set_signature(self, model_uri, manifest, signature):
        self.q("UPDATE artifacts SET manifest=?, signature=? WHERE model_uri=?",
               (json.dumps(manifest), signature, model_uri))

    def artifacts(self, service=None, states=None):
        sql, args = "SELECT model_uri, model_id, version, service, sha256, size, state, manifest, signature, gates, request_id FROM artifacts", []
        cond = []
        if service:
            cond.append("service=?"); args.append(service)
        if states:
            cond.append(f"state IN ({','.join('?' * len(states))})"); args += list(states)
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        keys = ["model_uri", "model_id", "version", "service", "sha256", "size", "state", "manifest", "signature",
                "gates", "request_id"]
        out = []
        for r in self.q(sql + " ORDER BY ts", args):
            d = dict(zip(keys, r))
            d["manifest"], d["gates"] = json.loads(d["manifest"]), json.loads(d["gates"])
            out.append(d)
        return out

    def artifact(self, model_uri):
        r = [a for a in self.artifacts() if a["model_uri"] == model_uri]
        return r[0] if r else None

    def next_version(self, model_id) -> int:
        (v,) = self.q("SELECT COALESCE(MAX(version),0) FROM artifacts WHERE model_id=?", (model_id,))[0]
        return v + 1

    # ------------------------------------------------------------------ deployments
    def deploy_state(self, consumer_id, model_uri):
        r = self.q("SELECT state FROM deployments WHERE consumer_id=? AND model_uri=?", (consumer_id, model_uri))
        return r[0][0] if r else None

    def deploy_move(self, consumer_id, service, model_uri, new_state):
        with self.tx():
            r = self.db.execute("SELECT state FROM deployments WHERE consumer_id=? AND model_uri=?",
                                (consumer_id, model_uri)).fetchall()
            cur = r[0][0] if r else None
            if new_state not in DEPLOYMENT_TRANSITIONS[cur]:
                raise TransitionError(f"deployment {consumer_id}/{model_uri}: {cur}->{new_state} not allowed")
            if new_state in {"SHADOW", "CANARY", "ACTIVE"}:
                (ast,) = self.db.execute("SELECT state FROM artifacts WHERE model_uri=?", (model_uri,)).fetchone()
                if ast not in LOADABLE_ARTIFACT_STATES:
                    raise TransitionError(f"artifact {model_uri} is {ast}: activation refused (no-stale-load)")
            if new_state == "ACTIVE":
                other = self.db.execute("SELECT model_uri FROM deployments WHERE consumer_id=? AND service=? AND "
                                        "state='ACTIVE' AND model_uri<>?", (consumer_id, service, model_uri)).fetchall()
                if other:
                    raise TransitionError(f"{consumer_id} already has ACTIVE {other[0][0]}")
            self.db.execute("INSERT OR REPLACE INTO deployments VALUES(?,?,?,?,?)",
                            (consumer_id, service, model_uri, new_state, time.time()))
            return cur

    def deployments(self, consumer_id=None, service=None, model_uri=None, states=None):
        sql, args, cond = "SELECT consumer_id, service, model_uri, state FROM deployments", [], []
        for col, val in (("consumer_id", consumer_id), ("service", service), ("model_uri", model_uri)):
            if val:
                cond.append(f"{col}=?"); args.append(val)
        if states:
            cond.append(f"state IN ({','.join('?' * len(states))})"); args += list(states)
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        return [dict(zip(["consumer_id", "service", "model_uri", "state"], r)) for r in self.q(sql + " ORDER BY ts", args)]

    # ------------------------------------------------------------------ events / decisions / intents
    def event(self, consumer_id, kind, body: dict) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO events(consumer_id, kind, body, ts) VALUES(?,?,?,?)",
                                  (consumer_id, kind, json.dumps(body), time.time()))
            return cur.lastrowid

    def events_after(self, consumer_id, after: int):
        return [{"seq": s, "kind": k, **json.loads(b)} for s, k, b in
                self.q("SELECT seq, kind, body FROM events WHERE consumer_id=? AND seq>? ORDER BY seq",
                       (consumer_id, after))]

    def decision(self, consumer_id, window_id, action, reason, observations, policy, outcome=""):
        self.q("INSERT INTO decisions(consumer_id, window_id, action, reason, observations, policy, outcome, ts) "
               "VALUES(?,?,?,?,?,?,?,?)", (consumer_id, window_id, action, reason, json.dumps(observations), policy,
                                           outcome, time.time()))

    def decisions(self, consumer_id=None):
        rows = self.q("SELECT consumer_id, window_id, action, reason, observations, policy, outcome, ts FROM decisions"
                      + (" WHERE consumer_id=?" if consumer_id else "") + " ORDER BY id",
                      (consumer_id,) if consumer_id else ())
        keys = ["consumer_id", "window_id", "action", "reason", "observations", "policy", "outcome", "ts"]
        return [dict(zip(keys, r)) for r in rows]

    def intent_put(self, intent: dict):
        self.q("INSERT OR REPLACE INTO intents VALUES(?,?,?,?,?,?)", (intent["intent_id"], intent["consumer_id"],
               intent["service"], json.dumps(intent), "", time.time()))

    def intent_get(self, intent_id=None, consumer_id=None, service=None):
        if intent_id:
            r = self.q("SELECT body FROM intents WHERE intent_id=?", (intent_id,))
        else:
            r = self.q("SELECT body FROM intents WHERE consumer_id=? AND service=? ORDER BY ts DESC LIMIT 1",
                       (consumer_id, service))
        return json.loads(r[0][0]) if r else None

    def intent_outcome(self, intent_id, outcome):
        self.q("UPDATE intents SET outcome=? WHERE intent_id=?", (outcome, intent_id))

    def feedback_put(self, consumer_id, model_uri, window_id, kind, body) -> bool:
        """Deduplicated feedback persistence; returns False for a duplicate report."""
        with self.lock:
            cur = self.db.execute("INSERT OR IGNORE INTO feedback VALUES(?,?,?,?,?,?)",
                                  (consumer_id, model_uri, window_id, kind, json.dumps(body), time.time()))
            return cur.rowcount == 1
