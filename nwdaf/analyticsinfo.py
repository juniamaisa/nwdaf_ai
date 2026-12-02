"""Minimal Nnwdaf_AnalyticsInfo (3GPP TS 29.520, Rel-18 OpenAPI 1.3.0-alpha.6) for NWDAF-AIaaS (V3 final).

Implemented subset (everything else is rejected explicitly):
  GET {apiRoot}/nnwdaf-analyticsinfo/v1/analytics
    event-id      NF_LOAD only (other events: 400 INVALID_QUERY_PARAM; missing: 400 MANDATORY_QUERY_PARAM_MISSING)
    event-filter  EventFilter: nfTypes, nfInstanceIds honoured; other attributes ignored
    ana-req       EventReportingRequirement: startTs/endTs select statistics vs prediction. Only prediction is
                  offered: a window in the past -> 400 UNAVAILABLE_DATA; past start and future end ->
                  400 BOTH_STAT_PRED_NOT_ALLOWED (TS 29.520 failure causes)
  200 AnalyticsData{start, expiry, timeStampGen, nfLoadLevelInfos[]}; 204 when no analytics match.
  OAuth2 scope nnwdaf-analyticsinfo (framework token endpoint; the Open5GS NRF offers no token service).

Source of the analytics: the AI lifecycle itself. Each DEE serving a UC3 (load_prediction) model reports per window
the mean and peak of its load forecast (MEP runtime report); the feedback aggregator keeps the latest report and the
latest labelled quality. Mapping (implementation-specific, documented):
  nfType            from the intent's data_source, daaas://<nf>/load  (UPF in the testbed)
  nfInstanceId      UUIDv5(consumer_id): the DEE's consumer identity (Open5GS UPFs do not register in the NRF)
  nfLoadLevelAverage / nfLoadLevelpeak  round(100 * forecast mean / peak), normalised load in percent of the
                    configured capacity (UPF user-plane throughput)
  confidence        round(100 * max(0, 1 - MAE_last / max_mae)) from the latest ground-truth report and the intent
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone

SCOPE = "nnwdaf-analyticsinfo"
VALIDITY_S = 60          # expiry of a prediction after generation


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def nf_instance_id(consumer_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"nwdaf-aiaas-consumer:{consumer_id}"))


class QueryError(Exception):
    def __init__(self, cause: str, detail: str, param: str | None = None):
        super().__init__(detail)
        self.cause, self.detail, self.param = cause, detail, param


def _json_param(name: str, raw: str | None):
    if raw is None:
        return None
    try:
        v = json.loads(raw)
        if not isinstance(v, dict):
            raise ValueError("not an object")
        return v
    except ValueError as e:
        raise QueryError("INVALID_QUERY_PARAM", f"{name}: {e}", name)


def nf_load_infos(fw, event_filter: dict | None) -> list[dict]:
    types = set((event_filter or {}).get("nfTypes") or [])
    ids = set((event_filter or {}).get("nfInstanceIds") or [])
    out = []
    for cid, st in list(fw.fa.status.items()):
        rt = st.get("runtime") or {}
        if "mean_score" not in rt:
            continue
        intent = fw.store.intent_get(consumer_id=cid, service="load_prediction")
        if not intent:
            continue
        src = intent.get("data_source", "")
        nf_type = src.split("://", 1)[-1].split("/", 1)[0].upper() if src.startswith("daaas://") else None
        if not nf_type or (types and nf_type not in types):
            continue
        nid = nf_instance_id(cid)
        if ids and nid not in ids:
            continue
        info = {"nfType": nf_type, "nfInstanceId": nid, "nfStatus": {"statusRegistered": 100},
                "nfLoadLevelAverage": int(round(100 * max(0.0, rt["mean_score"]))),
                "nfLoadLevelpeak": int(round(100 * max(0.0, rt.get("max_score", rt["mean_score"]))))}
        q, bound = st.get("quality") or {}, (intent.get("constraints") or {}).get("max_mae")
        if "mae" in q and bound:
            info["confidence"] = int(round(100 * max(0.0, 1.0 - q["mae"] / bound)))
        out.append(info)
    return out


def analytics(fw, event_id: str | None, event_filter: str | None, ana_req: str | None, now: float | None = None):
    """Returns (status, body). Raises QueryError for 400 cases."""
    now = now or time.time()
    if not event_id:
        raise QueryError("MANDATORY_QUERY_PARAM_MISSING", "event-id is mandatory", "event-id")
    if event_id != "NF_LOAD":
        raise QueryError("INVALID_QUERY_PARAM", f"event-id {event_id} not supported (supported: NF_LOAD)", "event-id")
    ef = _json_param("event-filter", event_filter)
    req = _json_param("ana-req", ana_req) or {}
    try:
        start = parse_ts(req["startTs"]) if "startTs" in req else None
        end = parse_ts(req["endTs"]) if "endTs" in req else None
    except ValueError as e:
        raise QueryError("INVALID_QUERY_PARAM", f"ana-req: {e}", "ana-req")
    if start is not None and end is not None and start < now < end:
        raise QueryError("BOTH_STAT_PRED_NOT_ALLOWED", "start in the past and end in the future", "ana-req")
    if end is not None and end <= now:
        raise QueryError("UNAVAILABLE_DATA", "statistics are not provided; only predictions", "ana-req")
    infos = nf_load_infos(fw, ef)
    if not infos:
        return 204, None
    return 200, {"start": iso(max(now, start or now)), "expiry": iso(now + VALIDITY_S), "timeStampGen": iso(now),
                 "nfLoadLevelInfos": infos}
