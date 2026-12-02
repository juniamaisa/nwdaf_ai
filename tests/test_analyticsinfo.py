"""Nnwdaf_AnalyticsInfo (TS 29.520 subset): semantics, error causes, authorization and 3GPP schema conformance."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from dee.session import ConsumerSession
from experiments.testbed import Testbed
from nwdaf import analyticsinfo as ai
from nwdaf.oas_check import API_DIR, validate

URL = "/nnwdaf-analyticsinfo/v1/analytics"
HAS_APIS = (API_DIR / "TS29520_Nnwdaf_AnalyticsInfo.yaml").exists()


@pytest.fixture(scope="module")
def tb():
    tb = Testbed("static", seed=3)
    s = ConsumerSession(tb.client, tb.token("upf-a"), tb.cfg, "load_prediction", "upf-a", "stationary", 3, 6, 48, 500)
    s.admit()
    for w in range(4):
        s.step(w)
    yield tb
    tb.client.close()


def get(tb, scopes=("analyticsinfo",), token=True, **params):
    h = {"Authorization": f"Bearer {tb.token('anlf-1', scopes)}"} if token else {}
    return tb.client.get(URL, params=params, headers=h)


def test_nf_load_prediction_from_lifecycle(tb):
    r = get(tb, **{"event-id": "NF_LOAD", "event-filter": json.dumps({"nfTypes": ["UPF"]})})
    assert r.status_code == 200
    body = r.json()
    (info,) = body["nfLoadLevelInfos"]
    st = tb.fw.fa.status["upf-a"]
    assert info["nfType"] == "UPF" and info["nfInstanceId"] == ai.nf_instance_id("upf-a")
    assert info["nfLoadLevelAverage"] == round(100 * st["runtime"]["mean_score"])     # value comes from the DEE forecast
    assert info["nfLoadLevelpeak"] >= info["nfLoadLevelAverage"]
    assert 0 <= info["confidence"] <= 100
    if HAS_APIS:
        assert validate(body, "TS29520_Nnwdaf_AnalyticsInfo.yaml", "AnalyticsData") == []


def test_filters_and_no_content(tb):
    assert get(tb, **{"event-id": "NF_LOAD", "event-filter": json.dumps({"nfTypes": ["AMF"]})}).status_code == 204
    nid = ai.nf_instance_id("upf-a")
    assert get(tb, **{"event-id": "NF_LOAD", "event-filter": json.dumps({"nfInstanceIds": [nid]})}).status_code == 200


@pytest.mark.parametrize("params,cause", [
    ({}, "MANDATORY_QUERY_PARAM_MISSING"),
    ({"event-id": "UE_MOBILITY"}, "INVALID_QUERY_PARAM"),
    ({"event-id": "NF_LOAD", "event-filter": "{bad"}, "INVALID_QUERY_PARAM"),
])
def test_bad_requests(tb, params, cause):
    r = get(tb, **params)
    assert r.status_code == 400 and r.json()["cause"] == cause
    assert r.headers["content-type"].startswith("application/problem+json")
    if HAS_APIS:
        assert validate(r.json(), "TS29571_CommonData.yaml", "ProblemDetails") == []


def test_statistics_and_mixed_windows_rejected(tb):
    now = datetime.now(timezone.utc)
    f = lambda d: (now + timedelta(seconds=d)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    r = get(tb, **{"event-id": "NF_LOAD", "ana-req": json.dumps({"startTs": f(-600), "endTs": f(600)})})
    assert r.status_code == 400 and r.json()["cause"] == "BOTH_STAT_PRED_NOT_ALLOWED"
    r = get(tb, **{"event-id": "NF_LOAD", "ana-req": json.dumps({"startTs": f(-600), "endTs": f(-60)})})
    assert r.status_code == 400 and r.json()["cause"] == "UNAVAILABLE_DATA"
    r = get(tb, **{"event-id": "NF_LOAD", "ana-req": json.dumps({"startTs": f(60), "endTs": f(600)})})
    assert r.status_code == 200


def test_authorization(tb):
    assert get(tb, token=False, **{"event-id": "NF_LOAD"}).status_code == 401
    assert get(tb, scopes=("mep",), **{"event-id": "NF_LOAD"}).status_code == 403
