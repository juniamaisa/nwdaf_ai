"""NRF integration (Nnrf_NFManagement / Nnrf_NFDiscovery, TS 29.510) for NWDAF-AIaaS (V3).

The management service registers as an NF of type NWDAF and keeps the registration alive with heartbeats; DEEs
discover it through the NRF instead of a configured endpoint.

Advertised services (final, 2026-11-29): only services that are implemented. The profile advertises
`nnwdaf-analyticsinfo` (TS 29.520 Nnwdaf_AnalyticsInfo, NF_LOAD subset, nwdaf/analyticsinfo.py) and
nwdafInfo.nwdafEvents = [NF_LOAD]. MTCP and MEP, the proposed lifecycle interfaces, are served under the same
apiRoot (/mtcp/..., /mep/...); they are not 3GPP services and therefore are not advertised as such (the Open5GS NRF
drops non-standard service names). Earlier V3 runs (E13-E21, until 2026-11-29) advertised the Rel-18 names
nnwdaf-mlmodeltraining/-provision/-monitor as a discovery mapping without implementing those operations; that
mapping was removed.
The SBI between NFs is HTTP/2 over cleartext (prior knowledge), as configured in the Open5GS testbed.
"""
from __future__ import annotations

import threading
import time
import uuid

import httpx

ANALYTICS = "nnwdaf-analyticsinfo"


def client(nrf_uri: str) -> httpx.Client:
    return httpx.Client(base_url=nrf_uri, http1=False, http2=True, timeout=5, trust_env=False)


def profile(instance_id: str, ip: str, port: int, plmn=("999", "70"), heartbeat_s: int = 10) -> dict:
    svc = [{"serviceInstanceId": "analyticsinfo", "serviceName": ANALYTICS, "scheme": "https", "nfServiceStatus": "REGISTERED",
            "versions": [{"apiVersionInUri": "v1", "apiFullVersion": "1.3.0"}],
            "ipEndPoints": [{"ipv4Address": ip, "port": port}]}]
    return {"nfInstanceId": instance_id, "nfType": "NWDAF", "nfStatus": "REGISTERED", "heartBeatTimer": heartbeat_s,
            "plmnList": [{"mcc": plmn[0], "mnc": plmn[1]}], "ipv4Addresses": [ip], "nfServices": svc,
            "nwdafInfo": {"nwdafEvents": ["NF_LOAD"]}}


class Registration:
    """PUT the NF profile, then PATCH heartbeats every heartBeatTimer seconds; re-register on 404."""

    def __init__(self, nrf_uri: str, ip: str, port: int, instance_id: str | None = None):
        self.nrf_uri, self.ip, self.port = nrf_uri, ip, port
        self.id = instance_id or str(uuid.uuid5(uuid.NAMESPACE_DNS, f"nwdaf-aiaas-{ip}:{port}"))
        self.log: list[dict] = []
        self.stop = threading.Event()

    def _record(self, op, r=None, err=None):
        self.log.append({"t": time.time(), "op": op, "status": getattr(r, "status_code", None),
                         "http_version": getattr(r, "http_version", None), "error": err})
        del self.log[:-200]

    def register(self, c):
        r = c.put(f"/nnrf-nfm/v1/nf-instances/{self.id}", json=profile(self.id, self.ip, self.port))
        self._record("register", r)
        return r

    def run(self):
        hb = 10
        with client(self.nrf_uri) as c:
            while not self.stop.is_set():
                try:
                    if not any(e["op"] == "register" and e["status"] in (200, 201) for e in self.log):
                        r = self.register(c)
                        if r.status_code in (200, 201):
                            hb = r.json().get("heartBeatTimer", hb)
                    else:
                        r = c.patch(f"/nnrf-nfm/v1/nf-instances/{self.id}",
                                    json=[{"op": "replace", "path": "/nfStatus", "value": "REGISTERED"}],
                                    headers={"content-type": "application/json-patch+json"})
                        self._record("heartbeat", r)
                        if r.status_code == 404:          # NRF restarted or registration expired
                            self.log = [e for e in self.log if e["op"] != "register"]
                except httpx.HTTPError as e:
                    self._record("error", err=repr(e)[:200])
                self.stop.wait(hb)

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="nrf-registration").start()
        return self


def discover(nrf_uri: str, requester: str = "UPF", service: str = ANALYTICS) -> str:
    """Nnrf_NFDiscovery: https apiRoot of an NWDAF instance offering `service`. The DEE uses the same apiRoot for MTCP
    and MEP (non-standard interfaces of the discovered NWDAF-AIaaS instance)."""
    with client(nrf_uri) as c:
        r = c.get("/nnrf-disc/v1/nf-instances",
                  params={"target-nf-type": "NWDAF", "requester-nf-type": requester, "service-names": service})
        r.raise_for_status()
        for inst in r.json().get("nfInstances", []):
            for s in inst.get("nfServices", []):
                if s.get("serviceName") == service and s.get("ipEndPoints"):
                    ep = s["ipEndPoints"][0]
                    return f"https://{ep['ipv4Address']}:{ep.get('port', 443)}"
    raise LookupError(f"no NWDAF instance offering {service} registered at {nrf_uri}")


_resolved: dict = {}


def manager_url(requester: str = "UPF") -> str:
    """NWDAF_BASE_URL if configured; otherwise NRF discovery via NWDAF_NRF_URI (cached, retried until registered)."""
    import os
    if os.environ.get("NWDAF_BASE_URL"):
        return os.environ["NWDAF_BASE_URL"]
    if "url" not in _resolved:
        nrf, last = os.environ["NWDAF_NRF_URI"], None
        for _ in range(30):
            try:
                _resolved["url"] = discover(nrf, requester)
                _resolved["via"] = "nrf"
                break
            except (LookupError, httpx.HTTPError) as e:
                last = e
                time.sleep(2)
        else:
            raise RuntimeError(f"NRF discovery failed: {last!r}")
    return _resolved["url"]
