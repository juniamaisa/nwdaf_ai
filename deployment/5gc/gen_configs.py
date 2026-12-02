"""Generates Open5GS, UERANSIM and subscriber configuration for the containerized 5G testbed from the upstream
templates of the pinned sources (deployment/5gc/src), changing only addresses, client endpoints and file paths.

Topology (Docker networks):  core5g 10.55.0.0/24 (SBI, N2, N3, N4)   n6 10.56.0.0/24 (UPF <-> data network)
NFs register directly with the NRF (no SCP). UE pool 10.45.0.0/16 behind the UPF's ogstun.
Run: python3 deployment/5gc/gen_configs.py   (writes deployment/5gc/configs/ and deployment/5gc/compose.5gc.yaml)
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
OUT = HERE / "configs"
IP = {"mongo": "10.55.0.2", "smf": "10.55.0.4", "amf": "10.55.0.5", "upf": "10.55.0.7", "nrf": "10.55.0.10",
      "ausf": "10.55.0.11", "udm": "10.55.0.12", "pcf": "10.55.0.13", "nssf": "10.55.0.14", "bsf": "10.55.0.15",
      "udr": "10.55.0.20", "gnb": "10.55.0.30", "ue": "10.55.0.31", "nwdaf": "10.55.0.40"}
UPF_N6, DN = "10.56.0.7", "10.56.0.10"
NFS = ["nrf", "ausf", "udm", "udr", "pcf", "nssf", "bsf", "smf", "amf", "upf"]
# Restart policy: "no" for experiments (validated configuration; faults are injected deliberately);
# run_framework.sh exports NWDAF_RESTART=unless-stopped for continuous operation.
RESTART = "${NWDAF_RESTART:-no}"
N_UE = 4


def load_tpl(nf):
    t = (SRC / "open5gs/configs/open5gs" / f"{nf}.yaml.in").read_text()
    t = t.replace("@localstatedir@", "/var").replace("@sysconfdir@", "/opt/open5gs/etc")
    return yaml.safe_load(t)


def sbi(cfg, nf):
    s = cfg[nf]["sbi"]
    s["server"] = [{"address": IP[nf], "port": 7777}]
    if nf != "nrf":
        s["client"] = {"nrf": [{"uri": f"http://{IP['nrf']}:7777"}]}
    if "metrics" in cfg[nf]:
        cfg[nf]["metrics"]["server"] = [{"address": "0.0.0.0", "port": 9090}]


def main():
    OUT.mkdir(exist_ok=True)
    for nf in NFS:
        c = load_tpl(nf)
        c["logger"] = {"level": "info"}                    # log to stdout (docker logs = evidence)
        if "db_uri" in c:
            c["db_uri"] = f"mongodb://{IP['mongo']}/open5gs"
        if nf != "upf":
            sbi(c, nf)
        if nf == "nssf":
            c["nssf"]["sbi"]["client"]["nsi"] = [{"uri": f"http://{IP['nrf']}:7777", "s_nssai": {"sst": 1}}]
        if nf == "amf":
            c["amf"]["ngap"]["server"] = [{"address": IP["amf"]}]
        if nf == "smf":
            c["smf"]["pfcp"] = {"server": [{"address": IP["smf"]}], "client": {"upf": [{"address": IP["upf"]}]}}
            c["smf"]["gtpc"] = {"server": [{"address": IP["smf"]}]}
            c["smf"]["gtpu"] = {"server": [{"address": IP["smf"]}]}
            c["smf"]["session"] = [{"subnet": "10.45.0.0/16", "gateway": "10.45.0.1"}]
            c["smf"]["dns"] = ["8.8.8.8"]
            c["smf"].pop("freeDiameter", None)
        if nf == "upf":
            c["upf"]["pfcp"] = {"server": [{"address": IP["upf"]}]}
            c["upf"]["gtpu"] = {"server": [{"address": IP["upf"]}]}
            c["upf"]["session"] = [{"subnet": "10.45.0.0/16", "gateway": "10.45.0.1", "dev": "ogstun"}]
            c["upf"]["metrics"]["server"] = [{"address": "0.0.0.0", "port": 9090}]
        if nf == "pcf":
            c["pcf"].pop("freeDiameter", None)
        (OUT / f"{nf}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    # UERANSIM
    g = yaml.safe_load((SRC / "UERANSIM/config/open5gs-gnb.yaml").read_text())
    g.update(linkIp=IP["gnb"], ngapIp=IP["gnb"], gtpIp=IP["gnb"], amfConfigs=[{"address": IP["amf"], "port": 38412}])
    (OUT / "gnb.yaml").write_text(yaml.safe_dump(g, sort_keys=False))
    u = yaml.safe_load((SRC / "UERANSIM/config/open5gs-ue.yaml").read_text())
    u["gnbSearchList"] = [IP["gnb"]]
    (OUT / "ue.yaml").write_text(yaml.safe_dump(u, sort_keys=False))
    # subscribers (dbctl schema), loaded by mongolite at start. K/OPc are UERANSIM's public sample values read from its
    # config; generated files (configs/) are git-ignored and excluded from the archive (credentials rule)
    subs = []
    for i in range(N_UE):
        imsi = f"9997000000000{i + 1:02d}"
        sess = {"name": "internet", "type": 3, "qos": {"index": 9, "arp": {"priority_level": 8, "pre_emption_capability": 1,
                "pre_emption_vulnerability": 2}}, "ambr": {"downlink": {"value": 1000000000, "unit": 0},
                "uplink": {"value": 1000000000, "unit": 0}}, "pcc_rule": []}
        subs.append({"db": "open5gs", "coll": "subscribers", "doc": {
            "schema_version": 1, "imsi": imsi, "msisdn": [], "imeisv": [], "mme_host": [], "mm_realm": [], "purge_flag": [],
            "slice": [{"sst": 1, "default_indicator": True, "session": [sess]}],
            "security": {"k": u["key"], "op": None, "opc": u["op"], "amf": "8000"},
            "ambr": {"downlink": {"value": 1000000000, "unit": 0}, "uplink": {"value": 1000000000, "unit": 0}},
            "access_restriction_data": 32, "network_access_mode": 0, "subscriber_status": 0,
            "operator_determined_barring": 0, "subscribed_rau_tau_timer": 12, "__v": 0}})
    (OUT / "subscribers.json").write_text(json.dumps(subs, indent=1))
    compose()


def compose():
    nf_svc = {}
    for nf in NFS:
        s = {"image": "nwdaf-5gc:latest", "command": ["sh", "-c", f"exec open5gs-{nf}d -c /cfg/{nf}.yaml"],
             "volumes": ["./configs:/cfg:ro"], "networks": {"core5g": {"ipv4_address": IP[nf]}}, "restart": RESTART,
             "depends_on": {"mongo": {"condition": "service_started"}} if nf in ("udr", "pcf") else
             ({"nrf": {"condition": "service_started"}} if nf != "nrf" else {})}
        if nf == "upf":
            s["command"] = ["sh", "-c", "ip tuntap add name ogstun mode tun && ip addr add 10.45.0.1/16 dev ogstun && "
                            "ip link set ogstun up && iptables -t nat -A POSTROUTING -s 10.45.0.0/16 ! -o ogstun -j MASQUERADE && "
                            "exec open5gs-upfd -c /cfg/upf.yaml"]
            s["cap_add"] = ["NET_ADMIN"]; s["devices"] = ["/dev/net/tun"]
            s["sysctls"] = {"net.ipv4.ip_forward": 1}
            s["networks"]["n6"] = {"ipv4_address": UPF_N6}
            s["cpus"] = "${UPF_CPUS:-1.0}"
        nf_svc[f"{nf}"] = s
    svc = {"mongo": {"image": "nwdaf-5gc:latest", "command": ["python3", "/m/mongolite.py", "--port", "27017", "--load", "/cfg/subscribers.json"],
                     "volumes": ["./configs:/cfg:ro", "./mongolite.py:/m/mongolite.py:ro"],
                     "networks": {"core5g": {"ipv4_address": IP["mongo"]}}, "restart": RESTART}}
    svc |= nf_svc
    tg = ["./trafficgen.py:/tg/trafficgen.py:ro", "./run:/run5gc"]     # workload generator + its logs (git-ignored)
    svc["dn"] = {"image": "nwdaf-5gc:latest", "networks": {"n6": {"ipv4_address": DN}}, "cap_add": ["NET_ADMIN"], "restart": RESTART,
                 "volumes": tg,
                 "command": ["sh", "-c", f"ip route add 10.45.0.0/16 via {UPF_N6} && "
                             "(python3 /tg/trafficgen.py sink --port 5001 --out /run5gc/sink.jsonl &) && exec iperf3 -s"]}
    svc["gnb"] = {"image": "nwdaf-5gc:latest", "command": ["nr-gnb", "-c", "/cfg/gnb.yaml"], "volumes": ["./configs:/cfg:ro"],
                  "networks": {"core5g": {"ipv4_address": IP["gnb"]}}, "cap_add": ["NET_RAW"], "restart": RESTART,
                  "depends_on": {"amf": {"condition": "service_started"}}}
    svc["ue"] = {"image": "nwdaf-5gc:latest", "command": ["nr-ue", "-c", "/cfg/ue.yaml"],
                 "networks": {"core5g": {"ipv4_address": IP["ue"]}}, "cap_add": ["NET_ADMIN"], "devices": ["/dev/net/tun"], "restart": RESTART,
                 "volumes": ["./configs:/cfg:ro"] + tg,
                 "depends_on": {"gnb": {"condition": "service_started"}}, "profiles": ["ran"]}
    doc = {"name": "nwdaf5gc", "services": svc,
           "networks": {"core5g": {"ipam": {"config": [{"subnet": "10.55.0.0/24"}]}},
                        "n6": {"ipam": {"config": [{"subnet": "10.56.0.0/24"}]}}}}
    (HERE / "compose.5gc.yaml").write_text("# generated by deployment/5gc/gen_configs.py\n" + yaml.safe_dump(doc, sort_keys=False))
    compose_aiaas()


def compose_aiaas():
    """Overlay: NWDAF-AIaaS management service as an NF on the core SBI network (registered in the NRF) and a DEE
    sidecar in the UPF network namespace (discovers the manager via the NRF; samples ogstun + UPF metrics)."""
    nrf = f"http://{IP['nrf']}:7777"
    certs = "../secrets:/certs:ro"
    svc = {
        "nwdaf-aiaas": {
            "image": "nwdaf-mgmt:latest", "networks": {"core5g": {"ipv4_address": IP["nwdaf"]}},
            "environment": {"NWDAF_POLICY": "proposed", "NWDAF_SYNC": "1", "NWDAF_JWT_SECRET_FILE": "/certs/jwt_secret",
                            "NWDAF_CLIENT_SECRET_FILE": "/certs/client_secret", "NWDAF_NRF_URI": nrf,
                            "NWDAF_SBI_IP": IP["nwdaf"], "NWDAF_SBI_PORT": "8443"},
            "volumes": ["nwdaf-state:/data", certs, "../../data:/app/data:ro"],
            "ports": ["127.0.0.1:${MGMT_PORT:-8443}:8443"], "cpus": "${MGMT_CPUS:-1.0}", "mem_limit": "${MGMT_MEM:-3g}",
            "depends_on": {"nrf": {"condition": "service_started"}}, "restart": RESTART},
        "dee-upf": {
            "image": "nwdaf-dee:latest", "network_mode": "service:upf",
            "environment": {"NWDAF_NRF_URI": nrf, "TLS_CA": "/certs/ca.crt", "TLS_CERT": "/certs/dee.crt",
                            "TLS_KEY": "/certs/dee.key", "CLIENT_SECRET_FILE": "/certs/client_secret",
                            "CONSUMER_ID": "upf-1", "SERVICE": "load_prediction"},
            "volumes": [certs, "../../data:/app/data:ro", "dee-upf-models:/models",
                        # evidence root of the current execution (NWDAF_RESULTS, absolute; see nwdaf/common.py)
                        "${NWDAF_RESULTS:-../../results/runs/manual}:/results"],
            "cpus": "${DEE_CPUS:-0.5}", "mem_limit": "${DEE_MEM:-768m}", "user": "0:0",
            "depends_on": {"nwdaf-aiaas": {"condition": "service_started"}, "upf": {"condition": "service_started"}},
            "profiles": ["dee"], "restart": RESTART},
    }
    doc = {"services": svc, "volumes": {"nwdaf-state": {}, "dee-upf-models": {}}}
    (HERE / "compose.aiaas.yaml").write_text("# generated by deployment/5gc/gen_configs.py (overlay on compose.5gc.yaml)\n"
                                             + yaml.safe_dump(doc, sort_keys=False))


if __name__ == "__main__":
    main()
