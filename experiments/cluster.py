"""Containerized testbed control (L2): Compose stacks, endpoints, credentials and Docker evidence.

The experiment runner is part of the experimental infrastructure (host process). It reaches the deployed
management service at its container-network address over HTTP/2 + TLS with a runner client certificate, and the
DEE agents over their testbed control port. All MTCP/MEP traffic flows DEE -> management over the container network.
"""
from __future__ import annotations

import json
import os
import ssl
import subprocess
import time
from pathlib import Path

import httpx
import jwt
import yaml

from nwdaf.common import ROOT

DEP = ROOT / "deployment"
SECRETS = DEP / "secrets"
GEN = DEP / "generated"


def sh(args, check=True, timeout=600) -> subprocess.CompletedProcess:
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, args))} failed: {p.stderr[-800:]}")
    return p


def ensure_secrets():
    if not (SECRETS / "jwt_secret").exists():
        sh(["bash", str(DEP / "gen_secrets.sh")])


class Stack:
    """One Compose project: management service + DEE agents (+ optional placement services)."""

    def __init__(self, project: str = "nwdaf", extra_dees: dict | None = None, env: dict | None = None):
        ensure_secrets()
        self.project = project
        self.env = os.environ | {k: str(v) for k, v in (env or {}).items()}
        self.files = [DEP / "compose.yaml"]
        if extra_dees:
            GEN.mkdir(exist_ok=True)
            f = GEN / f"{project}.override.yaml"
            f.write_text(yaml.safe_dump({"services": {
                name: {"extends": {"file": str(DEP / "compose.yaml"), "service": "dee-upf-1"},
                       "environment": {"CONSUMER_ID": cid, "SERVICE": svc}}
                for name, (cid, svc) in extra_dees.items()}}))
            self.files.append(f)

    def compose(self, *args, check=True, timeout=900):
        cmd = ["docker", "compose", "-p", self.project]
        for f in self.files:
            cmd += ["-f", str(f)]
        p = subprocess.run(cmd + list(args), capture_output=True, text=True, timeout=timeout, env=self.env)
        if check and p.returncode != 0:
            raise RuntimeError(f"compose {' '.join(args)} failed: {p.stderr[-1500:]}")
        return p

    def up(self, *services, profiles=()):
        args = []
        for pr in profiles:
            args += ["--profile", pr]
        self.compose(*args, "up", "-d", "--wait", *services, timeout=1200)
        return self

    def down(self):
        self.compose("--profile", "placement", "down", "-v", "--remove-orphans", check=False)

    def cid(self, service: str) -> str:
        return sh(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={self.project}",
                   "--filter", f"label=com.docker.compose.service={service}"]).stdout.split()[0]

    def ip(self, service: str) -> str:
        j = json.loads(sh(["docker", "inspect", self.cid(service)]).stdout)[0]
        nets = j["NetworkSettings"]["Networks"]
        ctl = f"{self.project}_ctl"                 # testbed control network (DEEs); else the service network
        return (nets.get(ctl) or next(iter(nets.values())))["IPAddress"]

    # ------------------------------------------------------------------ management endpoint (runner identity)
    @property
    def base(self) -> str:
        """Published loopback port of the management service; verified against the SAN 'localhost'."""
        port = self.compose("port", "nwdaf-aiaas", "8443").stdout.strip().rsplit(":", 1)[1]
        return f"https://localhost:{port}"

    def mgmt(self) -> httpx.Client:
        ctx = ssl.create_default_context(cafile=str(SECRETS / "ca.crt"))
        ctx.load_cert_chain(str(SECRETS / "runner.crt"), str(SECRETS / "runner.key"))
        return httpx.Client(base_url=self.base, http2=True, verify=ctx, timeout=900,
                            trust_env=False)

    @staticmethod
    def admin_token(sub="runner", scopes=("nnwdaf-aiaas-admin",), ttl=7200) -> str:
        cfg = yaml.safe_load((ROOT / "config" / "framework.yaml").read_text())["framework"]["auth"]
        now = int(time.time())
        return jwt.encode({"sub": sub, "scope": " ".join(scopes), "iss": cfg["issuer"], "iat": now, "exp": now + ttl,
                           "jti": f"runner-{now}"}, (SECRETS / "jwt_secret").read_text().strip(), algorithm="HS256")

    @staticmethod
    def admin_client_for(base: str):
        """Admin calls against a management endpoint not started by this module (V3: the 5GC deployment)."""
        def call(method: str, path: str, **kw):
            ctx = ssl.create_default_context(cafile=str(SECRETS / "ca.crt"))
            ctx.load_cert_chain(str(SECRETS / "runner.crt"), str(SECRETS / "runner.key"))
            with httpx.Client(base_url=base, http2=True, verify=ctx, timeout=900, trust_env=False) as c:
                r = c.request(method, path, headers={"Authorization": f"Bearer {Stack.admin_token()}"}, **kw)
                r.raise_for_status()
                return r.json()
        return call

    def admin(self, method: str, path: str, **kw):
        with self.mgmt() as c:
            r = c.request(method, path, headers={"Authorization": f"Bearer {self.admin_token()}"}, **kw)
            r.raise_for_status()
            return r.json()

    def agent(self, service: str) -> httpx.Client:
        def check(r: httpx.Response):
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"agent {service} {r.request.method} {r.request.url.path} -> {r.status_code}: {r.text[-800:]}")
        return httpx.Client(base_url=f"http://{self.ip(service)}:9000", timeout=3600, trust_env=False,
                            event_hooks={"response": [check]})

    # ------------------------------------------------------------------ evidence
    def evidence(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        for name, args in {"compose_config.yaml": ["config"], "compose_ps.json": ["ps", "--format", "json", "-a"]}.items():
            (out / name).write_text(self.compose(*args, check=False).stdout)
        ids = sh(["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={self.project}"]).stdout.split()
        if ids:
            insp = json.loads(sh(["docker", "inspect", *ids]).stdout)
            for c in insp:                      # redact secrets from environment
                c["Config"]["Env"] = [e if "SECRET" not in e.split("=")[0] else e.split("=")[0] + "=<redacted>" for e in c["Config"]["Env"]]
            (out / "docker_inspect.json").write_text(json.dumps(insp, indent=1))
            (out / "docker_stats.txt").write_text(sh(["docker", "stats", "--no-stream", *ids], check=False).stdout)
            logs = {}
            for c in insp:
                logs[c["Name"]] = sh(["docker", "logs", "--tail", "300", c["Id"]], check=False).stderr[-20000:]
            (out / "docker_logs.json").write_text(json.dumps(logs, indent=1))
        nets = sh(["docker", "network", "ls", "-q", "--filter", f"label=com.docker.compose.project={self.project}"]).stdout.split()
        if nets:
            (out / "docker_network_inspect.json").write_text(sh(["docker", "network", "inspect", *nets]).stdout)
        (out / "docker_image_inspect.json").write_text(
            sh(["docker", "image", "inspect", "nwdaf-mgmt:latest", "nwdaf-dee:latest", "nwdaf-base:noble"], check=False).stdout)


def cgroup_cpu_seconds(container_id: str) -> float:
    """Cumulative CPU time of a container from its cgroup (v1 cpuacct or v2 cpu.stat)."""
    full = sh(["docker", "inspect", "-f", "{{.Id}}", container_id]).stdout.strip()
    for base in ("/sys/fs/cgroup/cpuacct", "/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup"):
        for p in Path(base).rglob(f"*{full}*"):
            f = p / "cpuacct.usage"
            if f.exists():
                return int(f.read_text()) / 1e9
            f = p / "cpu.stat"
            if f.exists():
                return int(next(l for l in f.read_text().splitlines() if l.startswith("usage_usec")).split()[1]) / 1e6
    raise FileNotFoundError(f"cgroup of {container_id} not found")
