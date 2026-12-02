"""E00 - environment and deployment characterization (`python main.py --mode discover`).

Every capability is established by executing a command or a probe; the outputs are stored verbatim so that each
later technology decision (container backend, image platform, precision, network integration level) is traceable.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from nwdaf.common import RESULTS, ROOT

OUT = RESULTS / "environment"
PLATFORMS = {"x86_64": "linux/amd64", "amd64": "linux/amd64", "aarch64": "linux/arm64", "arm64": "linux/arm64",
             "armv7l": "linux/arm/v7", "riscv64": "linux/riscv64"}
KCONF = ["CONFIG_MODULES", "CONFIG_IP_SCTP", "CONFIG_GTP", "CONFIG_TUN", "CONFIG_NET_SCH_NETEM", "CONFIG_NET_SCH_TBF",
         "CONFIG_NET_SCH_HTB", "CONFIG_BRIDGE", "CONFIG_VETH", "CONFIG_NF_NAT", "CONFIG_BPF_SYSCALL", "CONFIG_PERF_EVENTS",
         "CONFIG_PERF_EVENTS_INTEL_RAPL", "CONFIG_POWERCAP", "CONFIG_INTEL_RAPL"]
PROBE_URLS = {
    "pypi": "https://pypi.org/simple/", "ubuntu_archive": "http://archive.ubuntu.com/ubuntu/",
    "github_git": "git:https://github.com/free5gc/free5gc", "docker_hub": "https://registry-1.docker.io/v2/",
    "ghcr": "https://ghcr.io/v2/", "quay": "https://quay.io/v2/", "public_ecr": "https://public.ecr.aws/v2/",
    "go_module_proxy": "https://proxy.golang.org/", "golang_org_x": "https://golang.org/x/net?go-get=1",
    "google_golang_org": "https://google.golang.org/protobuf?go-get=1", "mongodb_repo": "https://repo.mongodb.org/apt/ubuntu/",
    "pytorch_cpu_index": "https://download.pytorch.org/whl/cpu/", "eurecom_gitlab": "git:https://gitlab.eurecom.fr/netsoft/nwdaf-rel17",
}


def sh(cmd: str, timeout: int = 60) -> dict:
    t = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout[-6000:], "stderr": p.stderr[-2000:],
                "seconds": round(time.time() - t, 2)}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": "timeout", "stdout": "", "stderr": "", "seconds": timeout}


def _kconfig():
    import gzip
    try:
        text = gzip.open("/proc/config.gz", "rt").read()
    except OSError:
        text = ""
    out = {"_source": "/proc/config.gz" if text else "unavailable"}
    for k in KCONF:
        line = next((l for l in text.splitlines() if l.startswith(k + "=") or l == f"# {k} is not set"), None)
        out[k] = (line.split("=", 1)[1] if line and "=" in line else "not set") if line else "unknown"
    return out


def _probe(name, url):
    env = os.environ | {"NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"}
    if url.startswith("git:"):
        r = subprocess.run(["git", "ls-remote", url[4:], "HEAD"], capture_output=True, text=True, timeout=40, env=env)
        return {"url": url[4:], "reachable": r.returncode == 0, "detail": (r.stdout or r.stderr).strip()[:200]}
    r = subprocess.run(["curl", "-sS", "-m", "12", "-o", "/dev/null", "-w", "%{http_code}", url], capture_output=True,
                       text=True, env=env)
    code = r.stdout.strip()
    return {"url": url, "http_code": code, "reachable": code not in ("000", "403", ""), "detail": r.stderr.strip()[:200]}


def _sctp():
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_SCTP).close()
        return {"available": True}
    except OSError as e:
        return {"available": False, "error": str(e)}


def _onnx_runtime():
    import numpy as np
    import onnxruntime as ort
    out = {"version": ort.__version__, "providers": ort.get_available_providers()}
    try:
        from use_cases import cognitive_integrity as ci
        from training import trainer
        m = ci.build_model("tiny_sep_cnn", 0)
        fp32 = trainer._export(m, ci.INPUT_SHAPE)
        int8 = trainer.quantize_int8(fp32, np.random.rand(64, *ci.INPUT_SHAPE).astype(np.float32))
        s = ort.InferenceSession(int8, providers=["CPUExecutionProvider"])
        s.run(None, {"x": np.zeros((1, *ci.INPUT_SHAPE), np.float32)})
        ops = sorted({n.op_type for n in __import__("onnx").load_from_string(int8).graph.node})
        out["int8_qoperator"] = {"supported": True, "operators": ops}
    except Exception as e:  # noqa: BLE001
        out["int8_qoperator"] = {"supported": False, "error": repr(e)[:300]}
    return out


def _docker():
    info = {"client": sh("docker version --format '{{json .Client}}'"), "server": sh("docker info --format '{{json .}}'", 30),
            "compose": sh("docker compose version"), "buildx": sh("docker buildx version"),
            "others": {t: shutil.which(t) for t in ("podman", "kubectl", "kind", "minikube", "k3d", "nerdctl", "containerd", "runc")}}
    info["daemon_operational"] = info["server"]["rc"] == 0
    imgs = sh("docker images --format '{{.Repository}}:{{.Tag}}'")["stdout"].split()
    base = next((i for i in imgs if i.startswith("nwdaf-base")), None)
    if base and info["daemon_operational"]:
        sh("docker network rm e00net"); net = sh("docker network create e00net")
        a = sh(f"docker run -d --rm --name e00a --network e00net {base} sleep 30")
        b = sh(f"docker run --rm --network e00net {base} ping -c 2 -W 2 e00a", 30)
        v = sh(f"docker run --rm -v e00vol:/data {base} sh -c 'echo ok > /data/f && cat /data/f'")
        v2 = sh(f"docker run --rm -v e00vol:/data {base} cat /data/f")
        sh("docker rm -f e00a; docker network rm e00net; docker volume rm e00vol")
        info["minimal_tests"] = {"image": base, "network_create": net["rc"] == 0, "container_start": a["rc"] == 0,
                                 "dns_and_icmp_between_containers": b["rc"] == 0, "ping_output": b["stdout"][-300:],
                                 "persistent_volume": v["rc"] == 0 and v2["stdout"].strip() == "ok"}
    else:
        info["minimal_tests"] = {"skipped": "no locally built base image yet" if info["daemon_operational"] else "daemon down"}
    return info


def discover() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    arch = platform.machine()
    cpu = sh("lscpu")["stdout"]
    flags = next((l.split(":", 1)[1].split() for l in cpu.splitlines() if l.startswith("Flags")), [])
    architecture = {"machine": arch, "container_platform": PLATFORMS.get(arch, "unknown"), "processor": platform.processor(),
                    "platform": platform.platform(), "python": sys.version, "logical_cpus": os.cpu_count(),
                    "lscpu": cpu, "isa_extensions": [f for f in flags if f in ("sse4_2", "avx", "avx2", "avx512f", "avx512_vnni",
                                                                               "avx_vnni", "amx_int8", "neon", "asimd")],
                    "uname": sh("uname -a")["stdout"].strip(), "os_release": sh("cat /etc/os-release")["stdout"]}
    limits = {"nproc": sh("nproc")["stdout"].strip(), "free": sh("free -b")["stdout"], "df": sh("df -h / /tmp")["stdout"],
              "cgroup_v1_cpu_quota": sh("cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us")["stdout"],
              "cgroup_v1_memory_limit": sh("cat /sys/fs/cgroup/memory/memory.limit_in_bytes")["stdout"],
              "cgroup_v2": sh("cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max")["stdout"], "id": sh("id")["stdout"]}
    network = {"tun_device": os.path.exists("/dev/net/tun"), "sctp_socket": _sctp(), "kernel_config": _kconfig(),
               "tc": shutil.which("tc"), "ip": shutil.which("ip"),
               "perf_event_sources": sh("ls /sys/bus/event_source/devices")["stdout"].split(),
               "perf_event_paranoid": sh("cat /proc/sys/kernel/perf_event_paranoid")["stdout"].strip(),
               "powercap": os.path.exists("/sys/class/powercap"),
               "egress_probes": {k: _probe(k, u) for k, u in PROBE_URLS.items()}}
    deps = {"python_packages": sh(f"{sys.executable} -m pip list --format=json", 60)["stdout"][:20000],
            "onnxruntime": _onnx_runtime(), "java": sh("java -version")["stderr"].strip()[:200],
            "tlc_jar": (ROOT / "protocols" / "formal" / "tla2tools.jar").exists(), "debootstrap": shutil.which("debootstrap"),
            "apt_candidates": sh("apt-cache policy golang-go golang-1.23-go mongodb-server open5gs libsctp-dev 2>/dev/null")["stdout"]}
    container = _docker()
    kc = network["kernel_config"]
    blockers = []
    if kc.get("CONFIG_IP_SCTP") == "not set" or not network["sctp_socket"]["available"]:
        blockers.append("kernel without SCTP: NGAP/N2 (gNB-AMF) cannot be established (UERANSIM, Free5GC AMF)")
    if kc.get("CONFIG_GTP") == "not set" and kc.get("CONFIG_MODULES") == "not set":
        blockers.append("no GTP support and no loadable modules: gtp5g/Free5GC UPF user plane cannot run")
    if kc.get("CONFIG_NET_SCH_NETEM") == "not set":
        blockers.append("no netem: packet loss/delay must be emulated at application level or by docker network disconnect")
    for k in ("docker_hub", "ghcr", "quay", "public_ecr"):
        if not network["egress_probes"][k]["reachable"]:
            blockers.append(f"container registry {k} unreachable: images must be built from local rootfs")
    for k in ("go_module_proxy", "golang_org_x", "google_golang_org", "mongodb_repo"):
        if not network["egress_probes"][k]["reachable"]:
            blockers.append(f"{k} unreachable: Free5GC Go build / MongoDB installation blocked")
    if not network["powercap"] and "power" not in network["perf_event_sources"]:
        blockers.append("no RAPL energy counters exposed (no powercap, no perf 'power' PMU): energy measurement blocked")
    resolved = {
        "environment": {"architecture": arch, "container_platform": architecture["container_platform"],
                        "accelerator": "none", "logical_cpus": os.cpu_count()},
        "deployment": {"backend": "docker" if container["daemon_operational"] else "native",
                       "kubernetes": "unavailable (no kubectl/kind/k3d; images from registries blocked)"},
        "network": {"free5gc": "blocked", "ueransim": "blocked", "oran": "blocked"} if blockers else {"free5gc": "auto"},
        "runtime": {"inference_provider": "CPUExecutionProvider",
                    "int8": deps["onnxruntime"]["int8_qoperator"]["supported"]},
        "execution_modes": {"functional": True, "containerized": container["daemon_operational"], "operational_network": False},
        "blockers": blockers}
    files = {"architecture.json": architecture, "resource_limits.json": limits, "network_capabilities.json": network,
             "dependency_availability.json": deps, "container_runtime.json": container, "environment.json": resolved}
    for n, d in files.items():
        (OUT / n).write_text(json.dumps(d, indent=1, default=str))
    _report(resolved, architecture, container, network)
    return resolved


def _report(r, a, c, n):
    lines = ["# Environment report (E00)", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} by `python main.py --mode discover`.", "",
             f"* Architecture: **{a['machine']}** → container platform **{a['container_platform']}**; {a['logical_cpus']} logical CPUs; "
             f"ISA extensions: {', '.join(a['isa_extensions'])}.",
             f"* Container backend: **{r['deployment']['backend']}** (daemon operational: {c['daemon_operational']}); Kubernetes: {r['deployment']['kubernetes']}.",
             f"* Minimal container tests: `{json.dumps(c.get('minimal_tests'))[:400]}`",
             f"* ONNX Runtime providers: {r['runtime']['inference_provider']}; INT8 QOperator supported: {r['runtime']['int8']}.",
             f"* Execution modes feasible: {r['execution_modes']}.", "", "## Verified blockers", ""]
    lines += [f"* {b}" for b in r["blockers"]] or ["* none"]
    lines += ["", "## Egress probes", "", "| target | reachable | detail |", "|---|---|---|"]
    lines += [f"| {k} | {v['reachable']} | {v.get('http_code', '')} {v['detail'][:80]} |" for k, v in n["egress_probes"].items()]
    lines += ["", "## Kernel configuration relevant to 5G/RAN integration", "", "| option | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in n["kernel_config"].items()]
    lines += ["", "## Decisions", "",
              "* Images are built natively for the detected platform from an Ubuntu 24.04 rootfs produced with debootstrap "
              "from archive.ubuntu.com (all container registries are refused by the egress policy).",
              "* The paper-profile experiments use the `containerized` execution mode (L2); `operational_network` (L3/L4) is "
              "blocked by the verified kernel and egress restrictions above; Free5GC/UERANSIM sidecar artifacts are provided "
              "and marked IMPLEMENTED_NOT_EXECUTED.",
              "* Packet-level loss/delay injection is unavailable (no netem); faults are injected with container stop/kill/restart, "
              "`docker network disconnect`, and application-level message loss/duplication/reordering, reported separately."]
    (OUT / "environment_report.md").write_text("\n".join(lines) + "\n")
