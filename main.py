"""NWDAF-AIaaS command-line interface.

  python main.py --mode discover               E00: environment, architecture and container capabilities
  python main.py --mode check                  configuration, data and dependencies
  python main.py --mode build                  build native images (deployment/build.sh)
  python main.py --mode deploy [--backend docker]
  python main.py --mode status | stop
  python main.py --mode test                   automated tests (junit in results/tests/)
  python main.py --mode formal                 TLC on the TLA+ specifications
  python main.py --mode analyze                tables/figures/manuscript text from stored L2 evidence
  python main.py --experiment E06 --profile paper --execution-mode containerized
  python main.py --experiment all --profile smoke --execution-mode functional [--resume]

Exit status is nonzero when a requested validation or mandatory experiment fails.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import subprocess
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from nwdaf.common import RESULTS, ROOT, load_config, load_yaml  # noqa: E402

EXPERIMENTS = {
    "functional": {     # L1: in-process ASGI transport and loopback TCP (development and v1 comparability)
        "E01": ("experiments.conformance", "Protocol conformance"),
        "E02": ("experiments.lifecycle:heterogeneous", "Heterogeneous lifecycle (+E10 emulated)"),
        "E03": ("experiments.performance:local_vs_remote", "Local vs remote inference (loopback)"),
        "E04": ("experiments.performance:overhead", "Management overhead (loopback)"),
        "E06": ("experiments.adaptation:policies", "Adaptation policies"),
        "PILOT": ("experiments.adaptation:pilot", "Controller calibration on pilot seeds"),
        "E07": ("experiments.resilience", "Fault tolerance (process level)"),
        "E08": ("experiments.lifecycle:governance", "Governed deployment"),
        "E09": ("experiments.performance:scalability", "Scalability (loopback)"),
        "EQ": ("experiments.lifecycle:quantization", "FP32 vs INT8"),
        "ABL": ("experiments.adaptation:ablations", "Ablations"),
        "E18": ("experiments.v3:e18_batching", "V3: feedback batching, freshness bound and urgent flush"),
        "E23": ("experiments.v3:e23_canary", "V3: canary_v2 with power-derived n_max on held-out seeds"),
    },
    "containerized": {  # L2: Docker containers, HTTP/2 + TLS + mTLS over the container network
        "E01": ("experiments.containerized:conformance", "Conformance against the deployed endpoint"),
        "E02": ("experiments.containerized:lifecycle", "Heterogeneous lifecycle in containers (+E10 emulated domains)"),
        "E03": ("experiments.containerized:placement", "In-process vs sidecar vs remote inference, FP32/INT8"),
        "E04": ("experiments.containerized:overhead", "Management cost decomposition and batching"),
        "E06": ("experiments.containerized:adaptation", "Adaptation policies on final-evaluation seeds (E05 derived)"),
        "E07": ("experiments.containerized:faults", "Distributed fault tolerance"),
        "E08": ("experiments.containerized:governance", "Governed deployment incl. revised canary"),
        "E08B": ("experiments.containerized:governance_margin", "Supplementary: candidates near the non-inferiority margin"),
        "E09": ("experiments.containerized:scalability", "Scalability with DEE containers and multiplexed consumers"),
        "E09B": ("experiments.containerized:saturation", "Saturation attribution (management vs load-host CPU quota)"),
        "ABL": ("experiments.containerized:ablations", "Ablations on final-evaluation seeds"),
    },
    "operational_network": {   # L3 (V3): native Open5GS + UERANSIM testbed, deployment/5gc (must be running)
        "E13": ("experiments.operational:e13_core", "5G core deployment validation (NFs, NRF, NGAP/SCTP, PFCP, PDU session)"),
        "E14": ("experiments.operational:e14_telemetry", "UPF telemetry acquisition under a controlled UE workload"),
        "E15": ("experiments.operational:e15_lifecycle", "AI lifecycle on measured UPF telemetry (replay + live in-network)"),
        "E16": ("experiments.operational:e16_dee_impact", "DEE impact on the UPF user plane"),
        "E21": ("experiments.operational:e21_nrf", "NWDAF-AIaaS NRF registration, heartbeat and discovery"),
        "E17": ("experiments.v3:e17_resources", "Resource-constrained variant selection (DEE CPU quota in the UPF namespace)"),
        "E19": ("experiments.v3:e19_revocation", "Revocation consistency vs availability under partitions (L1 grid + live)"),
        "E20": ("experiments.v3:e20_mlops", "NWDAF-MLOps functional equivalent vs NWDAF-AIaaS (derived)"),
        "E15L": ("experiments.audit_v3:e15_live", "Audit: live lifecycle per policy on measured traces, violation phases"),
        "E16B": ("experiments.audit_v3:e16_isolation", "Audit: training interference unrestricted / quota / cpuset-isolated"),
        "E18D": ("experiments.audit_v3:e18_direct", "Audit: feedback batching measured on the deployed management NF"),
        "E24": ("experiments.operational:e24_analyticsinfo", "Nnwdaf_AnalyticsInfo (TS 29.520 NF_LOAD subset) on the 5G testbed"),
        "E19X": ("experiments.audit_v3:e19_extended", "Audit: revocation grid over revocation times (L1) vs analytical bound"),
    },
}
ALIASES = {"conformance": ["E01"], "performance": ["E03", "E04", "E09"], "adaptation": ["E06", "ABL"],
           "resilience": ["E07"], "scalability": ["E09"], "governance": ["E08"]}


def check():
    cfg = load_config()
    prof = load_yaml("experiments.yaml")["profiles"]
    missing = [nf for nf in ("amf", "ausf", "nrf", "nssf", "pcf", "smf", "udm", "udr", "upf")
               if not (ROOT / "data" / f"cim_{nf}.npz").exists()]
    import fastapi, onnxruntime  # noqa: F401  (dependency presence check)
    print(f"config ok (policy {cfg['controller']['policy_version']}, rollout {cfg['controller']['rollout']}); "
          f"profiles: {list(prof)}; UC1 data missing: {missing or 'none'}")
    return not missing


def run_experiment(eid: str, profile: str, mode: str, resume: bool) -> bool:
    from experiments.common import Run, code_hash, latest
    mod, title = EXPERIMENTS[mode][eid]
    if resume and (r := latest(eid, mode, profile)):
        m = json.loads((r / "manifest.json").read_text())
        if m.get("code_hash") == code_hash():
            print(f"[{mode}/{eid}] skipped: completed run {r.name} with identical code hash"); return True
    m, _, fn = mod.partition(":")
    func = getattr(importlib.import_module(m), fn or "run")
    P = load_yaml("experiments.yaml")["profiles"][profile]
    if os.environ.get("NWDAF_WORKERS"):          # V3: fewer workers while a live trace capture shares the CPU
        P["workers"] = int(os.environ["NWDAF_WORKERS"])
    run = Run(eid, {"profile": profile, "execution_mode": mode, "params": P}, profile, mode)
    t = time.time()
    print(f"[{mode}/{eid}] {title} | profile={profile} | results={run.dir.relative_to(ROOT)}", flush=True)
    try:
        df, summ = func(run, P)
        status = summ.pop("_status", "IMPLEMENTED_AND_EXECUTED")
        notes = summ.pop("_notes", "")
        run.finish(status, summ if isinstance(summ, dict) else None, notes=notes)
        print(f"[{mode}/{eid}] {status} in {time.time() - t:.0f}s: {str(summ)[:600]}", flush=True)
        return status.startswith("IMPLEMENTED_AND")
    except Exception as e:  # noqa: BLE001
        import traceback
        run.finish("FAILED", notes=traceback.format_exc()[-3000:])
        print(f"[{mode}/{eid}] FAILED: {e!r}", flush=True)
        traceback.print_exc()
        return False


def compose(*args) -> int:
    from experiments.cluster import ensure_secrets
    ensure_secrets()
    return subprocess.call(["docker", "compose", "-p", "nwdaf", "-f", str(ROOT / "deployment" / "compose.yaml"), *args])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["discover", "check", "build", "deploy", "status", "stop", "test", "formal", "analyze"])
    ap.add_argument("--experiment")
    ap.add_argument("--profile", default="smoke", choices=["smoke", "dev", "paper"])
    ap.add_argument("--execution-mode", default="containerized", choices=["functional", "containerized", "operational_network"])
    ap.add_argument("--backend", default="docker", choices=["docker", "kubernetes"])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.mode == "discover":
        from experiments.environment import discover
        r = discover(); print(json.dumps(r, indent=1)); sys.exit(0)
    if a.mode == "check":
        sys.exit(0 if check() else 1)
    if a.mode == "build":
        sys.exit(subprocess.call(["bash", str(ROOT / "deployment" / "build.sh")]))
    if a.mode in ("deploy", "status", "stop"):
        if a.backend == "kubernetes":
            print("Kubernetes backend: no cluster or kubectl available in the verified environment "
                  "(results/environment/container_runtime.json); use --backend docker."); sys.exit(2)
        sys.exit(compose("up", "-d", "--wait") if a.mode == "deploy" else
                 compose("ps") if a.mode == "status" else compose("--profile", "placement", "down"))
    if a.mode == "test":
        (RESULTS / "tests").mkdir(parents=True, exist_ok=True)
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests"),
                                  f"--junitxml={RESULTS / 'tests' / 'junit.xml'}"], cwd=ROOT))
    if a.mode == "formal":
        sys.exit(subprocess.call(["bash", str(ROOT / "protocols" / "formal" / "run_tlc.sh")], cwd=ROOT))
    if a.mode == "analyze":
        from analysis import operational
        operational.main(); sys.exit(0)
    if a.experiment:
        reg = EXPERIMENTS[a.execution_mode]
        ids = list(reg) if a.experiment == "all" else ALIASES.get(a.experiment, [a.experiment.upper()])
        unknown = [i for i in ids if i not in reg]
        if unknown:
            print(f"unknown experiment(s) for {a.execution_mode}: {unknown}"); sys.exit(2)
        ok = [run_experiment(e, a.profile, a.execution_mode, a.resume) for e in ids if not (a.experiment == "all" and e == "PILOT")]
        sys.exit(0 if all(ok) else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
