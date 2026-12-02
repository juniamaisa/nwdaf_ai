"""E12 energy instrumentation probe: opens every RAPL 'power' PMU event with perf_event_open and checks whether the
counter advances under a CPU-bound workload. A counter that opens but never advances is not usable evidence."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import struct
import time
from pathlib import Path

from nwdaf.common import RESULTS, ROOT

PMU = Path("/sys/bus/event_source/devices/power")
NR_PERF_EVENT_OPEN = {"x86_64": 298, "aarch64": 241, "riscv64": 241}


def probe(busy_s: float = 2.0) -> dict:
    out = {"pmu_present": PMU.exists(), "events": {}, "arch": platform.machine(),
           "perf_event_paranoid": Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
           "powercap_present": Path("/sys/class/powercap").exists()}
    if not PMU.exists():
        return out | {"usable": False, "reason": "no RAPL power PMU"}
    libc = ctypes.CDLL(None, use_errno=True)
    ptype = int((PMU / "type").read_text())
    for ev in sorted(p for p in (PMU / "events").iterdir() if "." not in p.name):
        cfg = int(ev.read_text().split("=")[1], 16)
        scale = float((PMU / "events" / f"{ev.name}.scale").read_text())
        attr = bytearray(128); struct.pack_into("IIQ", attr, 0, ptype, 128, cfg)
        fd = libc.syscall(NR_PERF_EVENT_OPEN[platform.machine()], (ctypes.c_char * 128).from_buffer(attr), -1, 0, -1, 0)
        if fd < 0:
            out["events"][ev.name] = {"open": False, "errno": os.strerror(ctypes.get_errno())}; continue
        r0, t0, x = struct.unpack("Q", os.read(fd, 8))[0], time.time(), 0
        while time.time() - t0 < busy_s:
            x += 1
        r1 = struct.unpack("Q", os.read(fd, 8))[0]; os.close(fd)
        out["events"][ev.name] = {"open": True, "raw_delta": r1 - r0, "joules": (r1 - r0) * scale,
                                  "busy_s": busy_s, "advances": r1 > r0}
    out["usable"] = any(e.get("advances") for e in out["events"].values())
    out["reason"] = "counter advances under load" if out["usable"] else \
        "RAPL PMU exposed but counters do not advance under CPU load (not virtualised by the hypervisor)"
    return out


if __name__ == "__main__":
    r = probe()
    d = RESULTS / "environment"; d.mkdir(parents=True, exist_ok=True)
    (d / "energy_probe.json").write_text(json.dumps(r | {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print(json.dumps(r, indent=1))
