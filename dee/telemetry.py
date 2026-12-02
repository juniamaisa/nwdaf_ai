"""NF telemetry adapter for UC3 (operational network load).

Samples Linux interface counters (/sys/class/net/<if>/statistics) at a fixed period and produces a normalised load
series (bytes/s divided by a configured capacity, clipped to [0, 1.5]). In the V3 Open5GS testbed (deployment/5gc/)
the DEE runs as a sidecar in the UPF's network namespace and samples 'ogstun', the TUN device through which the
userspace UPF forwards all user-plane traffic (decapsulated N3 uplink / N6-bound downlink), and scrapes the UPF's
Prometheus endpoint (N4 session gauges). In the L2 testbed the same adapter can only sample the
DEE container's own interface: that validates the adapter mechanics, NOT network-function telemetry.

CLI: python -m dee.telemetry --iface ogstun --period 1 --samples 600 --capacity-bps 1e7 --out /data/upf_load.npy
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

COUNTERS = ("rx_bytes", "tx_bytes", "rx_packets", "tx_packets")


def read(iface: str) -> dict:
    base = Path("/sys/class/net") / iface / "statistics"
    return {k: int((base / k).read_text()) for k in COUNTERS}


def collect(iface: str, period_s: float, samples: int, capacity_bps: float, out: str | None = None,
            clip: float = 1.5) -> np.ndarray:
    rows, prev, t_prev = [], read(iface), time.monotonic()
    t_next = t_prev + period_s
    while len(rows) < samples:
        time.sleep(max(0.0, t_next - time.monotonic())); t_next += period_s
        cur, t = read(iface), time.monotonic()
        dt = t - t_prev
        rate = {k: (cur[k] - prev[k]) / dt for k in COUNTERS}
        rows.append({"t_wall": time.time(), "dt_s": dt, **{f"{k}_per_s": v for k, v in rate.items()}})
        prev, t_prev = cur, t
    bps = np.array([(r["rx_bytes_per_s"] + r["tx_bytes_per_s"]) * 8 for r in rows])
    load = np.clip(bps / capacity_bps, 0.0, clip)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.save(out, load)
        Path(out).with_suffix(".jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        Path(out).with_suffix(".meta.json").write_text(json.dumps(
            {"iface": iface, "period_s": period_s, "samples": samples, "capacity_bps": capacity_bps,
             "source": "/sys/class/net/<iface>/statistics", "normalisation": f"8*(rx+tx bytes/s)/capacity, clip [0,{clip}]"}))
    return load


def scrape_metrics(url: str = "http://127.0.0.1:9090/metrics") -> dict:
    """Numeric samples from an NF Prometheus endpoint (Open5GS UPF/SMF/AMF expose one); comments skipped."""
    import urllib.request
    out = {}
    with urllib.request.urlopen(url, timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line and not line.startswith("#"):
                k, _, v = line.rpartition(" ")
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", required=True); ap.add_argument("--period", type=float, default=1.0)
    ap.add_argument("--samples", type=int, required=True); ap.add_argument("--capacity-bps", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a.iface, a.period, a.samples, a.capacity_bps, a.out)
