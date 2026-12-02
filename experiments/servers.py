"""Process-level testbed helpers: real uvicorn servers over TCP and a multi-consumer MEP load generator."""
from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from nwdaf.common import ROOT


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def start_manager(runtime_dir: Path, port: int, policy: str = "proposed") -> subprocess.Popen:
    env = os.environ | {"NWDAF_RUNTIME": str(runtime_dir), "NWDAF_POLICY": policy, "PYTHONPATH": str(ROOT),
                        "OMP_NUM_THREADS": "1"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "nwdaf.api:serve_app", "--factory", "--host", "127.0.0.1",
                          "--port", str(port), "--log-level", "warning", "--no-access-log"], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    wait_ready(f"http://127.0.0.1:{port}/health")
    return p


def start_inference_server(model_path: Path, port: int, delay_ms: float) -> subprocess.Popen:
    env = os.environ | {"PYTHONPATH": str(ROOT), "INFER_MODEL": str(model_path), "INFER_DELAY_MS": str(delay_ms),
                        "OMP_NUM_THREADS": "1"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "dee.infer_service:inference_app", "--factory", "--host",
                          "127.0.0.1", "--port", str(port), "--log-level", "warning", "--no-access-log"], cwd=ROOT,
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    wait_ready(f"http://127.0.0.1:{port}/health")
    return p


def wait_ready(url: str, timeout: float = 60.0):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    raise RuntimeError(f"server not ready: {url}")


def stop(p: subprocess.Popen):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


# ------------------------------------------------------------------------------ MEP-Report load generator
async def _consumer(client, url, token, cid, uri, hz, duration, lat, ok, err, batch):
    period = 1.0 / hz
    t_next = time.perf_counter()
    end = t_next + duration
    w = 0
    while time.perf_counter() < end:
        reports = [{"consumer_id": cid, "service": "load_prediction", "model_uri": uri, "window_id": w * batch + i,
                    "kind": "runtime", "role": "active",
                    "metrics": {"samples": 60, "p95_latency_ms": 0.05, "memory_mb": 1.0,
                                "histogram": [1, 2, 3, 4, 5, 5, 4, 3, 2, 1]}} for i in range(batch)]
        t = time.perf_counter()
        try:
            r = await client.post(url, json={"reports": reports}, headers={"Authorization": f"Bearer {token}"})
            (ok if r.status_code == 200 else err).append(1)
            lat.append((time.perf_counter() - t) * 1e3)
        except Exception:  # noqa: BLE001
            err.append(1)
        w += 1
        t_next += period
        await asyncio.sleep(max(0.0, t_next - time.perf_counter()))


async def _loadgen(base, tokens, uri, hz, duration, batch):
    lat, ok, err = [], [], []
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(base_url=base, timeout=30, limits=limits) as client:
        await asyncio.gather(*[_consumer(client, "/mep/reports", tok, cid, uri, hz, duration, lat, ok, err, batch)
                               for cid, tok in tokens.items()])
    return lat, len(ok), len(err)


def run_loadgen(base, tokens, uri, hz, duration, batch=1):
    return asyncio.run(_loadgen(base, tokens, uri, hz, duration, batch))


class CpuMeter:
    """CPU seconds and peak RSS of a process (and children) over an interval."""

    def __init__(self, pid):
        self.p = psutil.Process(pid)

    def __enter__(self):
        self.c0 = self._cpu(); self.t0 = time.perf_counter(); self.rss = self.p.memory_info().rss
        return self

    def _cpu(self):
        t = self.p.cpu_times()
        return t.user + t.system

    def __exit__(self, *a):
        self.cpu_s = self._cpu() - self.c0
        self.wall_s = time.perf_counter() - self.t0
        self.rss_mb = self.p.memory_info().rss / 2 ** 20
