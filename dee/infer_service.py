"""Inference as a network service: the remote/centralized baseline (B1) and the sidecar placement use this same
service; only its placement differs (separate container vs. shared network namespace with the consumer).
Optional added delay (INFER_DELAY_MS) is applied in the server because kernel traffic shaping (netem) is absent."""
from __future__ import annotations

import asyncio
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.responses import Response


def inference_app():
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(os.environ["INFER_MODEL"], so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    shape = [d if isinstance(d, int) else 1 for d in sess.get_inputs()[0].shape]
    delay = float(os.environ.get("INFER_DELAY_MS", "0")) / 1e3
    app = FastAPI()

    @app.post("/infer")
    async def infer(request: Request):
        x = np.frombuffer(await request.body(), dtype=np.float32).reshape(shape)
        y = sess.run(None, {name: x})[0]
        if delay:
            await asyncio.sleep(delay)
        return Response(y.astype(np.float32).tobytes(), media_type="application/octet-stream")

    @app.get("/health")
    def health():
        return {"ok": True}
    return app
