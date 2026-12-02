"""TrainCluster: training, fine-tuning, evaluation, INT8 quantization and ONNX export (MTCP-Train)."""
from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

import use_cases

OPSET = 17


def _export(model: torch.nn.Module, input_shape) -> bytes:
    model.eval()
    buf = io.BytesIO()
    dummy = torch.zeros(1, *input_shape)
    torch.onnx.export(model, dummy, buf, input_names=["x"], output_names=["y"], opset_version=OPSET,
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)
    return buf.getvalue()


class _Calib(CalibrationDataReader):
    def __init__(self, X, name="x"):
        self.it = iter([{name: X[i:i + 64]} for i in range(0, len(X), 64)])

    def get_next(self):
        return next(self.it, None)


def quantize_int8(onnx_fp32: bytes, calib_X: np.ndarray) -> bytes:
    """Static QOperator INT8 quantization (ONNX Runtime), as in NOMS 2026."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "fp32.onnx", Path(d) / "int8.onnx"
        src.write_bytes(onnx_fp32)
        name = onnx.load_from_string(onnx_fp32).graph.input[0].name
        quantize_static(str(src), str(dst), _Calib(calib_X.astype(np.float32), name), quant_format=QuantFormat.QOperator,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=False)
        return dst.read_bytes()


def onnx_scores(onnx_bytes: bytes, X: np.ndarray, postprocess, batch: int = 2048) -> np.ndarray:
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = [sess.run(None, {name: X[i:i + batch].astype(np.float32)})[0] for i in range(0, len(X), batch)]
    return postprocess(np.concatenate(out))


def train(intent: dict, data, seed: int = 0, family: str | None = None, init_state: dict | None = None) -> dict:
    """Train a candidate for the intent. Returns ONNX bytes for the requested precision plus training evidence.
    init_state enables fine-tuning from an existing model."""
    uc = use_cases.get(intent["service"])
    tr = intent.get("training", {})
    family = family or tr.get("family")
    Xtr, ytr, Xva, yva = data
    torch.manual_seed(seed); np.random.seed(seed)
    model = uc.build_model(family, seed)
    if hasattr(model, "fit_normalization"):
        model.fit_normalization(torch.from_numpy(Xtr))
    if init_state:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=tr.get("lr", 1e-3), weight_decay=1e-4)
    loss_fn = uc.loss_fn()
    Xt, yt = torch.from_numpy(np.asarray(Xtr, np.float32)), torch.from_numpy(np.asarray(ytr, np.float32))
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    epochs, bs = int(tr.get("epochs", 2)), int(tr.get("batch_size", 256))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(yt), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
    train_s, train_cpu_s = time.perf_counter() - t0, time.process_time() - cpu0
    fp32 = _export(model, uc.INPUT_SHAPE)
    onnx.checker.check_model(onnx.load_from_string(fp32))
    precision = intent["execution_profile"]["precision"]
    t1 = time.perf_counter()
    artifact = quantize_int8(fp32, np.asarray(Xtr[:512], np.float32)) if precision == "int8" else fp32
    quant_s = time.perf_counter() - t1
    val_scores = onnx_scores(artifact, Xva, uc.postprocess)
    threshold = uc.select_threshold(yva, val_scores) if uc.TASK == "binary_classification" else None
    val_metrics = uc.evaluate(yva, val_scores, threshold)
    ref_hist = np.histogram(np.clip(val_scores, *_hist_range(uc, val_scores)), bins=10,
                            range=_hist_range(uc, val_scores))[0].tolist()
    return {"onnx": artifact, "onnx_fp32": fp32, "precision": precision, "family": family, "threshold": threshold,
            "val_metrics": val_metrics, "reference_histogram": ref_hist,
            "histogram_range": list(_hist_range(uc, val_scores)), "state_dict": model.state_dict(),
            "train_s": train_s, "train_cpu_s": train_cpu_s, "quant_s": quant_s, "epochs": epochs, "seed": seed,
            "train_samples": int(len(ytr)), "val_samples": int(len(yva)),
            "fp32_size": len(fp32), "artifact_size": len(artifact)}


def _hist_range(uc, scores):
    if uc.TASK == "binary_classification":
        return (0.0, 1.0)
    return (0.0, 4.0)
