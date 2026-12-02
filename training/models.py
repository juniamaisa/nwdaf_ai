"""PyTorch model families (TrainCluster only; DEEs execute exported ONNX artifacts and never import torch)."""
from __future__ import annotations

import torch
from torch import nn

LAGS = 120   # must equal use_cases.load_prediction.LAGS (asserted in its build_model)


class SepCNN(nn.Module):
    """Depthwise-separable 1D CNN over 40 bit-planes x 32 instructions (TinySeparableCNN40-style)."""

    def __init__(self, width: int = 32, depth: int = 2):
        super().__init__()
        layers, c = [], 40
        for _ in range(depth):
            layers += [nn.Conv1d(c, c, 3, padding=1, groups=c), nn.Conv1d(c, width, 1), nn.ReLU()]
            c = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(torch.amax(self.features(x), dim=2)).squeeze(1)


CIM_FAMILIES = {"tiny_sep_cnn": dict(width=32, depth=2), "heavy_cnn": dict(width=768, depth=6)}


def build_cim(family: str, seed: int):
    torch.manual_seed(seed)
    return SepCNN(**CIM_FAMILIES[family])


def cim_loss():
    return nn.BCEWithLogitsLoss()



class MLP(nn.Module):
    """MLP with input/output normalization embedded (statistics fixed at training time, exported to ONNX)."""

    def __init__(self, hidden: int = 64, depth: int = 2):
        super().__init__()
        layers, c = [], LAGS
        for _ in range(depth):
            layers += [nn.Linear(c, hidden), nn.ReLU()]
            c = hidden
        self.net = nn.Sequential(*layers, nn.Linear(c, 1))
        self.register_buffer("mu", torch.zeros(1)); self.register_buffer("sd", torch.ones(1))

    def fit_normalization(self, X):
        self.mu.fill_(float(X.mean())); self.sd.fill_(float(X.std() + 1e-6))

    def forward(self, x):
        return (self.net((x - self.mu) / self.sd) * self.sd + self.mu).squeeze(1)


LOAD_FAMILIES = {"mlp": dict(hidden=64, depth=2),
                 "mlp_wide": dict(hidden=1024, depth=4)}   # V3 E17: heavier variant (resource-constrained selection)


def build_load(family: str, seed: int):
    torch.manual_seed(seed)
    return MLP(**LOAD_FAMILIES[family])


def load_loss():
    return nn.SmoothL1Loss(beta=0.05)
