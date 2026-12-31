"""Pretrained TorchXRayVision DenseNet-121 wrapper and training-free post-hoc calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from torch.utils.data import DataLoader


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


@dataclass
class PlattScaler:
    """Training-free 2-parameter post-hoc affine temperature scaler on raw logits.

    Maps raw binary logit z -> p = sigmoid(z / temperature + bias).
    Zero neural network weights are modified.
    """

    temperature: float = 1.0
    bias: float = 0.0

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return (N, 2) class probabilities [P(Normal), P(Pneumonia)]."""
        z = np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-4) + self.bias
        z = np.clip(z, -40.0, 40.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        p0 = 1.0 - p1
        return np.stack([p0, p1], axis=1)

    @classmethod
    def fit(cls, logits: np.ndarray, labels: np.ndarray) -> "PlattScaler":
        """Fit (temperature, bias) by minimizing binary cross-entropy (NLL) on calibration logits."""
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)

        def nll(params: np.ndarray) -> float:
            log_t, b = params
            t = np.exp(log_t)
            scaled = np.clip(z / t + b, -40.0, 40.0)
            # Numerically stable binary cross-entropy
            loss = np.mean(np.logaddexp(0.0, scaled) - y * scaled)
            # Weak L2 regularization on log_t and b for stability
            return float(loss + 1e-4 * (log_t**2 + b**2))

        res = minimize(nll, x0=np.array([0.0, 0.0]), method="BFGS")
        log_t, b = res.x
        return cls(temperature=float(np.exp(log_t)), bias=float(b))


class PretrainedXRayModel(nn.Module):
    """Frozen pretrained TorchXRayVision DenseNet-121 extracting target pathology raw logits."""

    def __init__(
        self,
        weights_name: str = "densenet121-res224-all",
        target_pathology: str = "Pneumonia",
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        import torchxrayvision as xrv

        self.weights_name = weights_name
        self.target_pathology = target_pathology
        self.device = device or resolve_device("auto")

        self.backbone = xrv.models.DenseNet(weights=weights_name)
        # Clear op_threshs so forward path is cleanly controlled by us
        self.backbone.op_threshs = None
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        pathologies = list(self.backbone.pathologies)
        if target_pathology not in pathologies:
            raise ValueError(
                f"Pathology '{target_pathology}' not found in model pathologies: {pathologies}"
            )
        self.target_idx = pathologies.index(target_pathology)
        self.backbone.to(self.device)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw logits for all pathologies using the frozen DenseNet backbone."""
        features = self.backbone.features(x)
        out = F.relu(features, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        logits = self.backbone.classifier(out)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw scalar logit for the target pathology: shape (B,)."""
        logits = self.forward_logits(x)
        return logits[:, self.target_idx]

    @torch.no_grad()
    def extract_logits(self, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        """Run inference over a DataLoader and return (target_logits, labels)."""
        self.backbone.eval()
        all_logits: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for batch_x, batch_y, _ in loader:
            batch_x = batch_x.to(self.device, non_blocking=True)
            logits = self.forward(batch_x)
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(batch_y.numpy())
        return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)
