"""Grad-CAM attribution and shortcut-sensitivity audit for TorchXRayVision DenseNet-121."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from medconformal.data import uint8_to_xrv_tensor
from medconformal.model import PretrainedXRayModel


class DenseNetGradCAM:
    """Pure-PyTorch Grad-CAM on the final convolutional block (`features.norm5`) of DenseNet-121."""

    def __init__(self, model: PretrainedXRayModel) -> None:
        self.model = model
        self.target_layer = model.backbone.features.norm5
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def compute_cam(self, img_uint8: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute normalized (H, W) Grad-CAM heatmap in [0, 1] and raw target logit."""
        self.model.backbone.eval()
        self._activations = None
        self._gradients = None

        def fwd_hook(_module, _inp, out):
            self._activations = out
            out.register_hook(self._save_grad)

        handle = self.target_layer.register_forward_hook(fwd_hook)
        try:
            x = uint8_to_xrv_tensor(img_uint8).unsqueeze(0).to(self.model.device)
            x.requires_grad_(True)
            with torch.enable_grad():
                logit = self.model.forward(x)[0]
                self.model.backbone.zero_grad(set_to_none=True)
                logit.backward()

            assert self._activations is not None and self._gradients is not None
            acts = self._activations.detach()  # (1, C, h, w)
            grads = self._gradients.detach()  # (1, C, h, w)
            weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=img_uint8.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam_np = cam.cpu().numpy()
            max_val = float(cam_np.max())
            if max_val > 1e-8:
                cam_np = cam_np / max_val
            return cam_np.astype(np.float32), float(logit.detach().cpu().item())
        finally:
            handle.remove()

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad


def cam_cosine_similarity(cam_a: np.ndarray, cam_b: np.ndarray) -> float:
    a = cam_a.reshape(-1).astype(np.float64)
    b = cam_b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def cam_top_k_iou(cam_a: np.ndarray, cam_b: np.ndarray, top_frac: float = 0.20) -> float:
    """Intersection-over-Union between top-k% most salient pixels of two Grad-CAM maps."""
    ta = np.quantile(cam_a, 1.0 - top_frac)
    tb = np.quantile(cam_b, 1.0 - top_frac)
    ma = cam_a >= ta
    mb = cam_b >= tb
    union = float(np.sum(ma | mb))
    if union < 1e-12:
        return 0.0
    return float(np.sum(ma & mb) / union)


def border_energy_ratio(cam: np.ndarray, border_frac: float = 0.15) -> float:
    """Fraction of total Grad-CAM saliency mass located in the outer border/corner region.

    Elevated border energy under hospital markers or collimation indicates reliance on
    non-clinical peripheral shortcuts rather than lung parenchyma.
    """
    h, w = cam.shape
    bh = max(1, int(round(h * border_frac)))
    bw = max(1, int(round(w * border_frac)))
    mask = np.ones((h, w), dtype=bool)
    mask[bh : h - bh, bw : w - bw] = False
    total = float(np.sum(cam))
    if total < 1e-12:
        return 0.0
    return float(np.sum(cam[mask]) / total)


@dataclass
class GradCAMAuditSample:
    sample_idx: int
    label: int
    clean_img: np.ndarray
    clean_cam: np.ndarray
    perturbed_imgs: Dict[str, np.ndarray]
    perturbed_cams: Dict[str, np.ndarray]


def run_gradcam_shortcut_audit(
    model: PretrainedXRayModel,
    images: np.ndarray,
    labels: np.ndarray,
    perturbation_fns: Dict[str, callable],
    num_samples: int = 12,
) -> tuple[Dict[str, Dict[str, float]], List[GradCAMAuditSample]]:
    """Run Grad-CAM attribution shift audit across perturbations on balanced test samples."""
    gradcam = DenseNetGradCAM(model)

    # Select balanced indices (half Normal, half Pneumonia)
    idx_0 = np.where(labels == 0)[0]
    idx_1 = np.where(labels == 1)[0]
    n0 = min(num_samples // 2, len(idx_0))
    n1 = min(num_samples - n0, len(idx_1))
    selected = np.concatenate([idx_0[:n0], idx_1[:n1]])

    per_pert_metrics: Dict[str, Dict[str, List[float]]] = {
        name: {"cosine_sim": [], "top20_iou": [], "border_energy": [], "border_energy_delta": []}
        for name in perturbation_fns
    }
    samples: List[GradCAMAuditSample] = []

    for idx in selected:
        clean_img = images[idx]
        clean_cam, _ = gradcam.compute_cam(clean_img)
        clean_border = border_energy_ratio(clean_cam)

        p_imgs: Dict[str, np.ndarray] = {}
        p_cams: Dict[str, np.ndarray] = {}
        for pname, pfn in perturbation_fns.items():
            p_img = pfn(clean_img, int(idx))
            p_cam = clean_cam if pname == "clean" else gradcam.compute_cam(p_img)[0]
            p_imgs[pname] = p_img
            p_cams[pname] = p_cam

            b_energy = border_energy_ratio(p_cam)
            per_pert_metrics[pname]["cosine_sim"].append(cam_cosine_similarity(clean_cam, p_cam))
            per_pert_metrics[pname]["top20_iou"].append(cam_top_k_iou(clean_cam, p_cam, 0.20))
            per_pert_metrics[pname]["border_energy"].append(b_energy)
            per_pert_metrics[pname]["border_energy_delta"].append(b_energy - clean_border)

        samples.append(
            GradCAMAuditSample(
                sample_idx=int(idx),
                label=int(labels[idx]),
                clean_img=clean_img,
                clean_cam=clean_cam,
                perturbed_imgs=p_imgs,
                perturbed_cams=p_cams,
            )
        )

    summary: Dict[str, Dict[str, float]] = {}
    for pname, m in per_pert_metrics.items():
        summary[pname] = {
            "mean_cam_cosine_sim": float(np.mean(m["cosine_sim"])),
            "mean_cam_top20_iou": float(np.mean(m["top20_iou"])),
            "mean_border_energy": float(np.mean(m["border_energy"])),
            "mean_border_energy_delta": float(np.mean(m["border_energy_delta"])),
        }
    return summary, samples
