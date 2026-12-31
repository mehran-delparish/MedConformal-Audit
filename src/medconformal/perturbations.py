"""Clinically motivated shortcut & acquisition-shift stress-testing perturbations.

Each perturbation operates on a 2D uint8 grayscale radiograph (H, W) in [0, 255]
and returns a 2D uint8 image of the same shape. All stochastic perturbations are
seeded deterministically from `(base_seed, sample_index)` for full reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import convolve


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    type: str
    severity: float = 1.0


def apply_identity(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    return img.copy()


def apply_hospital_marker(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Inject realistic radiographic laterality/portable markers ('L', 'R', 'PORTABLE', 'AP')
    and a high-contrast corner fiduciary box mimicking site-specific shortcuts."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    pil_img = Image.fromarray(img, mode="L")
    draw = ImageDraw.Draw(pil_img)

    marker_text = str(rng.choice(["PORTABLE", "AP SUPINE", "ICU-R", "L"]))
    intensity = int(np.clip(220 + 35 * severity, 180, 255))
    bg_val = int(np.clip(18, 0, 40))

    # Corner stamp in top-left or top-right (classic radiographic annotation location)
    margin = max(6, int(0.03 * w))
    box_w = int(w * (0.28 + 0.08 * min(severity, 1.5)))
    box_h = max(20, int(h * 0.10))
    if rng.random() < 0.5:
        x0, y0 = margin, margin
    else:
        x0, y0 = w - box_w - margin, margin

    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=bg_val, outline=intensity, width=2)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((x0 + 5, y0 + max(2, (box_h - 10) // 2)), marker_text, fill=intensity, font=font)

    # Small circular radiopaque fiduciary marker in opposite bottom corner
    r = max(5, int(0.03 * min(h, w) * max(severity, 0.5)))
    cx = w - margin - r if x0 == margin else margin + r
    cy = h - margin - r
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=intensity)

    return np.asarray(pil_img, dtype=np.uint8)


def apply_collimation_border(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Simulate X-ray beam collimation / scanner field-of-view black borders."""
    h, w = img.shape
    out = img.copy()
    frac = float(np.clip(severity, 0.02, 0.35))
    bh = max(1, int(round(h * frac * 0.7)))
    bw = max(1, int(round(w * frac)))
    out[:bh, :] = 0
    out[h - bh :, :] = 0
    out[:, :bw] = 0
    out[:, w - bw :] = 0
    return out


def apply_exposure_shift(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Simulate under-/over-exposure and window-level contrast shift across X-ray scanners."""
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0
    # Deterministic per-sample direction (under-exposed vs over-exposed gamma)
    direction = 1.0 if (seed % 2 == 0) else -1.0
    gamma = float(np.exp(direction * severity * 1.15))
    contrast = float(1.0 - 0.30 * severity + rng.uniform(-0.05, 0.05))
    shifted = np.power(np.clip(x, 1e-4, 1.0), gamma)
    shifted = (shifted - 0.5) * contrast + 0.5 + direction * 0.06 * severity
    return np.clip(shifted * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_quantum_noise(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Simulate low-dose radiographic quantum mottle (signal-dependent Poisson + readout Gaussian)."""
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0
    # Poisson shot noise (lower photon count = higher severity)
    photons = max(8.0, 45.0 / max(severity, 0.02) * 0.12)
    poisson_noisy = rng.poisson(np.clip(x, 0.0, 1.0) * photons) / photons
    # Electronic readout noise
    gaussian_noisy = poisson_noisy + rng.normal(0.0, severity * 0.45, size=x.shape)
    return np.clip(gaussian_noisy * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_motion_blur(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Simulate patient breathing / portable-unit motion blur via directional linear kernel + defocus."""
    ksize = max(3, int(round(severity * 4.0)) | 1)  # odd kernel size
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    if seed % 2 == 0:
        kernel[ksize // 2, :] = 1.0 / ksize
    else:
        np.fill_diagonal(kernel, 1.0 / ksize)
    blurred = convolve(img.astype(np.float32), kernel, mode="reflect")
    pil_img = Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8), mode="L")
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=max(0.5, severity * 0.4)))
    return np.asarray(pil_img, dtype=np.uint8)


def apply_combined_shift(img: np.ndarray, severity: float, seed: int) -> np.ndarray:
    """Compound external-hospital shift: exposure + quantum noise + collimation + hospital marker."""
    out = apply_exposure_shift(img, severity=0.35 * severity, seed=seed + 11)
    out = apply_quantum_noise(out, severity=0.09 * severity, seed=seed + 23)
    out = apply_collimation_border(out, severity=0.10 * severity, seed=seed + 37)
    out = apply_hospital_marker(out, severity=1.0 * severity, seed=seed + 53)
    return out


PERTURBATION_REGISTRY: dict[str, Callable[[np.ndarray, float, int], np.ndarray]] = {
    "identity": apply_identity,
    "hospital_marker": apply_hospital_marker,
    "collimation_border": apply_collimation_border,
    "exposure_shift": apply_exposure_shift,
    "quantum_noise": apply_quantum_noise,
    "motion_blur": apply_motion_blur,
    "combined_shift": apply_combined_shift,
}


def build_perturbation_fn(
    spec: PerturbationSpec,
    base_seed: int = 42,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a deterministic `(img, sample_idx) -> perturbed_img` callable."""
    if spec.type not in PERTURBATION_REGISTRY:
        raise ValueError(
            f"Unknown perturbation type '{spec.type}'. "
            f"Available: {sorted(PERTURBATION_REGISTRY.keys())}"
        )
    fn = PERTURBATION_REGISTRY[spec.type]

    def _apply(img: np.ndarray, idx: int) -> np.ndarray:
        return fn(img, spec.severity, base_seed * 100003 + idx)

    return _apply
