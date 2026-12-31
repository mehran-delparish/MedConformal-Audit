"""Dataset loading and TorchXRayVision-compatible preprocessing for PneumoniaMNIST."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = {0: "Normal", 1: "Pneumonia"}


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across numpy and torch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def uint8_to_xrv_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """Convert a 2D uint8 grayscale image [0, 255] to TorchXRayVision range [-1024, 1024].

    TorchXRayVision's `xrv.datasets.normalize(img, maxval=255)` maps [0, 255] -> [-1024, 1024].
    """
    arr = img_uint8.astype(np.float32)
    xrv_arr = (2.0 * (arr / 255.0) - 1.0) * 1024.0
    return torch.from_numpy(xrv_arr).unsqueeze(0)  # (1, H, W)


@dataclass
class LoadedSplit:
    images: np.ndarray  # (N, H, W) uint8
    labels: np.ndarray  # (N,) int64 in {0, 1}
    split_name: str


def load_pneumoniamnist_split(
    split: str,
    root_dir: str | Path,
    image_size: int = 224,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> LoadedSplit:
    """Automatically download and load a PneumoniaMNIST split at `image_size`."""
    from medmnist import PneumoniaMNIST

    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    ds = PneumoniaMNIST(
        split=split,
        root=str(root),
        download=True,
        size=image_size,
    )

    imgs = np.asarray(ds.imgs)  # (N, H, W) uint8
    if imgs.ndim == 4:
        imgs = imgs[..., 0]
    labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)

    if max_samples is not None and max_samples < len(labels):
        rng = np.random.default_rng(seed)
        # Stratified subsampling so class balance is preserved
        idx_0 = np.where(labels == 0)[0]
        idx_1 = np.where(labels == 1)[0]
        n0 = max(1, int(round(max_samples * len(idx_0) / len(labels))))
        n1 = max(1, max_samples - n0)
        sel_0 = rng.choice(idx_0, size=min(n0, len(idx_0)), replace=False)
        sel_1 = rng.choice(idx_1, size=min(n1, len(idx_1)), replace=False)
        sel = np.sort(np.concatenate([sel_0, sel_1]))
        imgs = imgs[sel]
        labels = labels[sel]

    return LoadedSplit(images=imgs, labels=labels, split_name=split)


class PerturbedXRayDataset(Dataset):
    """Dataset applying an optional deterministic clinical perturbation on-the-fly."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        perturbation_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.perturbation_fn = perturbation_fn

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        img = self.images[idx]
        if self.perturbation_fn is not None:
            img = self.perturbation_fn(img, idx)
        tensor = uint8_to_xrv_tensor(img)
        return tensor, int(self.labels[idx]), idx


def make_dataloader(
    split: LoadedSplit,
    batch_size: int = 32,
    num_workers: int = 0,
    perturbation_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> DataLoader:
    ds = PerturbedXRayDataset(split.images, split.labels, perturbation_fn=perturbation_fn)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
