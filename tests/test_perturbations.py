"""Unit tests for clinical shortcut & acquisition-shift perturbations."""

import numpy as np

from medconformal.perturbations import (
    PERTURBATION_REGISTRY,
    PerturbationSpec,
    build_perturbation_fn,
)


def test_all_perturbations_preserve_shape_dtype_and_determinism():
    rng = np.random.default_rng(7)
    img = rng.integers(30, 220, size=(224, 224), dtype=np.uint8)

    for ptype in PERTURBATION_REGISTRY:
        spec = PerturbationSpec(name=ptype, type=ptype, severity=0.5 if ptype != "collimation_border" else 0.15)
        fn = build_perturbation_fn(spec, base_seed=42)
        out1 = fn(img, 5)
        out2 = fn(img, 5)

        assert out1.shape == img.shape
        assert out1.dtype == np.uint8
        assert np.array_equal(out1, out2), f"{ptype} must be deterministic for same sample index"

        if ptype == "identity":
            assert np.array_equal(out1, img)
        else:
            assert not np.array_equal(out1, img), f"{ptype} should modify the radiograph"
