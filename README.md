# MedConformal-Audit

**Training-Free Conformal Prediction & Clinical Shortcut Stress-Testing for Pretrained Medical Vision Models**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Research Question

> *When a frozen, pretrained chest radiography model (`TorchXRayVision` DenseNet-121) is deployed under realistic hospital acquisition shifts and visual shortcuts—such as portable markers, beam collimation borders, exposure/contrast shifts, low-dose quantum noise, and motion blur—does training-free **Conformal Prediction** reliably detect uncertainty and defer ambiguous cases to a physician, or do its finite-sample coverage guarantees break down?*

`MedConformal-Audit` unifies **distribution-free uncertainty quantification** (Split & Mondrian Conformal Prediction) with **clinical shortcut & robustness auditing** (structured radiographic perturbations + Grad-CAM peripheral-attention quantification) in a **100% training-free, one-command reproducible** pipeline.

---

## Key Empirical Findings (`densenet121-res224-all` on `PneumoniaMNIST`, $N_{\text{cal}}=524$, $N_{\text{test}}=624$, $\alpha=0.10$)

All results below were generated in a single reproducible run on CUDA (`seed=42`) with **zero gradient updates** to the pretrained DenseNet-121 backbone (only 2-parameter post-hoc Platt scaling $T=2.284, b=3.732$ fitted on calibration logits, reducing test ECE from `0.602` $\to$ `0.074`):

| Perturbation | Method | AUROC | Acc | Coverage (90% Target) | Cov (Normal) | Cov (Pneumonia) | Abstention % | Selective Acc | Grad-CAM Cos. Sim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean (ID)** | Split LAC | 0.716 | 0.667 | **0.888** | 0.705 | 0.997 | 48.6% | **0.782** | 0.917 |
| **Clean (ID)** | Mondrian LAC | 0.716 | 0.667 | **0.893** | **0.940** | 0.864 | 58.3% | 0.742 | 0.917 |
| **Hospital Marker** | Split LAC | 0.708 | 0.635 | **0.697** (-20.3%) | **0.192** | 1.000 | 12.0% | 0.656 | **0.410** |
| **Hospital Marker** | Mondrian LAC | 0.708 | 0.635 | **0.894** (-0.6%) | **0.739** | 0.987 | 52.7% | **0.776** | **0.410** |
| **Collimation Border** | Split LAC | 0.847 | 0.625 | **0.659** (-24.1%) | **0.090** | 1.000 | 3.5% | 0.646 | **0.405** |
| **Collimation Border** | Mondrian LAC | 0.847 | 0.625 | 0.790 (-11.0%) | 0.440 | 1.000 | 19.2% | 0.740 | **0.405** |
| **Exposure Shift** | Split LAC | 0.827 | 0.684 | 0.864 | 0.650 | 0.992 | 35.7% | 0.788 | 0.547 |
| **Exposure Shift** | Mondrian LAC | 0.827 | 0.684 | **0.934** | **0.940** | **0.931** | 50.0% | **0.869** | 0.547 |
| **Motion Blur** | Split LAC | 0.818 | 0.731 | **0.950** | **0.953** | **0.949** | 54.0% | **0.892** | 0.606 |
| **Motion Blur** | Mondrian LAC | 0.818 | 0.731 | 0.801 | 0.987 | 0.690 | 38.9% | 0.675 | 0.606 |
| **Quantum Noise** | Split LAC | 0.149 | 0.375 | **0.375** (-52.5%) | 1.000 | **0.000** | **0.0%** | 0.375 | **0.000** |
| **Quantum Noise** | Mondrian LAC | 0.149 | 0.375 | **0.375** (-52.5%) | 1.000 | **0.000** | **0.0%** | 0.375 | **0.000** |
| **Combined Shift** | Split LAC | 0.282 | 0.377 | **0.412** (-48.8%) | 1.000 | **0.059** | 13.0% | 0.324 | **0.118** |
| **Combined Shift** | Mondrian LAC | 0.282 | 0.377 | **0.378** (-52.2%) | 1.000 | **0.005** | 0.8% | 0.373 | **0.118** |

### Four Scientific Takeaways

1. **Class-Conditional Failure Hidden by Marginal Conformal Prediction**: Even on *Clean (ID)* radiographs, standard Split LAC achieves `88.8%` marginal coverage by heavily over-covering the majority class (`Pneumonia`: `99.7%`) while under-covering `Normal` (`70.5%`). **Mondrian LAC** restores balanced subgroup coverage (`94.0%` Normal / `86.4%` Pneumonia).
2. **Hospital Markers Induce Overconfident Shortcut Failures**: Adding synthetic radiopaque corner markers (`PORTABLE`, `ICU-R`) drops Grad-CAM cosine similarity to `0.410` (visibly hijacking DenseNet-121's attention onto the corner text box) and collapses Split LAC coverage to `69.7%` (`19.2%` on Normal). Mondrian LAC absorbs this shift much more gracefully (`89.4%` coverage, `77.6%` selective accuracy via `52.7%` physician deferral).
3. **Silent Catastrophic Collapse Under High-Frequency Quantum Noise**: Under low-dose quantum mottle (`quantum_noise`) and `combined_shift`, DenseNet-121 suffers silent overconfident collapse—predicting `Normal` with high confidence on nearly every Pneumonia case (`Cov1 = 0.0%`, `Abstention = 0.0%`). Because exchangeability is severely violated, **standard conformal prediction fails silently without deferring to a physician**, proving that OOD / input-quality gating is essential before conformal deployment.
4. **High Clinical Utility When Shift Is Moderate**: On `Clean`, `Exposure Shift`, and `Motion Blur`, conformal abstention boosts automated decision accuracy by **+11.5% to +18.5%** over the raw model (`0.667 -> 0.782`, `0.684 -> 0.869`, `0.731 -> 0.892`).

---

## Visual Audit Results

### 1. Clinical Shortcut & Acquisition-Shift Stress Suite
![Perturbation Gallery](results/fig1_perturbation_gallery.png)

### 2. Conformal Coverage Validity Across Significance Levels ($\alpha \in \{0.05, 0.10, 0.15, 0.20\}$)
![Coverage vs Alpha](results/fig2_coverage_vs_alpha.png)

### 3. Stress-Test Summary: Coverage, Physician-Referral Rate & Selective Accuracy ($\alpha = 0.10$)
![Stress Audit Summary](results/fig3_stress_audit_summary.png)

### 4. Grad-CAM Shortcut & Attribution-Shift Audit
![Grad-CAM Shortcut Audit](results/fig4_gradcam_shortcut_audit.png)

---

## Repository Structure

```text
MedConformal-Audit/
├── configs/
│   └── default.yaml              # Experiment configuration (model, alphas, perturbations, seed)
├── scripts/
│   └── run_audit.py              # One-command CLI entrypoint
├── src/medconformal/
│   ├── data.py                   # PneumoniaMNIST loader & TorchXRayVision [-1024, 1024] normalization
│   ├── perturbations.py          # Deterministic clinical shortcut & acquisition-shift stress suite
│   ├── model.py                  # Frozen DenseNet-121 wrapper & post-hoc Platt temperature scaling
│   ├── conformal.py              # Split LAC, Mondrian LAC, ECE, bootstrap CIs & abstention metrics
│   ├── gradcam.py                # Pure-PyTorch Grad-CAM & border-energy shortcut quantification
│   ├── plotting.py               # Publication-quality matplotlib/seaborn figure generators
│   └── pipeline.py               # End-to-end audit orchestrator (JSON, CSV, 4 PNG figures)
├── tests/
│   ├── test_conformal.py         # Unit tests for finite-sample coverage, Mondrian, monotonicity, ECE
│   └── test_perturbations.py     # Unit tests for shape, dtype, and determinism of all perturbations
├── results/
│   ├── audit_results.json        # Full structured audit output & bootstrap CIs
│   ├── summary_table.csv         # Flat CSV ready for LaTeX tables
│   └── fig1..4_*.png             # Publication-quality figures
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart (One-Command Reproducibility)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

### 2. Run Unit Tests

```bash
pytest -v
```

### 3. Run the Full Audit

```bash
python scripts/run_audit.py --config configs/default.yaml
```

---

## References

1. Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in Machine Learning.
2. Cohen, J. P., et al. (2022). *TorchXRayVision: A library of chest X-ray datasets and models*. MIDL.
3. Yang, J., et al. (2023). *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data.
4. DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). *AI for radiographic COVID-19 detection selects shortcuts over signal*. Nature Machine Intelligence.
