"""Publication-quality visualization suite for MedConformal-Audit."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from medconformal.data import CLASS_NAMES
from medconformal.gradcam import GradCAMAuditSample


sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

PRETTY_LABELS = {
    "clean": "Clean (ID)",
    "hospital_marker": "Hospital Marker",
    "collimation_border": "Collimation Border",
    "exposure_shift": "Exposure Shift",
    "quantum_noise": "Quantum Noise",
    "motion_blur": "Motion Blur",
    "combined_shift": "Combined Shift",
}

METHOD_LABELS = {
    "split_lac": "Split LAC (Marginal)",
    "mondrian_lac": "Mondrian LAC (Class-Cond.)",
}


def plot_perturbation_gallery(
    sample_img: np.ndarray,
    perturbation_fns: Dict[str, callable],
    sample_idx: int,
    label: int,
    out_path: Path,
    dpi: int = 200,
) -> None:
    """Save a horizontal gallery of all clinical shortcut & acquisition shifts."""
    names = list(perturbation_fns.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3.1))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        p_img = perturbation_fns[name](sample_img, sample_idx)
        ax.imshow(p_img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(PRETTY_LABELS.get(name, name), fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Clinical Shortcut & Acquisition-Shift Stress Suite (Sample #{sample_idx}, GT: {CLASS_NAMES.get(label, label)})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_vs_alpha(
    conformal_results: Dict[str, Dict[str, List[Dict[str, float]]]],
    out_path: Path,
    dpi: int = 200,
) -> None:
    """Plot empirical coverage vs nominal target (1 - alpha) for Split LAC and Mondrian LAC."""
    methods = list(conformal_results.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 4.8), sharey=True)
    if len(methods) == 1:
        axes = [axes]

    palette = sns.color_palette("tab10", n_colors=len(conformal_results[methods[0]]))

    for ax, method in zip(axes, methods):
        pert_map = conformal_results[method]
        # Reference diagonal y = x (exact nominal coverage)
        first_rows = next(iter(pert_map.values()))
        targets = [r["target_coverage"] for r in first_rows]
        lo, hi = min(targets) - 0.02, max(targets) + 0.02
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="black", linewidth=1.4, label="Nominal (1 - α)")

        for color, (pname, rows) in zip(palette, pert_map.items()):
            xs = [r["target_coverage"] for r in rows]
            ys = [r["coverage"] for r in rows]
            lw = 2.6 if pname == "clean" else 1.8
            ls = "-" if pname == "clean" else "-."
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=lw,
                linestyle=ls,
                color=color,
                label=PRETTY_LABELS.get(pname, pname),
            )

        ax.set_title(METHOD_LABELS.get(method, method), fontsize=12, fontweight="bold")
        ax.set_xlabel("Nominal Target Coverage (1 - α)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(0.25, 1.02)
        ax.grid(True, alpha=0.35)

    axes[0].set_ylabel("Empirical Test Coverage")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "Conformal Coverage Validity Under Clinical Shortcuts & Acquisition Shifts",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_stress_audit_summary(
    conformal_results: Dict[str, Dict[str, List[Dict[str, float]]]],
    point_results: Dict[str, Dict[str, float]],
    primary_alpha: float,
    out_path: Path,
    dpi: int = 200,
) -> None:
    """3-panel clinical audit summary at primary_alpha: Coverage, Abstention, Selective Accuracy."""
    methods = list(conformal_results.keys())
    pnames = list(conformal_results[methods[0]].keys())
    pretty = [PRETTY_LABELS.get(p, p) for p in pnames]
    x = np.arange(len(pnames))
    width = 0.36

    def _get_row(method: str, pname: str) -> Dict[str, float]:
        for r in conformal_results[method][pname]:
            if abs(r["alpha"] - primary_alpha) < 1e-6:
                return r
        raise ValueError(f"alpha={primary_alpha} not found")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    colors = ["#2b5c8f", "#d95f02"]

    # Panel A: Marginal coverage with 95% bootstrap CI
    ax = axes[0]
    for i, method in enumerate(methods):
        rows = [_get_row(method, p) for p in pnames]
        covs = np.array([r["coverage"] for r in rows])
        yerr_lo = np.maximum(0.0, covs - np.array([r["coverage_ci_low"] for r in rows]))
        yerr_hi = np.maximum(0.0, np.array([r["coverage_ci_high"] for r in rows]) - covs)
        offset = (i - 0.5) * width if len(methods) == 2 else 0.0
        ax.bar(
            x + offset,
            covs,
            width=width,
            yerr=[yerr_lo, yerr_hi],
            capsize=3,
            color=colors[i % len(colors)],
            label=METHOD_LABELS.get(method, method),
            alpha=0.9,
        )
    ax.axhline(1.0 - primary_alpha, color="crimson", linestyle="--", linewidth=1.6, label=f"Target ({1-primary_alpha:.0%})")
    ax.set_title(f"(A) Empirical Coverage (α = {primary_alpha:.2f})", fontweight="bold")
    ax.set_ylabel("Coverage")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(pretty, rotation=30, ha="right")
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Clinical Abstention / Physician-Referral Rate
    ax = axes[1]
    for i, method in enumerate(methods):
        rows = [_get_row(method, p) for p in pnames]
        abst = [r["abstention_rate"] for r in rows]
        offset = (i - 0.5) * width if len(methods) == 2 else 0.0
        ax.bar(
            x + offset,
            abst,
            width=width,
            color=colors[i % len(colors)],
            label=METHOD_LABELS.get(method, method),
            alpha=0.9,
        )
    ax.set_title(f"(B) Physician-Referral / Abstention Rate", fontweight="bold")
    ax.set_ylabel("Fraction Abstained (|C(x)| ≠ 1)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(pretty, rotation=30, ha="right")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel C: Selective Accuracy on automated singleton decisions vs raw baseline accuracy
    ax = axes[2]
    raw_acc = [point_results[p]["accuracy"] for p in pnames]
    ax.plot(x, raw_acc, marker="s", color="black", linestyle="--", linewidth=1.8, label="Raw Model Accuracy")
    for i, method in enumerate(methods):
        rows = [_get_row(method, p) for p in pnames]
        sel_acc = [r["selective_accuracy"] for r in rows]
        ax.plot(
            x,
            sel_acc,
            marker="o",
            linewidth=2.2,
            color=colors[i % len(colors)],
            label=f"Selective Acc ({METHOD_LABELS.get(method, method).split()[0]})",
        )
    ax.set_title("(C) Selective Accuracy on Automated Decisions", fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.25, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(pretty, rotation=30, ha="right")
    ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle(
        f"MedConformal-Audit: Stress-Test Summary at Nominal Coverage {1 - primary_alpha:.0%} (α = {primary_alpha:.2f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_shortcut_audit(
    samples: List[GradCAMAuditSample],
    gradcam_summary: Dict[str, Dict[str, float]],
    out_path: Path,
    dpi: int = 200,
) -> None:
    """Plot Grad-CAM overlays for representative clean vs shortcut-perturbed radiographs."""
    show_perts = [p for p in ["clean", "hospital_marker", "collimation_border", "combined_shift"] if p in gradcam_summary]
    # Pick 1 Normal and 1 Pneumonia sample if available
    chosen: List[GradCAMAuditSample] = []
    for target_lbl in (0, 1):
        for s in samples:
            if s.label == target_lbl:
                chosen.append(s)
                break
    if not chosen:
        chosen = samples[:2]

    n_rows = len(chosen)
    n_cols = len(show_perts) + 1  # extra column for quantitative attribution shift barplot

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, sample in enumerate(chosen):
        for c_idx, pname in enumerate(show_perts):
            ax = axes[r_idx, c_idx]
            img = sample.perturbed_imgs[pname]
            cam = sample.perturbed_cams[pname]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.imshow(cam, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
            if r_idx == 0:
                ax.set_title(PRETTY_LABELS.get(pname, pname), fontsize=10.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(
                    f"GT: {CLASS_NAMES.get(sample.label, sample.label)}\n(idx={sample.sample_idx})",
                    fontsize=10,
                    fontweight="bold",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    # Rightmost column: quantitative Grad-CAM cosine similarity (top) & border energy (bottom)
    pnames_all = [p for p in gradcam_summary.keys() if p != "clean"]
    pretty_all = [PRETTY_LABELS.get(p, p) for p in pnames_all]
    y_pos = np.arange(len(pnames_all))

    ax_top = axes[0, -1]
    cos_vals = [gradcam_summary[p]["mean_cam_cosine_sim"] for p in pnames_all]
    ax_top.barh(y_pos, cos_vals, color="#2b5c8f", alpha=0.9)
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(pretty_all, fontsize=8.5)
    ax_top.set_xlim(0.0, 1.05)
    ax_top.set_xlabel("Cosine Sim. vs Clean CAM")
    ax_top.set_title("Attribution Stability", fontsize=10.5, fontweight="bold")
    ax_top.invert_yaxis()

    if n_rows > 1:
        ax_bot = axes[1, -1]
        border_vals = [gradcam_summary[p]["mean_border_energy"] for p in pnames_all]
        clean_border = gradcam_summary["clean"]["mean_border_energy"]
        ax_bot.barh(y_pos, border_vals, color="#d95f02", alpha=0.9)
        ax_bot.axvline(clean_border, color="black", linestyle="--", linewidth=1.3, label="Clean")
        ax_bot.set_yticks(y_pos)
        ax_bot.set_yticklabels(pretty_all, fontsize=8.5)
        ax_bot.set_xlabel("Outer-15% Border Energy")
        ax_bot.set_title("Shortcut Border Attention", fontsize=10.5, fontweight="bold")
        ax_bot.legend(fontsize=8)
        ax_bot.invert_yaxis()

    fig.suptitle(
        "Grad-CAM Shortcut & Attribution-Shift Audit (DenseNet-121, Frozen Pretrained Weights)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
