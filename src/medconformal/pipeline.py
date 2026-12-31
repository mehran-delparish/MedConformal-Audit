"""End-to-end training-free Conformal Prediction & Clinical Shortcut Audit pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from medconformal.conformal import (
    evaluate_conformal_sets,
    evaluate_point_metrics,
    fit_conformal_method,
)
from medconformal.data import (
    load_pneumoniamnist_split,
    make_dataloader,
    seed_everything,
)
from medconformal.gradcam import run_gradcam_shortcut_audit
from medconformal.model import PlattScaler, PretrainedXRayModel, resolve_device
from medconformal.perturbations import PerturbationSpec, build_perturbation_fn
from medconformal.plotting import (
    plot_coverage_vs_alpha,
    plot_gradcam_shortcut_audit,
    plot_perturbation_gallery,
    plot_stress_audit_summary,
)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_audit(config_path: str | Path) -> Dict[str, Any]:
    cfg_path = Path(config_path).resolve()
    cfg = load_config(cfg_path)
    repo_root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else Path.cwd()

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))

    data_cfg = cfg["data"]
    root_dir = (repo_root / data_cfg["root_dir"]).resolve()
    results_dir = (repo_root / cfg["output"]["results_dir"]).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[MedConformal-Audit] Device: {device} | Seed: {seed}")
    print(f"[MedConformal-Audit] Loading PneumoniaMNIST (image_size={data_cfg['image_size']})...")

    cal_split = load_pneumoniamnist_split(
        split=data_cfg["cal_split"],
        root_dir=root_dir,
        image_size=int(data_cfg["image_size"]),
        max_samples=data_cfg.get("max_cal_samples"),
        seed=seed,
    )
    test_split = load_pneumoniamnist_split(
        split=data_cfg["test_split"],
        root_dir=root_dir,
        image_size=int(data_cfg["image_size"]),
        max_samples=data_cfg.get("max_test_samples"),
        seed=seed + 1,
    )
    print(
        f"[MedConformal-Audit] Calibration ({cal_split.split_name}): N={len(cal_split.labels)} "
        f"(Normal={int(np.sum(cal_split.labels == 0))}, Pneumonia={int(np.sum(cal_split.labels == 1))})"
    )
    print(
        f"[MedConformal-Audit] Test ({test_split.split_name}): N={len(test_split.labels)} "
        f"(Normal={int(np.sum(test_split.labels == 0))}, Pneumonia={int(np.sum(test_split.labels == 1))})"
    )

    model_cfg = cfg["model"]
    print(f"[MedConformal-Audit] Loading frozen pretrained model: {model_cfg['name']}...")
    model = PretrainedXRayModel(
        weights_name=model_cfg["name"],
        target_pathology=model_cfg["target_pathology"],
        device=device,
    )

    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 0))

    # 1. Extract calibration logits on clean calibration split
    cal_loader = make_dataloader(cal_split, batch_size=batch_size, num_workers=num_workers)
    cal_logits, cal_labels = model.extract_logits(cal_loader)

    # 2. Training-free post-hoc calibration (Platt / affine temperature scaling)
    raw_scaler = PlattScaler(temperature=1.0, bias=0.0)
    if model_cfg.get("use_temperature_scaling", True):
        scaler = PlattScaler.fit(cal_logits, cal_labels)
        print(
            f"[MedConformal-Audit] Post-hoc Platt scaling fitted on cal split: "
            f"T={scaler.temperature:.4f}, bias={scaler.bias:.4f}"
        )
    else:
        scaler = raw_scaler

    cal_probs = scaler.predict_proba(cal_logits)
    cal_point_metrics = evaluate_point_metrics(cal_probs, cal_labels)

    # 3. Fit Split LAC & Mondrian LAC conformal predictors across all alpha levels
    conf_cfg = cfg["conformal"]
    alphas: List[float] = [float(a) for a in conf_cfg["alphas"]]
    primary_alpha = float(conf_cfg["primary_alpha"])
    methods: List[str] = list(conf_cfg["methods"])

    predictors: Dict[str, Dict[float, Any]] = {m: {} for m in methods}
    for m in methods:
        for a in alphas:
            predictors[m][a] = fit_conformal_method(m, a, cal_probs, cal_labels)

    # 4. Run clinical shortcut & acquisition-shift stress suite on held-out test split
    audit_cfg = cfg["audit"]
    bootstrap_resamples = int(audit_cfg.get("bootstrap_resamples", 500))
    pert_specs = [PerturbationSpec(**p) for p in audit_cfg["perturbations"]]
    pert_fns = {spec.name: build_perturbation_fn(spec, base_seed=seed) for spec in pert_specs}

    point_results: Dict[str, Dict[str, float]] = {}
    raw_point_results: Dict[str, Dict[str, float]] = {}
    conformal_results: Dict[str, Dict[str, List[Dict[str, float]]]] = {m: {} for m in methods}

    for spec in pert_specs:
        print(f"[MedConformal-Audit] Auditing perturbation: {spec.name} ({spec.type}, sev={spec.severity})...")
        loader = make_dataloader(
            test_split,
            batch_size=batch_size,
            num_workers=num_workers,
            perturbation_fn=pert_fns[spec.name],
        )
        test_logits, test_labels = model.extract_logits(loader)
        test_probs = scaler.predict_proba(test_logits)
        raw_probs = raw_scaler.predict_proba(test_logits)

        point_results[spec.name] = evaluate_point_metrics(test_probs, test_labels)
        raw_point_results[spec.name] = evaluate_point_metrics(raw_probs, test_labels)

        for m in methods:
            rows = []
            for a in alphas:
                pred_sets = predictors[m][a].predict_sets(test_probs)
                metrics = evaluate_conformal_sets(
                    pred_sets=pred_sets,
                    labels=test_labels,
                    alpha=a,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed,
                )
                rows.append(metrics)
            conformal_results[m][spec.name] = rows

    # 5. Grad-CAM shortcut & attribution shift audit
    gradcam_n = int(audit_cfg.get("gradcam_num_samples", 12))
    print(f"[MedConformal-Audit] Running Grad-CAM shortcut audit on {gradcam_n} balanced test images...")
    gradcam_summary, gradcam_samples = run_gradcam_shortcut_audit(
        model=model,
        images=test_split.images,
        labels=test_split.labels,
        perturbation_fns=pert_fns,
        num_samples=gradcam_n,
    )

    # 6. Export structured JSON + CSV summary table
    full_results: Dict[str, Any] = {
        "metadata": {
            "model": model_cfg["name"],
            "target_pathology": model_cfg["target_pathology"],
            "dataset": data_cfg["dataset"],
            "image_size": int(data_cfg["image_size"]),
            "device": str(device),
            "seed": seed,
            "n_cal": int(len(cal_split.labels)),
            "n_test": int(len(test_split.labels)),
            "platt_temperature": scaler.temperature,
            "platt_bias": scaler.bias,
            "primary_alpha": primary_alpha,
        },
        "calibration_point_metrics": cal_point_metrics,
        "raw_test_point_metrics": raw_point_results,
        "test_point_metrics": point_results,
        "conformal_results": conformal_results,
        "gradcam_audit": gradcam_summary,
    }

    json_path = results_dir / "audit_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    csv_path = results_dir / "summary_table.csv"
    fieldnames = [
        "perturbation",
        "method",
        "alpha",
        "target_coverage",
        "auroc",
        "accuracy",
        "ece",
        "coverage",
        "coverage_gap",
        "cov_class_0",
        "cov_class_1",
        "min_class_cov",
        "avg_set_size",
        "abstention_rate",
        "selective_accuracy",
        "selective_fnr",
        "cam_cosine_sim",
        "cam_border_energy",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for spec in pert_specs:
            p = spec.name
            pm = point_results[p]
            gm = gradcam_summary[p]
            for m in methods:
                for row in conformal_results[m][p]:
                    writer.writerow(
                        {
                            "perturbation": p,
                            "method": m,
                            "alpha": row["alpha"],
                            "target_coverage": row["target_coverage"],
                            "auroc": round(pm["auroc"], 4),
                            "accuracy": round(pm["accuracy"], 4),
                            "ece": round(pm["ece"], 4),
                            "coverage": round(row["coverage"], 4),
                            "coverage_gap": round(row["coverage_gap"], 4),
                            "cov_class_0": round(row["cov_class_0"], 4),
                            "cov_class_1": round(row["cov_class_1"], 4),
                            "min_class_cov": round(row["min_class_cov"], 4),
                            "avg_set_size": round(row["avg_set_size"], 4),
                            "abstention_rate": round(row["abstention_rate"], 4),
                            "selective_accuracy": round(row["selective_accuracy"], 4)
                            if not np.isnan(row["selective_accuracy"])
                            else "nan",
                            "selective_fnr": round(row["selective_fnr"], 4)
                            if not np.isnan(row["selective_fnr"])
                            else "nan",
                            "cam_cosine_sim": round(gm["mean_cam_cosine_sim"], 4),
                            "cam_border_energy": round(gm["mean_border_energy"], 4),
                        }
                    )

    # 7. Generate publication-quality figures
    if cfg["output"].get("save_figures", True):
        dpi = int(cfg["output"].get("figure_dpi", 200))
        # Pick first positive (Pneumonia) sample for gallery
        pos_idx = int(np.where(test_split.labels == 1)[0][0])
        plot_perturbation_gallery(
            sample_img=test_split.images[pos_idx],
            perturbation_fns=pert_fns,
            sample_idx=pos_idx,
            label=int(test_split.labels[pos_idx]),
            out_path=results_dir / "fig1_perturbation_gallery.png",
            dpi=dpi,
        )
        plot_coverage_vs_alpha(
            conformal_results=conformal_results,
            out_path=results_dir / "fig2_coverage_vs_alpha.png",
            dpi=dpi,
        )
        plot_stress_audit_summary(
            conformal_results=conformal_results,
            point_results=point_results,
            primary_alpha=primary_alpha,
            out_path=results_dir / "fig3_stress_audit_summary.png",
            dpi=dpi,
        )
        plot_gradcam_shortcut_audit(
            samples=gradcam_samples,
            gradcam_summary=gradcam_summary,
            out_path=results_dir / "fig4_gradcam_shortcut_audit.png",
            dpi=dpi,
        )
        print(f"[MedConformal-Audit] Saved 4 publication figures to {results_dir}")

    # Print crisp console summary at primary_alpha
    print(f"\n=== MedConformal-Audit Summary (Target Coverage = {1 - primary_alpha:.0%}, α = {primary_alpha:.2f}) ===")
    header = (
        f"{'Perturbation':<20} {'Method':<13} {'AUROC':>6} {'Acc':>6} {'Cov':>6} "
        f"{'Cov0':>6} {'Cov1':>6} {'Abst%':>6} {'SelAcc':>6} {'CAMSim':>6}"
    )
    print(header)
    print("-" * len(header))
    for spec in pert_specs:
        p = spec.name
        pm = point_results[p]
        gm = gradcam_summary[p]
        for m in methods:
            row = next(r for r in conformal_results[m][p] if abs(r["alpha"] - primary_alpha) < 1e-6)
            print(
                f"{p:<20} {m:<13} {pm['auroc']:>6.3f} {pm['accuracy']:>6.3f} "
                f"{row['coverage']:>6.3f} {row['cov_class_0']:>6.3f} {row['cov_class_1']:>6.3f} "
                f"{100.0 * row['abstention_rate']:>5.1f}% {row['selective_accuracy']:>6.3f} "
                f"{gm['mean_cam_cosine_sim']:>6.3f}"
            )

    print(f"\n[MedConformal-Audit] Complete! JSON: {json_path} | CSV: {csv_path}")
    return full_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MedConformal-Audit: Training-free Conformal Prediction & Clinical Shortcut Stress-Testing"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    run_audit(args.config)


if __name__ == "__main__":
    main()
