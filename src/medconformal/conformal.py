"""Training-free Conformal Prediction (Split LAC & Mondrian LAC) and clinical audit metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile at level ceil((n+1)*(1-alpha))/n.

    Guarantees P(Y_test in C(X_test)) >= 1 - alpha under exchangeability.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration scores cannot be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level >= 1.0:
        return float(np.max(scores))
    return float(np.quantile(scores, level, method="higher"))


def lac_nonconformity_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Least Ambiguous Set-Valued Classifier (LAC) score: s(x, y) = 1 - p_hat(y | x)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    return 1.0 - probs[np.arange(len(labels)), labels]


@dataclass
class SplitConformalLAC:
    """Standard marginal Split Conformal Prediction (LAC)."""

    alpha: float
    qhat: float = 0.0

    def fit(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> "SplitConformalLAC":
        scores = lac_nonconformity_scores(cal_probs, cal_labels)
        self.qhat = conformal_quantile(scores, self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """Return boolean prediction set matrix of shape (N, K)."""
        probs = np.asarray(probs, dtype=np.float64)
        return (1.0 - probs) <= self.qhat


@dataclass
class MondrianConformalLAC:
    """Class-Conditional (Mondrian) Conformal Prediction (LAC).

    Computes a separate finite-sample quantile per class c in {0, ..., K-1} so that
    coverage >= 1 - alpha holds separately for every clinical subgroup/class.
    """

    alpha: float
    qhats: Optional[np.ndarray] = None

    def fit(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> "MondrianConformalLAC":
        cal_probs = np.asarray(cal_probs, dtype=np.float64)
        cal_labels = np.asarray(cal_labels, dtype=np.int64)
        num_classes = cal_probs.shape[1]
        qhats = np.zeros(num_classes, dtype=np.float64)
        for c in range(num_classes):
            mask = cal_labels == c
            if not np.any(mask):
                raise ValueError(f"No calibration samples found for class {c}.")
            scores_c = 1.0 - cal_probs[mask, c]
            qhats[c] = conformal_quantile(scores_c, self.alpha)
        self.qhats = qhats
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """Return boolean prediction set matrix of shape (N, K)."""
        if self.qhats is None:
            raise RuntimeError("MondrianConformalLAC must be fitted before predict_sets.")
        probs = np.asarray(probs, dtype=np.float64)
        return (1.0 - probs) <= self.qhats[None, :]


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Standard 10-bin Expected Calibration Error (ECE) on positive-class probability."""
    p1 = np.asarray(probs[:, 1], dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p1 >= lo) & (p1 <= hi)
        else:
            mask = (p1 >= lo) & (p1 < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p1[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_point_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute standard diagnostic & calibration metrics for binary classification."""
    p1 = np.asarray(probs[:, 1], dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = (p1 >= 0.5).astype(np.int64)

    tn = int(np.sum((y == 0) & (preds == 0)))
    fp = int(np.sum((y == 0) & (preds == 1)))
    fn = int(np.sum((y == 1) & (preds == 0)))
    tp = int(np.sum((y == 1) & (preds == 1)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    return {
        "auroc": float(roc_auc_score(y, p1)) if len(np.unique(y)) > 1 else float("nan"),
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "brier": float(brier_score_loss(y, p1)),
        "ece": expected_calibration_error(probs, y, n_bins=10),
    }


def evaluate_conformal_sets(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    bootstrap_resamples: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate conformal coverage, class-conditional coverage, and clinical abstention utility."""
    pred_sets = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)

    covered = pred_sets[np.arange(n), y]
    set_sizes = pred_sets.sum(axis=1)

    singleton_mask = set_sizes == 1
    ambiguous_mask = set_sizes == 2
    empty_mask = set_sizes == 0
    abstain_mask = ~singleton_mask  # Defer to physician when set size != 1

    cov = float(np.mean(covered))
    cov_0 = float(np.mean(covered[y == 0])) if np.any(y == 0) else float("nan")
    cov_1 = float(np.mean(covered[y == 1])) if np.any(y == 1) else float("nan")

    # Selective accuracy & clinical safety on automated singleton decisions
    if np.any(singleton_mask):
        singleton_preds = np.argmax(pred_sets[singleton_mask], axis=1)
        singleton_y = y[singleton_mask]
        selective_acc = float(np.mean(singleton_preds == singleton_y))
        pos_in_singleton = singleton_y == 1
        if np.any(pos_in_singleton):
            selective_fnr = float(np.mean(singleton_preds[pos_in_singleton] == 0))
        else:
            selective_fnr = 0.0
    else:
        selective_acc = float("nan")
        selective_fnr = float("nan")

    # Bootstrap 95% CI for marginal coverage
    rng = np.random.default_rng(seed)
    boot_covs = np.empty(bootstrap_resamples, dtype=np.float64)
    for b in range(bootstrap_resamples):
        idx = rng.integers(0, n, size=n)
        boot_covs[b] = np.mean(covered[idx])
    ci_low, ci_high = np.percentile(boot_covs, [2.5, 97.5])

    target = 1.0 - alpha
    return {
        "alpha": float(alpha),
        "target_coverage": float(target),
        "coverage": cov,
        "coverage_ci_low": float(ci_low),
        "coverage_ci_high": float(ci_high),
        "coverage_gap": float(cov - target),
        "cov_class_0": cov_0,
        "cov_class_1": cov_1,
        "min_class_cov": float(np.nanmin([cov_0, cov_1])),
        "avg_set_size": float(np.mean(set_sizes)),
        "singleton_rate": float(np.mean(singleton_mask)),
        "abstention_rate": float(np.mean(abstain_mask)),
        "ambiguous_rate": float(np.mean(ambiguous_mask)),
        "empty_rate": float(np.mean(empty_mask)),
        "selective_accuracy": selective_acc,
        "selective_fnr": selective_fnr,
    }


def fit_conformal_method(
    method_name: str,
    alpha: float,
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
):
    if method_name == "split_lac":
        return SplitConformalLAC(alpha=alpha).fit(cal_probs, cal_labels)
    if method_name == "mondrian_lac":
        return MondrianConformalLAC(alpha=alpha).fit(cal_probs, cal_labels)
    raise ValueError(f"Unknown conformal method: {method_name}")
