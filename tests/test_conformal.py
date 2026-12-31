"""Unit tests verifying finite-sample conformal guarantees and Mondrian class-conditional coverage."""

import numpy as np
import pytest

from medconformal.conformal import (
    MondrianConformalLAC,
    SplitConformalLAC,
    conformal_quantile,
    evaluate_conformal_sets,
    expected_calibration_error,
)


def _synthetic_exchangeable_data(n_cal: int = 1000, n_test: int = 2000, seed: int = 123):
    """Generate imbalanced binary probabilities and labels from an exchangeable distribution."""
    rng = np.random.default_rng(seed)
    n = n_cal + n_test
    # Imbalanced clinical prevalence: 70% positive, 30% negative
    y = (rng.random(n) < 0.70).astype(np.int64)
    logits = np.where(y == 1, rng.normal(1.2, 1.0, size=n), rng.normal(-0.8, 1.2, size=n))
    p1 = 1.0 / (1.0 + np.exp(-logits))
    probs = np.stack([1.0 - p1, p1], axis=1)
    return (probs[:n_cal], y[:n_cal]), (probs[n_cal:], y[n_cal:])


def test_split_conformal_finite_sample_coverage():
    (cal_p, cal_y), (test_p, test_y) = _synthetic_exchangeable_data()
    for alpha in [0.05, 0.10, 0.20]:
        cp = SplitConformalLAC(alpha=alpha).fit(cal_p, cal_y)
        sets = cp.predict_sets(test_p)
        res = evaluate_conformal_sets(sets, test_y, alpha=alpha, bootstrap_resamples=100)
        # Under exchangeability with N_cal=1000, empirical coverage should be within ~2.5% of 1 - alpha
        assert res["coverage"] >= (1.0 - alpha) - 0.03


def test_mondrian_conformal_class_conditional_coverage():
    (cal_p, cal_y), (test_p, test_y) = _synthetic_exchangeable_data()
    alpha = 0.10
    mcp = MondrianConformalLAC(alpha=alpha).fit(cal_p, cal_y)
    sets = mcp.predict_sets(test_p)
    res = evaluate_conformal_sets(sets, test_y, alpha=alpha, bootstrap_resamples=100)
    assert res["cov_class_0"] >= (1.0 - alpha) - 0.04
    assert res["cov_class_1"] >= (1.0 - alpha) - 0.04


def test_conformal_monotonicity_with_alpha():
    (cal_p, cal_y), (test_p, _) = _synthetic_exchangeable_data(n_cal=400, n_test=400)
    q_05 = SplitConformalLAC(alpha=0.05).fit(cal_p, cal_y).qhat
    q_10 = SplitConformalLAC(alpha=0.10).fit(cal_p, cal_y).qhat
    q_20 = SplitConformalLAC(alpha=0.20).fit(cal_p, cal_y).qhat
    assert q_05 >= q_10 >= q_20

    s_05 = SplitConformalLAC(alpha=0.05).fit(cal_p, cal_y).predict_sets(test_p).sum(axis=1).mean()
    s_20 = SplitConformalLAC(alpha=0.20).fit(cal_p, cal_y).predict_sets(test_p).sum(axis=1).mean()
    assert s_05 >= s_20


def test_conformal_quantile_validation():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.1)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([0.1, 0.2]), 0.0)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([0.1, 0.2]), 1.0)


def test_ece_bounds():
    probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
    labels = np.array([0, 1, 0, 1])
    ece = expected_calibration_error(probs, labels)
    assert 0.0 <= ece <= 1.0
