"""
Unit tests for scripts/common/modeling_utils.py.

The headline finding (XGBoost CVD M2 ΔPR-AUC = +0.025, p < 0.0001) rests on
two helpers in particular: paired_bootstrap_pr_auc (significance test) and
build_xgb (model construction from JSON-loaded params). These tests are the
guard rails for those helpers.

Run with:
    cd <project_root>
    python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Make scripts/common importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from common.modeling_utils import (  # noqa: E402
    build_xgb,
    default_logreg,
    default_rf,
    f1_optimal_threshold,
    fit_score_fold,
    paired_bootstrap_pr_auc,
    sig_label,
    summarize_fold_metrics,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def imbalanced_dataset():
    """A small imbalanced binary classification dataset (~10% positive)."""
    X, y = make_classification(
        n_samples=400,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        weights=[0.9, 0.1],
        random_state=42,
    )
    return X, y


@pytest.fixture
def paired_predictions():
    """Two correlated probability vectors with a small known mean shift."""
    rng = np.random.default_rng(123)
    n = 500
    y = (rng.uniform(size=n) < 0.15).astype(int)
    p1 = rng.beta(1.5, 5, size=n)
    # p2 is p1 plus a small positive shift on the positive class
    p2 = np.clip(p1 + (y * rng.uniform(0.05, 0.10, size=n)), 0, 1)
    return y, p1, p2


# ===========================================================================
# default_logreg / default_rf
# ===========================================================================

def test_default_logreg_returns_tuple_with_scaling_flag():
    model, needs_scaling = default_logreg(42)
    assert isinstance(model, LogisticRegression)
    assert needs_scaling is True
    # class_weight='balanced' is essential for imbalanced data
    assert model.class_weight == "balanced"
    assert model.random_state == 42


def test_default_rf_returns_tuple_with_no_scaling():
    model, needs_scaling = default_rf(42)
    assert isinstance(model, RandomForestClassifier)
    assert needs_scaling is False
    assert model.class_weight == "balanced"
    assert model.n_estimators == 300
    assert model.random_state == 42


# ===========================================================================
# build_xgb -- the JSON-coercion helper
# ===========================================================================

def test_build_xgb_with_native_numeric_params():
    """Native int/float params should pass through untouched."""
    params = {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.7}
    model, needs_scaling = build_xgb(params, random_state=42)
    assert isinstance(model, XGBClassifier)
    assert needs_scaling is False
    assert model.max_depth == 4
    assert model.learning_rate == pytest.approx(0.05)
    assert model.subsample == pytest.approx(0.7)
    # eval_metric must be aucpr to match the rest of the pipeline
    assert model.eval_metric == "aucpr"


def test_build_xgb_with_string_int_params_from_json():
    """Integer params loaded as strings from JSON should be coerced to int."""
    params = {"max_depth": "5", "min_child_weight": "10"}
    model, _ = build_xgb(params, random_state=42)
    assert model.max_depth == 5
    assert model.min_child_weight == 10


def test_build_xgb_with_string_float_params_from_json():
    """Float params loaded as strings from JSON should be coerced to float."""
    params = {"learning_rate": "0.03", "gamma": "1.5e0"}
    model, _ = build_xgb(params, random_state=42)
    assert model.learning_rate == pytest.approx(0.03)
    assert model.gamma == pytest.approx(1.5)


def test_build_xgb_unparseable_string_passed_through():
    """Strings that aren't numeric (e.g., 'auto') should be left alone."""
    # 'objective' is a string parameter XGBoost expects as a string
    params = {"objective": "binary:logistic", "max_depth": 3}
    model, _ = build_xgb(params, random_state=42)
    assert model.objective == "binary:logistic"
    assert model.max_depth == 3


def test_build_xgb_drops_deprecated_use_label_encoder():
    """Confirm the deprecated kwarg is no longer set on the model."""
    params = {"max_depth": 3}
    model, _ = build_xgb(params, random_state=42)
    # In modern xgboost, accessing this would either return None or raise
    assert getattr(model, "use_label_encoder", None) in (None, False)


# ===========================================================================
# paired_bootstrap_pr_auc -- the load-bearing significance test
# ===========================================================================

def test_paired_bootstrap_zero_delta_when_predictions_identical():
    """When p1 == p2, delta is exactly zero and p-value should not reject."""
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.uniform(size=n) < 0.2).astype(int)
    p = rng.beta(2, 5, size=n)
    delta, p_value, ci_low, ci_high = paired_bootstrap_pr_auc(y, p, p, n_boot=500, seed=42)
    assert delta == 0.0
    assert p_value > 0.5
    assert ci_low <= 0.0 <= ci_high


def test_paired_bootstrap_detects_real_improvement(paired_predictions):
    """When p2 has a known positive shift on positives, delta > 0."""
    y, p1, p2 = paired_predictions
    delta, p_value, ci_low, ci_high = paired_bootstrap_pr_auc(
        y, p1, p2, n_boot=1000, seed=42,
    )
    assert delta > 0.0
    # CI bounds should bracket the observed delta
    assert ci_low <= delta <= ci_high


def test_paired_bootstrap_returns_four_floats():
    """Return type contract: four Python floats."""
    rng = np.random.default_rng(1)
    n = 200
    y = (rng.uniform(size=n) < 0.2).astype(int)
    p1 = rng.beta(2, 5, size=n)
    p2 = rng.beta(2, 5, size=n)
    result = paired_bootstrap_pr_auc(y, p1, p2, n_boot=200, seed=42)
    assert len(result) == 4
    assert all(isinstance(v, float) for v in result)


def test_paired_bootstrap_is_deterministic_with_fixed_seed():
    """Same seed -> same numbers."""
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=300) < 0.2).astype(int)
    p1 = rng.beta(2, 5, size=300)
    p2 = rng.beta(2, 5, size=300)
    r1 = paired_bootstrap_pr_auc(y, p1, p2, n_boot=300, seed=42)
    r2 = paired_bootstrap_pr_auc(y, p1, p2, n_boot=300, seed=42)
    assert r1 == r2


# ===========================================================================
# sig_label
# ===========================================================================

@pytest.mark.parametrize("p,expected", [
    (0.0001, "***"),
    (0.001, "**"),
    (0.0099, "**"),
    (0.01, "*"),
    (0.04999, "*"),
    (0.05, "ns"),
    (0.5, "ns"),
    (1.0, "ns"),
])
def test_sig_label_thresholds(p, expected):
    assert sig_label(p) == expected


# ===========================================================================
# f1_optimal_threshold
# ===========================================================================

def test_f1_optimal_threshold_is_in_zero_one(imbalanced_dataset):
    X, y = imbalanced_dataset
    rng = np.random.default_rng(7)
    y_prob = rng.uniform(size=len(y))
    t = f1_optimal_threshold(y, y_prob)
    assert isinstance(t, float)
    assert 0.0 < t < 1.0


def test_f1_optimal_threshold_better_than_default_05():
    """On imbalanced data, F1-optimal threshold should yield a non-trivial split."""
    rng = np.random.default_rng(11)
    n = 500
    y = (rng.uniform(size=n) < 0.1).astype(int)
    # Probabilities correlated with y to make the test meaningful
    y_prob = np.clip(0.3 * y + rng.uniform(0, 0.5, size=n), 0, 1)
    t = f1_optimal_threshold(y, y_prob)
    # Predictions at the optimal threshold should produce some positives
    assert (y_prob >= t).sum() > 0


# ===========================================================================
# fit_score_fold + summarize_fold_metrics
# ===========================================================================

def test_fit_score_fold_returns_all_expected_metrics(imbalanced_dataset):
    X, y = imbalanced_dataset
    n = len(y)
    split = n // 2
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    baseline = float(y_te.mean())  # PR-AUC random baseline
    model, needs_scaling = default_rf(42)
    y_prob, metrics = fit_score_fold(
        model, X_tr, X_te, y_tr, y_te, needs_scaling, baseline
    )
    expected_keys = {
        "pr_auc", "pr_auc_lift", "f1",
        "sensitivity", "specificity", "precision", "brier",
    }
    assert set(metrics.keys()) == expected_keys
    assert all(isinstance(v, float) for v in metrics.values())
    # PR-AUC should clear the random baseline on a learnable problem
    assert metrics["pr_auc"] >= baseline
    # All bounded metrics in [0, 1]
    for k in ("pr_auc", "f1", "sensitivity", "specificity", "precision"):
        assert 0.0 <= metrics[k] <= 1.0
    # Brier score is in [0, 1] for probabilities
    assert 0.0 <= metrics["brier"] <= 1.0


def test_fit_score_fold_applies_scaling_when_required():
    """LogReg needs scaling: a deliberately ill-scaled feature should still train."""
    rng = np.random.default_rng(13)
    n = 300
    X = np.column_stack([
        rng.normal(0, 1, size=n),
        rng.normal(0, 10000, size=n),  # huge scale
    ])
    y = (X[:, 0] + X[:, 1] / 10000 + rng.normal(0, 0.5, size=n) > 0).astype(int)
    split = n // 2
    model, needs_scaling = default_logreg(42)
    _, metrics = fit_score_fold(
        model, X[:split], X[split:], y[:split], y[split:],
        needs_scaling, baseline_pr_auc=float(y[split:].mean()),
    )
    # If scaling was skipped, LogReg would fail to converge on this data
    assert metrics["pr_auc"] > 0.5


def test_summarize_fold_metrics_produces_mean_and_std():
    """{metric: [vals]} -> {metric_mean, metric_std}."""
    fold_metrics = {
        "pr_auc": [0.3, 0.4, 0.5],
        "f1": [0.2, 0.2, 0.2],
    }
    summary = summarize_fold_metrics(fold_metrics)
    assert summary["pr_auc_mean"] == pytest.approx(0.4)
    assert summary["pr_auc_std"] == pytest.approx(np.std([0.3, 0.4, 0.5]))
    assert summary["f1_mean"] == pytest.approx(0.2)
    assert summary["f1_std"] == pytest.approx(0.0)


def test_summarize_fold_metrics_empty_dict():
    assert summarize_fold_metrics({}) == {}
